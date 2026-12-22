"""Interpretability for the selected model.

1. Grouped permutation importance on held-out towers: 8-fold GroupKFold over
   towers; the model is refitted on the training towers and importance is the
   increase of tower-averaged RMSE on the held-out towers when a feature is
   permuted (also the drop of MCC for sink/source discrimination).
2. SHAP (TreeExplainer) for a model fitted on all towers, on a stratified
   sample of 6000 days: summary + dependence data saved to results/.
3. Tree split-gain importance.

    python scripts/run_interpretability.py --model lgbm [--params-from results/configs/lgbm_nested__fe_folds.csv]
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

from run_ml import get_dataset  # noqa: E402
from src import models  # noqa: E402
from src.metrics import sign_metrics  # noqa: E402
from src.preprocessing import PROJECT_ROOT, SITE_COL, TARGET  # noqa: E402
from src.validation import consensus_params  # noqa: E402

OUT = PROJECT_ROOT / "results" / "interpretability"
SEED = 42


def site_rmse(y, p, g):
    e = pd.DataFrame({"e2": (np.asarray(p) - np.asarray(y)) ** 2, "g": g})
    return float(np.sqrt(e.groupby("g").e2.mean()).mean())


def perm_fold(factory, params, X, y, g, tr, te, cols, n_rep):
    rng = np.random.default_rng(SEED)
    m = factory(n_jobs=2, **params).fit(X.iloc[tr], y.iloc[tr])
    Xte, yte, gte = X.iloc[te].copy(), y.iloc[te].to_numpy(), g[te]
    p0 = m.predict(Xte)
    base_rmse, base_mcc = site_rmse(yte, p0, gte), sign_metrics(yte, p0)["mcc"]
    rows = []
    for c in cols:
        orig = Xte[c].to_numpy().copy()
        for r in range(n_rep):
            # permute within each held-out tower (keeps tower-level distribution)
            perm = orig.copy()
            for s in np.unique(gte):
                idx = np.flatnonzero(gte == s)
                perm[idx] = orig[rng.permutation(idx)]
            Xte[c] = perm
            p = m.predict(Xte)
            rows.append({"feature": c, "rep": r, "d_rmse": site_rmse(yte, p, gte) - base_rmse,
                         "d_mcc": base_mcc - sign_metrics(yte, p)["mcc"]})
        Xte[c] = orig
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lgbm")
    ap.add_argument("--params-from", default=None)
    ap.add_argument("--n-rep", type=int, default=3)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    d, cols = get_dataset("fe")
    X, y, g = d[cols], d[TARGET], d[SITE_COL].to_numpy()
    params = consensus_params(args.params_from) if args.params_from else {}
    factory = models.REGISTRY[args.model]
    json.dump({"model": args.model, "params": params}, open(OUT / "final_params.json", "w"), indent=2)

    # 1. grouped permutation importance
    folds = list(GroupKFold(n_splits=8).split(X, y, g))
    res = Parallel(n_jobs=8)(delayed(perm_fold)(factory, params, X, y, g, tr, te, cols, args.n_rep)
                             for tr, te in folds)
    pi = pd.concat(res).groupby("feature")[["d_rmse", "d_mcc"]].agg(["mean", "std"])
    pi.columns = ["_".join(c) for c in pi.columns]
    pi.sort_values("d_rmse_mean", ascending=False).to_csv(OUT / "permutation_importance.csv")
    print(pi.sort_values("d_rmse_mean", ascending=False).head(15).round(4))

    # 2. final model on all towers + SHAP
    final = factory(n_jobs=8, **params).fit(X, y)
    import joblib
    (PROJECT_ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"model": final, "features": cols, "params": params},
                PROJECT_ROOT / "models" / f"final_{args.model}.joblib")
    import shap
    rng = np.random.default_rng(SEED)
    # equal number of days per tower where possible -> SHAP not dominated by long records
    idx = np.concatenate([rng.choice(np.flatnonzero(g == s), min(120, (g == s).sum()), replace=False)
                          for s in np.unique(g)])
    Xs = X.iloc[idx]
    est = final.named_steps["model"]
    Xs_t = final.named_steps["pre"].transform(Xs)
    sv = shap.TreeExplainer(est).shap_values(Xs_t)
    pd.DataFrame(sv, columns=cols, index=Xs.index).to_csv(OUT / "shap_values.csv")
    Xs.assign(**{SITE_COL: g[idx], TARGET: y.iloc[idx].to_numpy()}).to_csv(OUT / "shap_sample_X.csv")
    if hasattr(est, "feature_importances_"):
        imp = getattr(est, "booster_", None)
        gain = (imp.feature_importance("gain") if imp is not None else est.feature_importances_)
        pd.Series(gain, index=cols).sort_values(ascending=False).to_csv(OUT / "tree_gain_importance.csv")
    print("done")


if __name__ == "__main__":
    main()
