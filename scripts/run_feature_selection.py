"""LOSO experiments for fold-safe feature selection (k <= 30 features).

The selector (`src.feature_selection.FoldFeatureSelector`) is the first step of
each pipeline, so it is refitted on the training towers of every LOSO fold.
The features selected in every fold are stored to assess selection stability.

    python scripts/run_feature_selection.py --exp methods          # 4 methods x (ridge, lgbm, mlp), k=30, + all features
    python scripts/run_feature_selection.py --exp k --method grouped_perm --ks 5 10 15 20 25 --models lgbm mlp
Results -> results/feature_selection/
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from src.dl import TorchMLPRegressor  # noqa: E402
from src.feature_engineering import build_features  # noqa: E402
from src.feature_selection import FoldFeatureSelector  # noqa: E402
from src.models import SEED  # noqa: E402
from src.preprocessing import (DATE_COL, PROJECT_ROOT, SITE_COL, TARGET,  # noqa: E402
                               build_preprocessor, feature_columns, load_data)
from src.validation import save_run  # noqa: E402

OUT = PROJECT_ROOT / "results" / "feature_selection"
LGBM_PARAMS = json.load(open(PROJECT_ROOT / "results" / "interpretability" / "final_params.json"))["params"]
JOBS = {"ridge": 10, "mlp": 9, "lgbm": 10}


def make_model(model: str, k, method: str):
    """Pipeline: [select] -> preprocessing -> estimator.  k=None -> all features."""
    steps = []
    if k is not None:
        steps.append(("select", FoldFeatureSelector(k=k, method=method, n_jobs=2)))
    if model == "ridge":
        steps += [("pre", build_preprocessor(scale=True, clip=True, impute=True)),
                  ("model", Ridge(alpha=10.0, random_state=SEED))]
    elif model == "lgbm":
        from lightgbm import LGBMRegressor
        steps += [("pre", build_preprocessor(scale=False, clip=False, impute=False)),
                  ("model", LGBMRegressor(**(dict(subsample_freq=1, n_jobs=2, random_state=SEED,
                                                  verbose=-1) | LGBM_PARAMS)))]
    elif model == "mlp":
        steps.append(("model", TorchMLPRegressor()))
    return Pipeline(steps)


def fold(model, k, method, X, y, g, tr, te):
    t0 = time.time()
    pipe = make_model(model, k, method)
    kw = {}
    if k is not None:
        kw["select__groups"] = g[tr]
    if model == "mlp":
        kw["model__groups"] = g[tr]
    pipe.fit(X.iloc[tr], y.iloc[tr], **kw)
    sel = pipe.named_steps["select"].selected_ if k is not None else list(X.columns)
    return te, pipe.predict(X.iloc[te]), sel, time.time() - t0


def fold_sweep(model, ks, method, X, y, g, tr, te):
    """Rank once (selector with k=max), then fit the model on the top-k for every k."""
    sel = FoldFeatureSelector(k=max(ks), method=method, n_jobs=2).fit(X.iloc[tr], y.iloc[tr], groups=g[tr])
    out = {}
    for k in ks:
        t0 = time.time()
        cols = sel.selected_[:k]
        pipe = make_model(model, None, None)
        kw = {"model__groups": g[tr]} if model == "mlp" else {}
        pipe.fit(X.iloc[tr][cols], y.iloc[tr], **kw)
        out[k] = (pipe.predict(X.iloc[te][cols]), cols, time.time() - t0)
    return te, out


def run_sweep(model, ks, method, d, cols, force=False):
    names = {k: f"{model}__k{k}_{method}" for k in ks}
    todo = [k for k in ks if force or not (OUT / "metrics" / f"{names[k]}_summary.csv").exists()]
    if not todo:
        return
    X, y, g = d[cols], d[TARGET], d[SITE_COL].to_numpy()
    splits = list(LeaveOneGroupOut().split(X, y, g))
    t0 = time.time()
    res = Parallel(n_jobs=JOBS[model])(delayed(fold_sweep)(model, todo, method, X, y, g, tr, te)
                                       for tr, te in splits)
    for k in todo:
        parts, sel_rows = [], []
        for te, out in res:
            p, sel, secs = out[k]
            site = g[te][0]
            parts.append(pd.DataFrame({SITE_COL: site, DATE_COL: d[DATE_COL].to_numpy()[te], "row": te,
                                       "obs": y.to_numpy()[te], "pred": p, "fit_seconds": secs}))
            sel_rows.append({SITE_COL: site, "n": len(sel), "features": "|".join(sel)})
        pred = pd.concat(parts).sort_values("row").reset_index(drop=True)
        cfg = {"model": model, "k": k, "method": method, "n_candidates": len(cols),
               "lgbm_params": LGBM_PARAMS if model == "lgbm" else None}
        _, s = save_run(pred, names[k], cfg, out_dir=OUT)
        (OUT / "selected").mkdir(parents=True, exist_ok=True)
        pd.DataFrame(sel_rows).to_csv(OUT / "selected" / f"{names[k]}.csv", index=False)
        print(f"{names[k]:28s} {time.time()-t0:7.1f}s RMSE {s.rmse_mean:.3f}±{s.rmse_std:.3f} "
              f"MAE {s.mae_mean:.3f} R2med {s.r2_median:.3f} MBE {s.mbe_mean:+.3f} "
              f"BA {s.balanced_accuracy_mean:.3f} MCC {s.mcc_mean:.3f}", flush=True)


def run(name, model, k, method, d, cols, force=False):
    if (OUT / "metrics" / f"{name}_summary.csv").exists() and not force:
        print(f"skip {name}", flush=True)
        return
    X, y, g = d[cols], d[TARGET], d[SITE_COL].to_numpy()
    splits = list(LeaveOneGroupOut().split(X, y, g))
    for tr, te in splits:
        assert set(g[tr]).isdisjoint(g[te])
    t0 = time.time()
    res = Parallel(n_jobs=JOBS[model])(delayed(fold)(model, k, method, X, y, g, tr, te)
                                       for tr, te in splits)
    parts, sel_rows = [], []
    for te, p, sel, secs in res:
        site = g[te][0]
        parts.append(pd.DataFrame({SITE_COL: site, DATE_COL: d[DATE_COL].to_numpy()[te], "row": te,
                                   "obs": y.to_numpy()[te], "pred": p, "fit_seconds": secs}))
        sel_rows.append({SITE_COL: site, "n": len(sel), "features": "|".join(sel)})
    pred = pd.concat(parts).sort_values("row").reset_index(drop=True)
    cfg = {"model": model, "k": k, "method": method, "n_candidates": len(cols),
           "lgbm_params": LGBM_PARAMS if model == "lgbm" else None}
    _, s = save_run(pred, name, cfg, out_dir=OUT)
    (OUT / "selected").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sel_rows).to_csv(OUT / "selected" / f"{name}.csv", index=False)
    print(f"{name:28s} {time.time()-t0:7.1f}s RMSE {s.rmse_mean:.3f}±{s.rmse_std:.3f} "
          f"MAE {s.mae_mean:.3f} R2med {s.r2_median:.3f} MBE {s.mbe_mean:+.3f} "
          f"BA {s.balanced_accuracy_mean:.3f} MCC {s.mcc_mean:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=["methods", "k"], required=True)
    ap.add_argument("--models", nargs="+", default=["ridge", "lgbm", "mlp"])
    ap.add_argument("--methods", nargs="+", default=["corr", "mrmr", "lgbm_gain", "grouped_perm"])
    ap.add_argument("--method", default="grouped_perm")
    ap.add_argument("--ks", nargs="+", type=int, default=[5, 10, 15, 20, 25])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    d = build_features(load_data(), temporal=True)
    cols = feature_columns(d)
    if args.exp == "methods":
        for m in args.models:
            run(f"{m}__all", m, None, None, d, cols, args.force)
            for meth in args.methods:
                run(f"{m}__k30_{meth}", m, 30, meth, d, cols, args.force)
    else:   # one ranking per fold, reused for every k
        for m in args.models:
            run_sweep(m, args.ks, args.method, d, cols, args.force)


if __name__ == "__main__":
    main()
