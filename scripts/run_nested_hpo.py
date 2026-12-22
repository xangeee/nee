"""Nested, site-grouped hyper-parameter optimisation (Optuna) inside LOSO.

Outer loop : Leave-One-Site-Out (unbiased generalisation estimate).
Inner loop : GroupKFold(k) over the training towers only; Optuna (TPE)
             minimises the tower-averaged inner RMSE.  The outer test tower is
             never seen by the search.

    python scripts/run_nested_hpo.py --model lgbm --trials 15 --inner 3

Saves results like run_ml.py under the name <model>_nested__fe, plus the
per-fold selected hyper-parameters in results/configs/<name>_folds.csv.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

from run_ml import get_dataset  # noqa: E402
from src import models  # noqa: E402
from src.preprocessing import DATE_COL, SITE_COL, TARGET  # noqa: E402
from src.validation import RESULTS, save_run  # noqa: E402

THREADS = 2


def space(trial, model):
    if model == "lgbm":
        return dict(
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            n_estimators=trial.suggest_int("n_estimators", 200, 1500, step=100),
            num_leaves=trial.suggest_int("num_leaves", 8, 128, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 10, 300, log=True),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
        )
    if model == "catboost":
        return dict(
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            iterations=trial.suggest_int("iterations", 300, 1500, step=100),
            depth=trial.suggest_int("depth", 4, 8),   # depth 9+ too costly on CPU
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 0.5, 30, log=True),
            rsm=trial.suggest_float("rsm", 0.3, 1.0),
            bagging_temperature=trial.suggest_float("bagging_temperature", 0.0, 2.0),
        )
    if model == "xgb":
        return dict(
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            n_estimators=trial.suggest_int("n_estimators", 200, 1500, step=100),
            max_depth=trial.suggest_int("max_depth", 3, 10),
            min_child_weight=trial.suggest_float("min_child_weight", 1, 100, log=True),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 30, log=True),
        )
    if model == "rf":
        return dict(
            max_features=trial.suggest_float("max_features", 0.15, 0.7),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 60, log=True),
            max_samples=trial.suggest_float("max_samples", 0.2, 0.8),
            max_depth=trial.suggest_categorical("max_depth", [12, 20, 30, None]),
        )
    raise ValueError(model)


# Fixed settings used only inside the inner search to keep it affordable.  The
# number of RF trees is not a performance hyper-parameter (more is never worse),
# so the search uses 150 trees and the final outer-fold refit the default 300.
INNER_FIXED = {"rf": {"n_estimators": 150}}


def _site_rmse(y, p, g):
    df = pd.DataFrame({"e2": (np.asarray(p) - np.asarray(y)) ** 2, "g": g})
    return float(np.sqrt(df.groupby("g").e2.mean()).mean())


def outer_fold(model, X, y, groups, tr, te, trials, k_inner, seed):
    """One outer LOSO fold; result checkpointed so an interrupted run can resume."""
    import pickle
    site = groups[te][0]
    ck = RESULTS / "nested_cache" / model / f"{site}.pkl"
    if ck.exists():
        return pickle.load(open(ck, "rb"))
    t0 = time.time()
    out = _outer_fold(model, X, y, groups, tr, te, trials, k_inner, seed)
    ck.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(out, open(ck, "wb"))
    with open(RESULTS / f"log_nested_{model}_folds.txt", "a") as f:
        f.write(f"{time.strftime('%H:%M:%S')} done {site} inner_rmse={out[4]:.3f} "
                f"{time.time()-t0:.0f}s\n")
    return out


def _outer_fold(model, X, y, groups, tr, te, trials, k_inner, seed):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    Xtr, ytr, gtr = X.iloc[tr], y.iloc[tr], groups[tr]
    inner = list(GroupKFold(n_splits=k_inner).split(Xtr, ytr, gtr))
    factory = models.REGISTRY[model]

    def objective(trial):
        params = space(trial, model) | INNER_FIXED.get(model, {})
        scores = []
        for itr, iva in inner:
            m = factory(n_jobs=THREADS, **params).fit(Xtr.iloc[itr], ytr.iloc[itr])
            scores.append(_site_rmse(ytr.iloc[iva], m.predict(Xtr.iloc[iva]), gtr[iva]))
            trial.report(np.mean(scores), len(scores))
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=8))
    study.optimize(objective, n_trials=trials)
    best = study.best_params
    m = factory(n_jobs=THREADS, **best).fit(Xtr, ytr)
    return groups[te][0], te, m.predict(X.iloc[te]), best, study.best_value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lgbm")
    ap.add_argument("--trials", type=int, default=15)
    ap.add_argument("--inner", type=int, default=3)
    ap.add_argument("--n-jobs", type=int, default=10)
    args = ap.parse_args()
    d, cols = get_dataset("fe")
    X, y, groups = d[cols], d[TARGET], d[SITE_COL].to_numpy()
    t0 = time.time()
    res = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(outer_fold)(args.model, X, y, groups, tr, te, args.trials, args.inner, 42)
        for tr, te in LeaveOneGroupOut().split(X, y, groups))
    parts, folds = [], []
    for site, te, p, best, val in res:
        parts.append(pd.DataFrame({SITE_COL: site, DATE_COL: d[DATE_COL].to_numpy()[te],
                                   "row": te, "obs": y.to_numpy()[te], "pred": p}))
        folds.append({SITE_COL: site, "inner_rmse": val} | best)
    pred = pd.concat(parts).sort_values("row").reset_index(drop=True)
    name = f"{args.model}_nested__fe"
    (RESULTS / "configs").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(folds).to_csv(RESULTS / "configs" / f"{name}_folds.csv", index=False)
    _, s = save_run(pred, name, {"model": args.model, "trials": args.trials,
                                 "inner_folds": args.inner, "features": cols,
                                 "objective": "tower-averaged inner GroupKFold RMSE"})
    print(f"{name} {time.time()-t0:.0f}s RMSE {s.rmse_mean:.3f}±{s.rmse_std:.3f} "
          f"(med {s.rmse_median:.3f}) R2med {s.r2_median:.3f} MBE {s.mbe_mean:+.3f} "
          f"BA {s.balanced_accuracy_mean:.3f} MCC {s.mcc_mean:.3f}", flush=True)


if __name__ == "__main__":
    main()
