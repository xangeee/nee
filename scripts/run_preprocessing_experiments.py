"""LOSO experiments for preprocessing choices (validity rules, quality features,
missing-data imputation).  Results -> results/preprocessing/.

Experiment A  (data validity, default imputation of each model)
    base       current pipeline (load_data -> build_features)
    clean      + physical validity rules (impossible values -> NaN)
    clean_age  + S2/S1 observation-age features (staleness of carried-forward data)

Experiment B  (imputation; on the dataset chosen with --data, default "clean")
    fold-fitted : median (+indicators, current), mean, knn, iterative
    temporal    : interp15 (within-tower linear interpolation, gaps <= 15 d),
                  ffill15  (within-tower carry-forward, <= 15 d)
                  leftovers -> median (ridge/mlp) or native NaN (lgbm); + missing flags
    lgbm native NaN handling is the reference for the tree model.

Experiment S  (noise floor) mlp / lgbm on `base` with other random seeds: how much
    does RMSE move from training randomness alone?

Models: ridge (alpha 10), mlp (TorchMLPRegressor), lgbm (final consensus params).

    python scripts/run_preprocessing_experiments.py --exp A
    python scripts/run_preprocessing_experiments.py --exp B --data clean
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from sklearn.linear_model import Ridge 
from sklearn.pipeline import Pipeline 
from src.dl import TorchMLPRegressor
from src.feature_engineering import build_features
from src.models import SEED
from src.preprocessing import (PROJECT_ROOT, SITE_COL, add_quality_features,
                               build_preprocessor, feature_columns, load_data, temporal_impute)
from src.validation import run_loso, save_run

OUT = PROJECT_ROOT / "results" / "preprocessing"
LGBM_PARAMS = json.load(open(PROJECT_ROOT / "results" / "interpretability" / "final_params.json"))["params"]


def dataset(data: str, temporal: str | None = None):
    """data: base | clean | clean_age ; temporal: None | interp15 | ffill15."""
    df = load_data(clean=data in ("clean", "clean_age"))
    if temporal:
        df = temporal_impute(df, method=temporal.rstrip("0123456789"),
                             max_gap_days=float(temporal.lstrip("abcdefghijklmnopqrstuvwxyz")))
    d = build_features(df, temporal=True)
    if data == "clean_age":
        d = add_quality_features(d)
    return d, feature_columns(d)


def make_factory(model: str, impute, seed: int = SEED):
    """impute: False (native NaN, lgbm only) or an imputer name."""
    if model == "ridge":
        return lambda: Pipeline([("pre", build_preprocessor(scale=True, clip=True, impute=impute)),
                                 ("model", Ridge(alpha=10.0, random_state=SEED))])
    if model == "mlp":
        return lambda: TorchMLPRegressor(impute=impute, random_state=seed)
    if model == "lgbm":
        from lightgbm import LGBMRegressor
        params = dict(subsample_freq=1, n_jobs=2, random_state=seed, verbose=-1) | LGBM_PARAMS
        return lambda: Pipeline([("pre", build_preprocessor(scale=False, clip=False, impute=impute)),
                                 ("model", LGBMRegressor(**params))])
    raise ValueError(model)


JOBS = {"ridge": 10, "mlp": 9, "lgbm": 10}


def run(name, model, impute, d, cols, force=False, seed=SEED):
    if (OUT / "metrics" / f"{name}_summary.csv").exists() and not force:
        print(f"skip {name} (exists)", flush=True)
        return
    t0 = time.time()
    groups = d[SITE_COL].to_numpy()
    kw = (lambda tr: {"groups": groups[tr]}) if model == "mlp" else None
    pred = run_loso(make_factory(model, impute, seed), d, cols, n_jobs=JOBS[model], fit_kwargs_fn=kw)
    cfg = {"model": model, "impute": impute, "seed": seed, "n_features": len(cols), "features": cols,
           "lgbm_params": LGBM_PARAMS if model == "lgbm" else None}
    _, s = save_run(pred, name, cfg, out_dir=OUT)
    print(f"{name:32s} {time.time()-t0:7.1f}s RMSE {s.rmse_mean:.3f}±{s.rmse_std:.3f} "
          f"MAE {s.mae_mean:.3f} R2med {s.r2_median:.3f} MBE {s.mbe_mean:+.3f} "
          f"BA {s.balanced_accuracy_mean:.3f} MCC {s.mcc_mean:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=["A", "B", "S"], required=True)
    ap.add_argument("--data", default="clean")
    ap.add_argument("--models", nargs="+", default=["ridge", "lgbm", "mlp"])
    ap.add_argument("--imputers", nargs="+",
                    default=["median", "mean", "knn", "iterative", "interp15", "ffill15"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    default_imp = {"ridge": "median", "mlp": "median", "lgbm": False}
    if args.exp == "A":
        for data in ["base", "clean", "clean_age"]:
            d, cols = dataset(data)
            for m in args.models:
                run(f"{m}__A_{data}", m, default_imp[m], d, cols, args.force)
    elif args.exp == "S":
        d, cols = dataset("base")
        for m, seeds in [("mlp", [1, 2, 3]), ("lgbm", [1, 2])]:
            if m in args.models:
                for sd in seeds:
                    run(f"{m}__S_base_seed{sd}", m, default_imp[m], d, cols, args.force, seed=sd)
    else:
        for imp in args.imputers:
            temporal = imp if imp.startswith(("interp", "ffill")) else None
            d, cols = dataset(args.data, temporal)
            for m in args.models:
                if temporal:
                    impute = default_imp[m] if m == "lgbm" else "median"
                else:
                    impute = imp
                run(f"{m}__B_{args.data}_{imp}", m, impute, d, cols, args.force)
        if "lgbm" in args.models:   # reference: native NaN handling
            d, cols = dataset(args.data)
            run(f"lgbm__B_{args.data}_native", "lgbm", False, d, cols, args.force)


if __name__ == "__main__":
    main()
