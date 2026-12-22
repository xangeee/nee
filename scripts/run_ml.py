"""Run LOSO-CV for registered ML models on a given feature set.

Usage:
    python scripts/run_ml.py --models mean linear ridge rf --fset fe
    python scripts/run_ml.py --models lgbm --fset raw phys fe

Feature sets
    raw  : original predictors (duplicates removed)
    phys : + physical / LUE / seasonality features (no temporal windows)
    fe   : + backward-looking per-site temporal features (full set)

Outputs (results/): predictions/<model>__<fset>.csv, metrics/*_per_site.csv,
metrics/*_summary.csv, configs/*.json
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from src import models  # noqa: E402
from src.feature_engineering import build_features  # noqa: E402
from src.preprocessing import feature_columns, load_data  # noqa: E402
from src.validation import run_loso, save_run  # noqa: E402

# (fold-parallel jobs, threads per model) chosen for a 20-core machine
PARALLEL = {"svr": (18, None), "gbr": (18, None), "mean": (4, None), "linear": (8, None),
            "ridge": (8, None),
            # HGB has no n_jobs; loky caps OpenMP threads per worker (cpu_count / n_jobs)
            "hgb": (10, None)}


def get_dataset(fset: str):
    df = load_data()
    if fset == "raw":
        d = df
    elif fset == "phys":
        d = build_features(df, temporal=False)
    elif fset == "fe":
        d = build_features(df, temporal=True)
    else:
        raise ValueError(fset)
    return d, feature_columns(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--fset", nargs="+", default=["fe"])
    args = ap.parse_args()
    for fset in args.fset:
        d, cols = get_dataset(fset)
        for name in args.models:
            jobs, threads = PARALLEL.get(name, (10, 2))
            factory = models.REGISTRY[name]
            make = (lambda f=factory, t=threads: f(n_jobs=t)) if threads else factory
            t0 = time.time()
            pred = run_loso(make, d, cols, n_jobs=jobs)
            est = make()
            cfg = {"model": name, "feature_set": fset, "n_features": len(cols),
                   "features": cols, "params": est.get_params(deep=True)}
            _, s = save_run(pred, f"{name}__{fset}", cfg)
            print(f"{name:9s} {fset:5s} {time.time()-t0:7.1f}s  "
                  f"RMSE {s.rmse_mean:.3f}±{s.rmse_std:.3f} (med {s.rmse_median:.3f})  "
                  f"R2med {s.r2_median:.3f}  MBE {s.mbe_mean:+.3f}  "
                  f"BA {s.balanced_accuracy_mean:.3f}  MCC {s.mcc_mean:.3f}", flush=True)


if __name__ == "__main__":
    main()
