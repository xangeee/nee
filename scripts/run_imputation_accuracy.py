"""Reconstruction accuracy of the imputation methods.

Known (observed) predictor values of held-out towers are hidden in artificial
gaps whose lengths are drawn from the observed gap-length distribution of
each variable (so carry-forward neighbours do not make the task trivial).
Fold-fitted imputers are fitted on the training towers only (GroupKFold over
towers); temporal methods use only the held-out tower's own remaining values.
Score: RMSE of the reconstructed values normalised by the variable's SD
(NRMSE; 1.0 = as bad as predicting the mean), and Pearson r.

    python scripts/run_imputation_accuracy.py      -> results/preprocessing/imputation_accuracy.csv
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from src.feature_engineering import build_features  # noqa: E402
from src.preprocessing import (PROJECT_ROOT, S2_COLS, SITE_COL, build_preprocessor,  # noqa: E402
                               feature_columns, load_data, temporal_impute)

OUT = PROJECT_ROOT / "results" / "preprocessing"
SEED = 42
# variable groups that are missing together; the first column is scored
TARGETS = {"vh": ["vh", "vv"], "vv": ["vv", "vh"],
           "gmt_1200_par": ["gmt_0900_par", "gmt_1200_par", "gmt_1500_par", "gmt_2100_par"],
           "lst_day": ["lst_day"], "lst_night": ["lst_night"],
           "ndvi": ["ndvi"] + [c for c in S2_COLS if c != "ndvi"]}   # whole S2 acquisition hidden
# engineered-feature name and offset of the scored variable (LST is converted to deg C)
FEAT = {"lst_day": ("lst_day_c", -273.15), "lst_night": ("lst_night_c", -273.15)}
MASK_FRAC = 0.10


def gap_lengths(df, col):
    out = []
    for _, s in df.groupby(SITE_COL)[col]:
        m = s.isna().to_numpy()
        k = 0
        for v in m:
            if v:
                k += 1
            elif k:
                out.append(k)
                k = 0
        if k:
            out.append(k)
    return np.array(out) if out else np.array([1, 2, 3, 5, 8])


def mask_runs(df, te_idx, cols, lengths, rng):
    """Hide ~MASK_FRAC of observed values of `cols` in held-out rows, as runs."""
    hidden = np.zeros(len(df), bool)
    site = df[SITE_COL].to_numpy()
    for s in np.unique(site[te_idx]):
        rows = np.flatnonzero(site == s)
        obs = rows[~np.isnan(df[cols[0]].to_numpy()[rows])]
        budget = int(MASK_FRAC * len(obs))
        while budget > 0 and len(obs):
            L = int(rng.choice(lengths))
            start = rng.integers(0, len(rows))
            run = rows[start:start + L]
            run = run[~np.isnan(df[cols[0]].to_numpy()[run]) & ~hidden[run]]
            hidden[run] = True
            budget -= len(run)
    return hidden


def evaluate_fold(base, tr, te, var, cols, lengths, k):
    rng = np.random.default_rng(SEED + k)
    hidden = mask_runs(base, te, cols, lengths, rng)
    fname, off = FEAT.get(var, (var, 0.0))
    truth = base[var].to_numpy()[hidden] + off
    masked = base.copy()
    masked.loc[hidden, cols] = np.nan
    res = []
    # fold-fitted imputers on engineered features (features rebuilt after masking)
    d = build_features(masked, temporal=True)
    fc = feature_columns(d)
    j = fc.index(fname)
    for m in ["median", "mean", "knn", "iterative"]:
        pre = build_preprocessor(scale=False, clip=False, impute=m).fit(d[fc].iloc[tr])
        est = pre.transform(d[fc].iloc[np.flatnonzero(hidden)])[:, j]
        res.append((m, est))
    for m in ["interp15", "ffill15"]:
        t = temporal_impute(masked, method=m[:-2], max_gap_days=15, add_flags=False)
        dt = build_features(t, temporal=True)
        pre = build_preprocessor(scale=False, clip=False, impute="median").fit(dt[fc].iloc[tr])
        est = pre.transform(dt[fc].iloc[np.flatnonzero(hidden)])[:, j]
        res.append((m, est))
    sd = np.nanstd(base[var].to_numpy()[tr])
    rows = []
    for m, est in res:
        e = est - truth
        rows.append({"variable": var, "fold": k, "method": m, "n_hidden": int(hidden.sum()),
                     "nrmse": float(np.sqrt(np.mean(e ** 2)) / sd), "mae": float(np.mean(np.abs(e))),
                     "r": float(np.corrcoef(est, truth)[0, 1])})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = load_data(clean=True)
    g = base[SITE_COL].to_numpy()
    folds = list(GroupKFold(n_splits=5).split(base, groups=g))
    jobs = []
    for var, cols in TARGETS.items():
        # S2 has almost no real gaps (carried forward): use LST gap lengths as pattern
        lengths = gap_lengths(base, "lst_day" if var == "ndvi" else cols[0])
        for k, (tr, te) in enumerate(folds):
            jobs.append(delayed(evaluate_fold)(base, tr, te, var, cols, lengths, k))
    t0 = time.time()
    out = pd.DataFrame([r for rows in Parallel(n_jobs=10)(jobs) for r in rows])
    out.to_csv(OUT / "imputation_accuracy.csv", index=False)
    summ = out.groupby(["variable", "method"])[["nrmse", "r"]].mean().unstack("method")
    print(summ.round(3).to_string())
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
