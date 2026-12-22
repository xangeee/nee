"""Leave-One-Site-Out (LOSO) cross-validation.

Every model is passed as a factory returning a unfitted estimator
(normally a Pipeline: preprocessing + regressor).  The whole pipeline is
fitted on the training towers of each fold, so clipping quantiles, imputation
medians, scalers, feature selection and hyper-parameter search never see the
validation tower.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import LeaveOneGroupOut

from .metrics import summarize
from .preprocessing import DATE_COL, PROJECT_ROOT, SITE_COL, TARGET

RESULTS = PROJECT_ROOT / "results"


def _fit_predict_fold(make_model, X, y, groups, tr, te, fold_site, fit_kwargs_fn=None):
    t0 = time.time()
    model = make_model()
    kw = fit_kwargs_fn(tr) if fit_kwargs_fn else {}
    model.fit(X.iloc[tr], y.iloc[tr], **kw)
    pred = model.predict(X.iloc[te])
    return fold_site, te, np.asarray(pred, float).ravel(), time.time() - t0


def run_loso(make_model: Callable, df: pd.DataFrame, features: list[str],
             n_jobs: int = 8, verbose: int = 0, fit_kwargs_fn=None) -> pd.DataFrame:
    """Run LOSO-CV; return out-of-fold predictions for every observation."""
    X = df[features]
    y = df[TARGET]
    groups = df[SITE_COL].to_numpy()
    logo = LeaveOneGroupOut()
    splits = list(logo.split(X, y, groups))
    # Assertion of the core validation requirement: test tower never in train
    for tr, te in splits:
        assert set(groups[tr]).isdisjoint(set(groups[te]))
    res = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(_fit_predict_fold)(make_model, X, y, groups, tr, te, groups[te][0], fit_kwargs_fn)
        for tr, te in splits)
    parts = []
    for site, te, pred, secs in res:
        parts.append(pd.DataFrame({
            SITE_COL: site, DATE_COL: df[DATE_COL].to_numpy()[te], "row": te,
            "obs": y.to_numpy()[te], "pred": pred, "fit_seconds": secs}))
    return pd.concat(parts).sort_values("row").reset_index(drop=True)


def save_run(pred: pd.DataFrame, name: str, config: dict | None = None,
             eps: float = 0.0, out_dir: Path | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Persist predictions, per-site metrics, summary and configuration
    under `out_dir` (default: results/)."""
    out = Path(out_dir) if out_dir is not None else RESULTS
    for sub in ("predictions", "metrics", "configs"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    pred.to_csv(out / "predictions" / f"{name}.csv", index=False)
    site, summary = summarize(pred, name, eps)
    site.to_csv(out / "metrics" / f"{name}_per_site.csv", index=False)
    summary.to_frame().T.to_csv(out / "metrics" / f"{name}_summary.csv", index=False)
    if config is not None:
        with open(out / "configs" / f"{name}.json", "w") as f:
            json.dump(config, f, indent=2, default=str)
    return site, summary


def consensus_params(path) -> dict:
    """Consensus of the hyper-parameters selected in the outer folds of a nested
    search (results/configs/<model>_nested__fe_folds.csv): median for numeric
    settings (integers rounded), most frequent value for categorical ones."""
    f = pd.read_csv(path).drop(columns=[SITE_COL, "inner_rmse"])
    out = {}
    for k in f.columns:
        col = f[k]
        if col.dtype.kind in "if" and not (k == "max_depth" and col.isna().any()):
            v = col.median()
            out[k] = int(round(v)) if col.dtype.kind == "i" or k in ("max_depth",) else float(v)
        else:
            mode = col.astype(object).where(col.notna(), None).mode(dropna=False).iloc[0]
            out[k] = None if pd.isna(mode) else (int(mode) if float(mode).is_integer() else mode)
    return out


def load_summaries(names: list[str] | None = None) -> pd.DataFrame:
    files = sorted((RESULTS / "metrics").glob("*_summary.csv"))
    dfs = [pd.read_csv(f) for f in files]
    out = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    if names is not None and len(out):
        out = out.set_index("model").loc[[n for n in names if n in set(out.model)]].reset_index()
    return out
