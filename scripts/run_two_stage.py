"""LOSO-CV for the two-stage sink/source model (LightGBM classifier + 2 MLP regressors).

    python scripts/run_two_stage.py                 # all 56 folds
    python scripts/run_two_stage.py --site de-geb   # single-fold smoke test

Saves (same format as run_ml.py):
* two_stage_hard__fe : classifier routes each day to one regressor (main model)
* two_stage_soft__fe : probability-weighted mixture of both regressors (variant)
* results/predictions/two_stage_components__fe.csv : p_source, f_sink, f_source
  for every out-of-fold day (for error decomposition / diagnostics)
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
from sklearn.model_selection import LeaveOneGroupOut

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

from run_ml import get_dataset  
from src.metrics import sign_metrics, regression_metrics
from src.preprocessing import DATE_COL, SITE_COL, TARGET
from src.two_stage import TwoStageNEE, lgbm_classifier 
from src.validation import RESULTS, save_run

def fold(X, y, g, tr, te):
    t0 = time.time()
    m = TwoStageNEE().fit(X.iloc[tr], y.iloc[tr], groups=g[tr])
    c = m.components(X.iloc[te])
    c["row"] = te
    c["fit_seconds"] = time.time() - t0
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=9)
    ap.add_argument("--site", default=None, help="run only this validation tower (smoke test)")
    args = ap.parse_args()
    d, cols = get_dataset("fe")
    X, y, g = d[cols], d[TARGET], d[SITE_COL].to_numpy()
    splits = list(LeaveOneGroupOut().split(X, y, g))
    for tr, te in splits:
        assert set(g[tr]).isdisjoint(set(g[te]))
    if args.site:
        splits = [(tr, te) for tr, te in splits if g[te][0] == args.site]
    t0 = time.time()
    res = Parallel(n_jobs=args.n_jobs)(delayed(fold)(X, y, g, tr, te) for tr, te in splits)
    comp = pd.concat(res).sort_values("row").reset_index(drop=True)
    comp.insert(0, SITE_COL, g[comp.row])
    comp.insert(1, DATE_COL, d[DATE_COL].to_numpy()[comp.row])
    comp.insert(3, "obs", y.to_numpy()[comp.row])

    if args.site:
        for k in ["pred_hard", "pred_soft"]:
            r, s = regression_metrics(comp.obs, comp[k]), sign_metrics(comp.obs, comp[k])
            print(f"{args.site} {k}: RMSE {r['rmse']:.3f} MBE {r['mbe']:+.3f} BA {s['balanced_accuracy']:.3f} "
                  f"MCC {s['mcc']:.3f}  ({time.time()-t0:.0f}s)")
        return

    comp.to_csv(RESULTS / "predictions" / "two_stage_components__fe.csv", index=False)
    cfg = {"model": "two_stage", "features": cols, "feature_set": "fe",
           "classifier": "LGBMClassifier", "classifier_params": lgbm_classifier().get_params(),
           "regressors": "TorchMLPRegressor (sink: trained on NEE<=0 days; source: NEE>0 days)",
           "regressor_params": TwoStageNEE()._mlp().get_params(),
           "params": TwoStageNEE().get_params()}
    for mode in ["hard", "soft"]:
        pred = comp[[SITE_COL, DATE_COL, "row", "obs"]].assign(
            pred=comp[f"pred_{mode}"], fit_seconds=comp.fit_seconds)
        _, s = save_run(pred, f"two_stage_{mode}__fe", cfg | {"mode": mode})
        print(f"two_stage_{mode:4s} {time.time()-t0:7.1f}s  RMSE {s.rmse_mean:.3f}±{s.rmse_std:.3f} "
              f"(med {s.rmse_median:.3f})  R2med {s.r2_median:.3f}  MBE {s.mbe_mean:+.3f}  "
              f"BA {s.balanced_accuracy_mean:.3f}  MCC {s.mcc_mean:.3f}", flush=True)


if __name__ == "__main__":
    main()
