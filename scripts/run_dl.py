"""LOSO-CV for deep learning models (MLP, GRU, LSTM).

    python scripts/run_dl.py --models mlp gru lstm

MLP uses the full engineered feature set (fe, includes backward rolling
windows).  Sequence models use the phys set (no hand-made rolling windows)
because they learn temporal context from the previous 30 days themselves.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from src.dl import SequenceRegressor, TorchMLPRegressor  # noqa: E402
from src.preprocessing import DATE_COL, SITE_COL  # noqa: E402
from src.validation import run_loso, save_run  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_ml import get_dataset  # noqa: E402

CONFIGS = {
    "mlp": ("fe", lambda: TorchMLPRegressor()),
    "gru": ("phys", lambda: SequenceRegressor(cell="gru")),
    "lstm": ("phys", lambda: SequenceRegressor(cell="lstm")),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["mlp", "gru", "lstm"])
    ap.add_argument("--n-jobs", type=int, default=9)
    args = ap.parse_args()
    for name in args.models:
        fset, make = CONFIGS[name]
        d, cols = get_dataset(fset)
        t0 = time.time()
        if name == "mlp":
            groups = d[SITE_COL].to_numpy()
            pred = run_loso(make, d, cols, n_jobs=args.n_jobs,
                            fit_kwargs_fn=lambda tr: {"groups": groups[tr]})
        else:
            d = d.copy()
            d["_site"] = d[SITE_COL]
            d["_day"] = (d[DATE_COL] - d[DATE_COL].min()).dt.days.astype(int)
            pred = run_loso(make, d, cols + ["_site", "_day"], n_jobs=args.n_jobs)
        cfg = {"model": name, "feature_set": fset, "n_features": len(cols),
               "features": cols, "params": make().get_params()}
        _, s = save_run(pred, f"{name}__{fset}", cfg)
        print(f"{name:6s} {fset:5s} {time.time()-t0:7.1f}s  "
              f"RMSE {s.rmse_mean:.3f}±{s.rmse_std:.3f} (med {s.rmse_median:.3f})  "
              f"R2med {s.r2_median:.3f}  MBE {s.mbe_mean:+.3f}  "
              f"BA {s.balanced_accuracy_mean:.3f}  MCC {s.mcc_mean:.3f}", flush=True)


if __name__ == "__main__":
    main()
