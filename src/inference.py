"""Production inference for the exported NEE models (ONNX).

    from src.inference import NEEPredictor
    predictor = NEEPredictor("models/lightgbm_fs30__fe_ee20261227")
    out = predictor.predict(raw_df)        # site_id, date, nee_pred [g C m-2 d-1]

raw_df has the same layout as the training table (src.preprocessing.DATA_PATH; column-name
case does not matter; the target and the flux columns are not needed).  Only
the columns listed in metadata["raw_input"]["required_columns"] must be
present: the identifiers, the inputs of the selected engineered features and
the selected raw predictors (metadata["raw_input"]["data_sources"] lists the
Earth Engine sources they come from).  Other columns are ignored.  Each tower should be passed with its previous days as well (90 days
for the fe feature set, 30 for the GRU / LSTM windows), because the
features and windows are built per tower from its own time series.

The processing is exactly the one used in training, by the same code:

1. src.preprocessing.prepare_raw
2. src.feature_engineering.build_features 
3. select metadata["feature_columns"] in that order, as float64 (NaN = missing)
4. ONNX:  model.onnx
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .feature_engineering import PRECIPITATION_DEFINITION, build_features, engineering_inputs
from .preprocessing import DATE_COL, SITE_COL, prepare_raw

BATCH = 4096
PRECIPITATION = "total_precipitation"


def uses_legacy_precipitation(meta: dict) -> bool:
    """True for a model trained on the original table, where total_precipitation was the daily
    mean of ERA5-Land's running total (about half the daily total). Such models need
    precipitation but their metadata lacks raw_input["total_precipitation"] == "daily_total"."""
    raw = meta["raw_input"]
    return PRECIPITATION in raw["required_columns"] and raw.get(PRECIPITATION) != PRECIPITATION_DEFINITION


class NEEPredictor:
    def __init__(self, model_dir: str | Path, threads: int | None = None):
        import onnxruntime as ort
        self.dir = Path(model_dir)
        self.meta = json.loads((self.dir / "metadata.json").read_text())
        if uses_legacy_precipitation(self.meta):
            raise ValueError(
                f"{self.dir.name} was trained with the old precipitation definition: "
                f"`{PRECIPITATION}` as the daily mean of ERA5-Land's running total. The current "
                f"feature code reads `{PRECIPITATION}` as the daily total. "
                f"Retrain the model with the current code.")
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        load = lambda p: ort.InferenceSession(str(self.dir / p), opts,  # noqa: E731
                                              providers=["CPUExecutionProvider"])
        self.session = load(self.meta["onnx_model_path"])
        self.sequence = self.meta.get("sequence")
        self.pre_session = load("preprocessing/preprocessor.onnx") if self.sequence else None

    @property
    def feature_columns(self) -> list[str]:
        return self.meta["feature_columns"]

    # ------------------------------------------------------------------
    def prepare(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Steps 1-3: raw table -> engineered features (rows sorted by tower and date)."""
        cols = {c.lower() for c in raw.columns}
        missing = [c for c in self.meta["raw_input"]["required_columns"] if c not in cols]
        if missing:
            raise ValueError(f"raw input is missing required columns: {missing}")
        temporal = self.meta["feature_engineering"]["temporal"]
        d = prepare_raw(raw)
        # build_features computes every engineered feature; inputs that only feed
        # features this model does not use may be absent and are filled with NaN
        # (they cannot change feature_columns, see required_raw_columns).
        absent = [c for c in engineering_inputs(temporal) if c not in d.columns]
        d = d.assign(**{c: np.nan for c in absent})
        return build_features(d, temporal=temporal)

    def _run(self, session, name, x):
        outs = [session.run(None, {name: x[i:i + BATCH]}) for i in range(0, len(x), BATCH)]
        names = [o.name for o in session.get_outputs()]
        return {n: np.concatenate([o[k] for o in outs]) for k, n in enumerate(names)}

    def predict(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Predicted daily NEE for every row of `raw` (g C m-2 d-1)."""
        d = self.prepare(raw)
        X = d[self.feature_columns].to_numpy(np.float64)
        if self.sequence:
            from .sequences import calendar_sequences, sequence_windows
            Z = self._run(self.pre_session, "features", X)["preprocessed"].astype(np.float32)
            days = (d[DATE_COL] - d[DATE_COL].min()).dt.days.to_numpy()
            arr, ends = calendar_sequences(Z, d[SITE_COL].to_numpy(), days,
                                           self.sequence["seq_len"], self.sequence["ffill_limit_days"])
            pred = np.concatenate([
                self.session.run(None, {"windows": sequence_windows(arr, ends[i:i + BATCH],
                                                                     self.sequence["seq_len"])})[0]
                for i in range(0, len(ends), BATCH)])
            res = {"nee": pred}
        else:
            res = self._run(self.session, self.meta["input"]["name"], X)
        out = pd.DataFrame({SITE_COL: d[SITE_COL].to_numpy(), DATE_COL: d[DATE_COL].to_numpy(),
                            "nee_pred": res["nee"].astype(float)})
        for extra in ("p_source", "f_sink", "f_source"):          # two-stage diagnostics
            if extra in res:
                out[extra] = res[extra].astype(float)
        return out
