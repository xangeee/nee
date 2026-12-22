"""Per-tower calendar windows for the GRU / LSTM models (NumPy / pandas only).

Used in training by src.dl.SequenceRegressor and in production by
src.inference.NEEPredictor, so both build identical windows; kept free of
PyTorch so that ONNX inference does not need it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def calendar_sequences(Z: np.ndarray, sites: np.ndarray, days: np.ndarray, seq_len: int,
                       ffill_limit: int) -> tuple[np.ndarray, np.ndarray]:
    """Place preprocessed daily rows on a per-tower daily calendar.

    Z      : (n, F) preprocessed predictors, one row per observed day
    sites  : (n,) tower id of each row;  days : (n,) integer day number
    Returns arr (T, F + 1) float32 - calendar rows of all towers stacked, each tower
    preceded by seq_len - 1 zero rows, last column = 1 if the day was observed -
    and row_pos (n,) int64, the index in `arr` of each input row (= end of its window).
    Calendar gaps are forward-filled for up to `ffill_limit` days, otherwise 0
    (the training mean after scaling) with observed = 0.
    """
    L = seq_len
    blocks, row_pos, offset = [], np.empty(len(Z), np.int64), 0
    for site in pd.unique(sites):
        m = np.flatnonzero(sites == site)
        d = days[m]
        d0, d1 = d.min(), d.max()
        cal = pd.DataFrame(np.nan, index=np.arange(d0, d1 + 1),
                           columns=range(Z.shape[1]), dtype=np.float32)
        cal.loc[d] = Z[m]
        obs = np.zeros(len(cal), np.float32)
        obs[d - d0] = 1.0
        cal = cal.ffill(limit=ffill_limit).fillna(0.0).to_numpy(np.float32)
        arr = np.concatenate([cal, obs[:, None]], axis=1)
        arr = np.concatenate([np.zeros((L - 1, arr.shape[1]), np.float32), arr])
        blocks.append(arr)
        row_pos[m] = offset + (L - 1) + (d - d0)   # index of the end step
        offset += len(arr)
    return np.concatenate(blocks), row_pos


def sequence_windows(arr: np.ndarray, ends: np.ndarray, seq_len: int) -> np.ndarray:
    """(n, seq_len, F + 1) windows ending at the rows `ends` of `arr`."""
    return arr[ends[:, None] - np.arange(seq_len - 1, -1, -1)[None, :]]
