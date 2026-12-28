"""Data loading and fold-safe preprocessing for daily NEE prediction.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Training table. The default is the Earth Engine re-extraction (feature_extraction/), where
# total_precipitation is the daily precipitation total and Elevation is the SRTM elevation, as
# in the API. Another table can be used with the environment variable NEE_DATA_PATH. In the
# original table (ORIGINAL_DATA_PATH) total_precipitation is the daily mean of ERA5-Land's
# running total, which the current feature code does not expect: do not train on it.
ORIGINAL_DATA_PATH = PROJECT_ROOT / "data" / "data_integrated_cropland.csv"
DATA_PATH = Path(os.environ.get("NEE_DATA_PATH",
                                PROJECT_ROOT / "data" / "data_integrated_cropland_ee20261227.csv"))

TARGET = "nee_vut_ref"          # g C m-2 day-1 ; >0 source, <0 sink
SITE_COL = "site_id"
DATE_COL = "date"

# metadata columns and flux-derived variables.  
# These are excluded from the predictors: flux-derived columns would leak the target.
ID_COLS = [
    "id", "site_id", "latitude", "longitude", "month", "day", "year", "igbp",
    "night_d", "day_d", "night_randunc_n", "day_randunc_n",
    "nee_cut_ref", "nee_vut_ref", "nee_cut_ustar50", "nee_vut_ustar50",
    "nee_cut_mean", "nee_vut_mean", "nee_cut_ref_night", "nee_vut_ref_night",
    "nee_cut_ref_day", "nee_vut_ref_day", "nee_cut_ustar50_night",
    "nee_vut_ustar50_night", "nee_cut_ustar50_day", "nee_vut_ustar50_day",
    "nee_vut_ref_qc", "nee_vut_ref_randunc", "gpp_nt_vut_ref",
    "nee_vut_ref_day_qc", "nee_vut_ref_night_qc", "nee_cut_mean_qc",
    "nee_vut_mean_qc", "nee_cut_ref_day_qc", "nee_cut_ref_night_qc",
    "filename", "date",
]

# Predictors that are exact duplicates of another predictor 
# ndmi == lswi == ndwi  ->  we keep ndmi only.
REDUNDANT_COLS = ["lswi", "ndwi"]

FLUXNET_MISSING = -9999.0
# Missing-value codes checked in every column
SENTINELS = (-9999.0, -999.0, 9999.0, -6999.0)

# Sentinel-2 surface reflectance bands and the indices derived from them.
S2_BANDS = ["b1", "b2", "b3", "b4", "b5", "b6", "b7", "b8", "b8a", "b9", "b11", "b12"]
S2_INDICES = ["ndvi", "evi", "evi2", "tcg", "tcw", "ndmi", "savi", "mcari2", "ndyi", "gari",
              "lswi", "dvi", "fcvi", "nbr", "ndre1", "ndre2", "ndre3", "mtci", "msavi2", "ndwi",
              "ci_green", "ci_re1", "ci_re2", "ci_re3", "green_nir", "nir_swir2", "blue_green",
              "swir2_nir", "gndvi"]
S2_COLS = S2_BANDS + S2_INDICES
S1_COLS = ["vh", "vv"]
PAR_RAW = ["gmt_0900_par", "gmt_1200_par", "gmt_1500_par", "gmt_2100_par"]
LST_RAW = ["lst_day", "lst_night"]


def sentinel_report(path: str | Path = DATA_PATH, sentinels=SENTINELS) -> pd.DataFrame:
    """Count missing-value codes in every column of the raw file.

    One row per (column, code) with at least one match: exact matches and values
    within ±1 of the code.  Non-numeric columns
    are checked for textual codes ("-9999", "NA", "NaN", "", "None")."""
    raw = pd.read_csv(path)
    raw.columns = [c.lower() for c in raw.columns]
    num = raw.select_dtypes("number")
    rows = []
    for s in sentinels:
        exact = (num == s).sum()
        near = ((num - s).abs() <= 1).sum() - exact
        for c in num.columns:
            if exact[c] or near[c]:
                rows.append({"column": c, "code": s, "n_exact": int(exact[c]),
                             "n_near": int(near[c]), "pct": 100 * exact[c] / len(num),
                             "is_predictor": c not in ID_COLS})
    for c in [c for c in raw.columns if c not in num.columns]:
        n = int(raw[c].astype(str).str.strip().isin({"-9999", "NA", "NaN", "", "None"}).sum())
        if n:
            rows.append({"column": c, "code": "text", "n_exact": n, "n_near": 0,
                         "pct": 100 * n / len(raw), "is_predictor": c not in ID_COLS})
    return pd.DataFrame(rows, columns=["column", "code", "n_exact", "n_near", "pct",
                                       "is_predictor"])


def prepare_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Standard cleaning of a raw table, shared by training (`load_data`) and
    production inference (`src.inference`), so both see identical inputs:

    * lower-cases column names,
    * builds a `date` column from `year`, `month`, `day`,
    * converts the missing-value code to NaN in all numeric columns (exact match only),
    * sorts by site and date (required for temporal features / sequences).
    """
    df = df.copy()
    df.columns = [c.lower() for c in df.columns]
    df[DATE_COL] = pd.to_datetime(df[["year", "month", "day"]])
    num = df.select_dtypes("number").columns
    df[num] = df[num].replace(FLUXNET_MISSING, np.nan)
    return df.sort_values([SITE_COL, DATE_COL]).reset_index(drop=True)


def load_data(path: str | Path = DATA_PATH, clean: bool = False) -> pd.DataFrame:
    """Load the dataset and clean it with `prepare_raw`.

    clean=True additionally applies the physical validity rules
    (`apply_validity_rules`: impossible predictor values -> NaN).
    """
    df = prepare_raw(pd.read_csv(path))
    if clean:
        df, report = apply_validity_rules(df)
        return df, report
    return df


# ---------------------------------------------------------------------------
# Physical plausibility rules
# ---------------------------------------------------------------------------
# (name, invalid-mask function, columns set to NaN, reason).  Fixed, physically
# motivated thresholds that can be applied before
# the LOSO split without leakage. 
S1_NOISE_FLOOR_DB = -40.0


def _s2_reflectance_invalid(d):
    b = d[[c for c in S2_BANDS if c != "b1"]]
    return ((b > 1.0) | (b <= 0.0)).any(axis=1)


def _outside(d, cols, lo, hi):
    v = d[cols]
    return ((v < lo) | (v > hi)).any(axis=1)


VALIDITY_RULES = [
    ("s2_reflectance_out_of_range", _s2_reflectance_invalid, S2_COLS,
     "S2 L2A surface reflectance (B2-B12) must lie in (0, 1]: >1 = saturated cloud/snow, "
     "0 = no-data. All bands and indices of that acquisition are invalid."),
    ("s2_b1_zero", lambda d: (d["b1"] <= 0) | (d["b1"] > 1), ["b1"],
     "Aerosol band B1 = 0 is an atmospheric-correction artefact (other bands valid); "
     "B1 enters no index."),
    ("evi_out_of_range", lambda d: _outside(d, ["evi"], -1, 1), ["evi"],
     "EVI = 2.5(NIR-R)/(NIR+6R-7.5B+1) lies in about [-1, 1] for real surfaces; larger "
     "magnitudes come from a near-zero denominator."),
    ("s1_vh_below_noise_floor", lambda d: d["vh"] < S1_NOISE_FLOOR_DB, ["vh"],
     "S1 IW noise-equivalent sigma0 is about -22 to -26 dB; < -40 dB cannot be measured "
     "(separate cluster at -45 to -49 dB = no-data / border noise)."),
    ("s1_vv_below_noise_floor", lambda d: d["vv"] < S1_NOISE_FLOOR_DB, ["vv"], "As for VH."),
    ("air_temperature_range",
     lambda d: _outside(d, ["temperature_2m", "dewpoint_temperature_2m"], 200, 335),
     ["temperature_2m", "dewpoint_temperature_2m"], "2 m air / dew-point temperature in [200, 335] K."),
    (" ", lambda d: _outside(d, LST_RAW, 200, 350), LST_RAW, "MODIS LST in [200, 350] K."),
    ("par_range", lambda d: _outside(d, PAR_RAW, 0, 700), PAR_RAW,
     "Instantaneous PAR in [0, 700] W m-2 (0 is valid at night for that GMT hour)."),
    ("precipitation_negative", lambda d: d["total_precipitation"] < 0, ["total_precipitation"],
     "Precipitation cannot be negative."),
    ("solar_radiation_negative", lambda d: d["surface_solar_radiation_downwards"] < 0,
     ["surface_solar_radiation_downwards"], "Downward shortwave radiation cannot be negative."),
    ("soil_water_range", lambda d: _outside(d, ["volumetric_soil_water_layer_1"], 0, 1),
     ["volumetric_soil_water_layer_1"], "Volumetric soil water in [0, 1] m3 m-3."),
    ("wind_range", lambda d: _outside(d, ["u_component_of_wind_10m", "v_component_of_wind_10m"], -50, 50),
     ["u_component_of_wind_10m", "v_component_of_wind_10m"], "Daily-mean 10 m wind components within ±50 m s-1."),
]


def apply_validity_rules(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Set physically impossible predictor values to NaN (they are then handled
    by the fold-fitted imputer).  Returns (clean df, report)."""
    out = df.copy()
    rows = []
    for name, fn, to_nan, reason in VALIDITY_RULES:
        m = np.asarray(fn(out), dtype=bool)          # NaN comparisons are False
        n_vals = int(out.loc[m, to_nan].notna().sum().sum())
        out.loc[m, to_nan] = np.nan
        rows.append({"rule": name, "n_rows": int(m.sum()),
                     "n_towers": int(out.loc[m, SITE_COL].nunique()),
                     "n_values_set_nan": n_vals,
                     "columns": ", ".join(to_nan) if len(to_nan) <= 4 else
                     f"all {len(to_nan)} S2 bands + indices", "reason": reason})
    return out, pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Data-quality descriptors: carried-forward (stale) satellite observations
# ---------------------------------------------------------------------------
def observation_age(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Days since the satellite values last changed, within each tower.

    S2 / S1 series are daily but filled by carrying the last acquisition forward,
    so the age tells how outdated the
    information is.  Backward-looking and target-free."""
    key = df[cols].round(6).astype(str).agg("|".join, axis=1)
    changed = key.ne(key.groupby(df[SITE_COL]).shift())
    last = df[DATE_COL].where(changed).groupby(df[SITE_COL]).ffill()
    return (df[DATE_COL] - last).dt.days.astype(float)


def add_quality_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["s2_age_days"] = observation_age(out, ["b4", "b8", "b11"])
    out["s1_age_days"] = observation_age(out, S1_COLS)
    return out


# ---------------------------------------------------------------------------
# Within-tower temporal gap filling
# ---------------------------------------------------------------------------
GAP_GROUPS = {"miss_s1": S1_COLS, "miss_par": PAR_RAW, "miss_lst_day": ["lst_day"],
              "miss_lst_night": ["lst_night"], "miss_s2": ["b4"]}


def temporal_impute(df: pd.DataFrame, cols: list[str] | None = None, method: str = "interp",
                    max_gap_days: float = 15, add_flags: bool = True) -> pd.DataFrame:
    """Fill gaps of each predictor from the same tower's own time series.

    method="interp": time-weighted linear interpolation between the previous and
                     next valid observation if they are <= max_gap_days apart
    method="ffill":  last valid observation carried forward if <= max_gap_days old
    
    Longer gaps stay NaN and go to the fold-fitted imputer.  Flags of the original
    missingness are added (missingness is informative: clouds, orbit gaps)."""
    out = df.copy()
    if cols is None:
        cols = [c for c in out.columns if c not in ID_COLS and c not in REDUNDANT_COLS
                and pd.api.types.is_numeric_dtype(out[c]) and out[c].isna().any()]
    if add_flags:
        for flag, src in GAP_GROUPS.items():
            out[flag] = out[src].isna().any(axis=1).astype(float)
    t = (out[DATE_COL] - pd.Timestamp("2000-01-01")).dt.days.to_numpy(float)
    site = out[SITE_COL].to_numpy()
    blocks = [np.flatnonzero(site == s) for s in pd.unique(site)]
    for c in cols:
        v = out[c].to_numpy(float).copy()
        for idx in blocks:
            vs, ts = v[idx], t[idx]
            ok = ~np.isnan(vs)
            if ok.all() or not ok.any():
                continue
            tv, yv = ts[ok], vs[ok]
            pos = np.searchsorted(tv, ts)              # first valid obs at/after t
            prev_i = np.clip(pos - 1, 0, len(tv) - 1)
            next_i = np.clip(pos, 0, len(tv) - 1)
            has_prev, has_next = pos > 0, pos < len(tv)
            if method == "interp":
                gap = tv[next_i] - tv[prev_i]
                fill = ~ok & has_prev & has_next & (gap <= max_gap_days)
                w = (ts - tv[prev_i]) / np.where(gap > 0, gap, 1.0)
                est = yv[prev_i] + w * (yv[next_i] - yv[prev_i])
            elif method == "ffill":
                fill = ~ok & has_prev & ((ts - tv[prev_i]) <= max_gap_days)
                est = yv[prev_i]
            else:
                raise ValueError(method)
            vs[fill] = est[fill]
            v[idx] = vs
        out[c] = v
    return out


def feature_columns(df: pd.DataFrame) -> list[str]:
    """All non-identifier columns, minus exact duplicates."""
    return [c for c in df.columns if c not in ID_COLS and c not in REDUNDANT_COLS]


def check_data(df: pd.DataFrame) -> dict:
    """Basic integrity checks reported in the preprocessing notebook."""
    feats = feature_columns(df)
    num = df[feats].select_dtypes("number")
    eq = [(a, b) for i, a in enumerate(num.columns) for b in num.columns[i + 1:]
          if np.allclose(num[a], num[b], atol=1e-4, equal_nan=True)]
    return {
        "n_rows": len(df),
        "n_sites": df[SITE_COL].nunique(),
        "target_missing": int(df[TARGET].isna().sum()),
        "target_sentinel": int((df[TARGET] <= FLUXNET_MISSING).sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_site_date": int(df.duplicated([SITE_COL, DATE_COL]).sum()),
        "non_numeric_features": [c for c in feats if not pd.api.types.is_numeric_dtype(df[c])],
        "infinite_values": int(np.isinf(num.to_numpy()).sum()),
        "constant_features": [c for c in num.columns if num[c].nunique(dropna=True) <= 1],
        "identical_feature_pairs": eq,
        "features_with_nan": {c: int(n) for c, n in num.isna().sum().items() if n},
    }


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Winsorise each feature to [q_low, q_high] quantiles of the training data.

    Ratio-type vegetation indices (EVI, MTCI, CI_green, ...) explode when the
    denominator approaches zero (clouds/snow/bare soil), producing values that
    are physically meaningless.
    """

    def __init__(self, q_low: float = 0.005, q_high: float = 0.995):
        self.q_low = q_low
        self.q_high = q_high

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_ = np.nanquantile(X, self.q_low, axis=0)
        self.high_ = np.nanquantile(X, self.q_high, axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.low_, self.high_)  # NaN propagates unchanged


class ScaledImputer(BaseEstimator, TransformerMixin):
    """Model-based imputer (KNN or iterative regression) applied in standardised
    space, with missing indicators appended.

    Distances (KNN) and regressions (iterative) must not be dominated by the
    units of the features (e.g. J m-2 vs reflectance), so features are
    standardised with training-fold mean/std, imputed, and transformed back.

    method="knn":       KNNImputer(k neighbours, distance-weighted, nan-euclidean)
                        on a random donor pool of `max_donors` training rows.
    method="iterative": IterativeImputer(BayesianRidge), chained equations,
                        each missing feature regressed on the others.
    All statistics come from the training fold only."""

    def __init__(self, method: str = "knn", n_neighbors: int = 10, max_donors: int = 15000,
                 max_iter: int = 10, add_indicator: bool = True, random_state: int = 42):
        self.method = method
        self.n_neighbors = n_neighbors
        self.max_donors = max_donors
        self.max_iter = max_iter
        self.add_indicator = add_indicator
        self.random_state = random_state

    def fit(self, X, y=None):
        from sklearn.impute import KNNImputer, MissingIndicator
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer
        from sklearn.linear_model import BayesianRidge
        X = np.asarray(X, dtype=float)
        self.mu_ = np.nanmean(X, axis=0)
        sd = np.nanstd(X, axis=0)
        self.mu_ = np.where(np.isnan(self.mu_), 0.0, self.mu_)
        self.sd_ = np.where((sd > 0) & ~np.isnan(sd), sd, 1.0)
        Z = (X - self.mu_) / self.sd_
        if self.method == "knn":
            rng = np.random.default_rng(self.random_state)
            # donor pool: rows without missing values are the useful donors
            idx = (rng.choice(len(Z), self.max_donors, replace=False)
                   if len(Z) > self.max_donors else np.arange(len(Z)))
            self.imp_ = KNNImputer(n_neighbors=self.n_neighbors, weights="distance",
                                   keep_empty_features=True).fit(Z[idx])
        elif self.method == "iterative":
            # skip_complete: only features with missing values are modelled;
            # n_nearest_features: each one regressed on its 20 most correlated features;
            # min/max_value: imputations clamped to the training range (chained
            # regressions diverge when a whole block, e.g. one S2 acquisition, is missing)
            lo, hi = np.nanmin(Z, axis=0), np.nanmax(Z, axis=0)
            self.imp_ = IterativeImputer(estimator=BayesianRidge(), max_iter=self.max_iter,
                                         initial_strategy="median", tol=1e-3,
                                         n_nearest_features=20, skip_complete=True,
                                         min_value=np.where(np.isnan(lo), -np.inf, lo),
                                         max_value=np.where(np.isnan(hi), np.inf, hi),
                                         random_state=self.random_state,
                                         keep_empty_features=True).fit(Z)
        else:
            raise ValueError(self.method)
        self.ind_ = (MissingIndicator(features="missing-only", error_on_new=False).fit(X)
                     if self.add_indicator else None)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        Z = (X - self.mu_) / self.sd_
        out = self.imp_.transform(Z) * self.sd_ + self.mu_
        if self.ind_ is not None and len(self.ind_.features_):
            out = np.hstack([out, self.ind_.transform(X).astype(float)])
        return out


IMPUTERS = ("median", "mean", "knn", "iterative")


def make_imputer(method: str = "median"):
    """Fold-fitted imputer + binary missing indicators."""
    if method in ("median", "mean"):
        return SimpleImputer(strategy=method, add_indicator=True, keep_empty_features=True)
    if method in ("knn", "iterative"):
        return ScaledImputer(method=method)
    raise ValueError(f"unknown imputer {method!r}; choose from {IMPUTERS}")


def build_preprocessor(scale: bool = True, clip: bool = True,
                       impute: bool | str = True) -> Pipeline:
    """Fold-safe preprocessing pipeline.

    clip   -> QuantileClipper (0.5 / 99.5 %) fitted on training fold
    impute -> imputation + binary missing indicators
              True / "median" (default), "mean", "knn", "iterative"
    scale  -> StandardScaler (linear, SVR, NN only)
    """
    steps = []
    if clip:
        steps.append(("clip", QuantileClipper()))
    if impute:
        steps.append(("impute", make_imputer("median" if impute is True else impute)))
    if scale:
        steps.append(("scale", StandardScaler()))
    if not steps:
        steps.append(("passthrough", "passthrough"))
    return Pipeline(steps)
