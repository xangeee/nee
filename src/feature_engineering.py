"""Feature engineering for daily cropland NEE.

All features are computed per tower from that tower's own predictors only, 
so they can be built once before the LOSO split without leakage: 
at prediction time for an unseen tower the same features are computable 
from its reanalysis data.

Temporal features are strictly backward-looking (window ends on the current
day).

"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .preprocessing import DATE_COL, SITE_COL

K0 = 273.15
PAR_COLS = ["gmt_0900_par", "gmt_1200_par", "gmt_1500_par", "gmt_2100_par"]


def _sat_vp_kpa(t_c):
    """Saturation vapour pressure (Tetens, kPa)."""
    return 0.6108 * np.exp(17.27 * t_c / (t_c + 237.3))


def _day_length_hours(lat_deg, doy):
    """Astronomical day length (h) — controls photoperiod and daily light sum."""
    decl = 0.409 * np.sin(2 * np.pi * doy / 365.0 - 1.39)
    x = -np.tan(np.deg2rad(lat_deg)) * np.tan(decl)
    return 24.0 / np.pi * np.arccos(np.clip(x, -1.0, 1.0))


def add_physical_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["t2m_c"] = out["temperature_2m"] - K0
    out["td2m_c"] = out["dewpoint_temperature_2m"] - K0
    es = _sat_vp_kpa(out["t2m_c"])
    ea = _sat_vp_kpa(out["td2m_c"])
    out["vpd_kpa"] = (es - ea).clip(lower=0)          # atmospheric dryness
    out["rh"] = (ea / es).clip(upper=1.0)
    out["wind10"] = np.hypot(out["u_component_of_wind_10m"], out["v_component_of_wind_10m"])
    out["ssrd_mj"] = out["surface_solar_radiation_downwards"] / 1e6
    out["shf_mj"] = out["surface_sensible_heat_flux"] / 1e6
    out["precip_mm"] = out["total_precipitation"] * 1000.0   # daily total (m -> mm)
    out["par_mean"] = out[PAR_COLS].mean(axis=1, skipna=True)  # NaN if all missing
    out["lst_day_c"] = out["lst_day"] - K0
    out["lst_night_c"] = out["lst_night"] - K0
    out["lst_range"] = out["lst_day"] - out["lst_night"]
    out["lst_minus_t2m"] = out["lst_day"] - out["temperature_2m"]  # canopy water stress proxy

    # Light-use-efficiency style proxies: GPP ~ eps * fAPAR * PAR
    out["apar_ndvi"] = out["ndvi"] * out["ssrd_mj"]
    out["apar_evi2"] = out["evi2"] * out["ssrd_mj"]
    out["apar_nirv"] = out["ndvi"] * out["b8"] * out["ssrd_mj"]   # NIRv * radiation
    out["nirv"] = out["ndvi"] * out["b8"]

    # Seasonality, hemisphere-adjusted so that phase means the same season
    doy = out[DATE_COL].dt.dayofyear.astype(float)
    doy_adj = np.where(out["latitude"] < 0, (doy + 182.5) % 365.25, doy)
    out["doy_sin"] = np.sin(2 * np.pi * doy_adj / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy_adj / 365.25)
    out["day_length_h"] = _day_length_hours(out["latitude"].to_numpy(), doy.to_numpy())
    return out


def _site_rolling(g: pd.DataFrame) -> pd.DataFrame:
    """Backward-looking, calendar-based windows."""
    g = g.set_index(DATE_COL)
    res = pd.DataFrame(index=g.index)
    gdd = (g["t2m_c"] - 10.0).clip(lower=0)
    res["t2m_mean_7d"] = g["t2m_c"].rolling("7D", min_periods=1).mean()
    res["t2m_mean_30d"] = g["t2m_c"].rolling("30D", min_periods=1).mean()
    res["gdd10_sum_90d"] = gdd.rolling("90D", min_periods=1).sum()
    res["precip_sum_7d"] = g["precip_mm"].rolling("7D", min_periods=1).sum()
    res["precip_sum_30d"] = g["precip_mm"].rolling("30D", min_periods=1).sum()
    res["vpd_mean_7d"] = g["vpd_kpa"].rolling("7D", min_periods=1).mean()
    res["ssrd_mean_7d"] = g["ssrd_mj"].rolling("7D", min_periods=1).mean()
    res["swc1_mean_30d"] = g["volumetric_soil_water_layer_1"].rolling("30D", min_periods=1).mean()
    res["swc1_anom_30d"] = g["volumetric_soil_water_layer_1"] - res["swc1_mean_30d"]
    # Crop phenology: green-up / senescence and stage relative to recent peak
    res["ndvi_max_60d"] = g["ndvi"].rolling("60D", min_periods=1).max()
    res["ndvi_rel_max60"] = g["ndvi"] / res["ndvi_max_60d"].where(res["ndvi_max_60d"] > 0.05)
    res["ndvi_mean_15d"] = g["ndvi"].rolling("15D", min_periods=1).mean()
    res["ndvi_mean_45d"] = g["ndvi"].rolling("45D", min_periods=1).mean()
    res["ndvi_trend"] = res["ndvi_mean_15d"] - res["ndvi_mean_45d"]  # >0 green-up, <0 senescence
    res["evi2_trend"] = (g["evi2"].rolling("15D", min_periods=1).mean()
                         - g["evi2"].rolling("45D", min_periods=1).mean())
    res["lst_day_mean_7d"] = g["lst_day_c"].rolling("7D", min_periods=1).mean()
    return res.reset_index(drop=True)


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Requires df sorted by site/date and add_physical_features applied."""
    parts = [_site_rolling(g).set_axis(g.index) for _, g in df.groupby(SITE_COL, sort=False)]
    return pd.concat([df, pd.concat(parts).loc[df.index]], axis=1)


# Meaning of the raw column total_precipitation that precip_mm is computed from: the daily
# precipitation total (m, sum of ERA5-Land's total_precipitation_hourly). The original
# training table held the daily mean of ERA5-Land's running total under the same name.
# Exported models record this value in metadata["raw_input"]["total_precipitation"];
# NEEPredictor refuses models that use precipitation without it.
PRECIPITATION_DEFINITION = "daily_total"


ENGINEERED_RAW_DROP = [
    # Raw columns superseded by unit-converted versions (identical information)
    "temperature_2m", "dewpoint_temperature_2m", "lst_day", "lst_night",
    "surface_solar_radiation_downwards", "surface_sensible_heat_flux",
    "total_precipitation",
]


# Lineage of every engineered feature: the raw columns (after prepare_raw) it is
# computed from.  Used to list the minimum raw input of an exported model.
# tests/test_feature_inputs.py checks this map against build_features.
_T, _TD = "temperature_2m", "dewpoint_temperature_2m"
_SSRD, _P, _SWC = "surface_solar_radiation_downwards", "total_precipitation", "volumetric_soil_water_layer_1"
PHYSICAL_FEATURE_INPUTS = {
    "t2m_c": [_T], "td2m_c": [_TD], "vpd_kpa": [_T, _TD], "rh": [_T, _TD],
    "wind10": ["u_component_of_wind_10m", "v_component_of_wind_10m"],
    "ssrd_mj": [_SSRD], "shf_mj": ["surface_sensible_heat_flux"], "precip_mm": [_P],
    "par_mean": PAR_COLS,
    "lst_day_c": ["lst_day"], "lst_night_c": ["lst_night"], "lst_range": ["lst_day", "lst_night"],
    "lst_minus_t2m": ["lst_day", _T],
    "apar_ndvi": ["ndvi", _SSRD], "apar_evi2": ["evi2", _SSRD], "apar_nirv": ["ndvi", "b8", _SSRD],
    "nirv": ["ndvi", "b8"],
    # + the date (year / month / day); latitude flips the season in the southern hemisphere
    "doy_sin": ["latitude"], "doy_cos": ["latitude"], "day_length_h": ["latitude"],
}
TEMPORAL_FEATURE_INPUTS = {
    "t2m_mean_7d": [_T], "t2m_mean_30d": [_T], "gdd10_sum_90d": [_T],
    "precip_sum_7d": [_P], "precip_sum_30d": [_P], "vpd_mean_7d": [_T, _TD], "ssrd_mean_7d": [_SSRD],
    "swc1_mean_30d": [_SWC], "swc1_anom_30d": [_SWC],
    "ndvi_max_60d": ["ndvi"], "ndvi_rel_max60": ["ndvi"], "ndvi_mean_15d": ["ndvi"],
    "ndvi_mean_45d": ["ndvi"], "ndvi_trend": ["ndvi"], "evi2_trend": ["evi2"],
    "lst_day_mean_7d": ["lst_day"],
}
IDENTIFIER_INPUTS = [SITE_COL, "year", "month", "day"]


def feature_inputs(temporal: bool) -> dict[str, list[str]]:
    """Engineered feature -> raw input columns, for build_features(temporal=...)."""
    return PHYSICAL_FEATURE_INPUTS | (TEMPORAL_FEATURE_INPUTS if temporal else {})


def engineering_inputs(temporal: bool) -> list[str]:
    """Every raw column read by build_features(temporal=...)."""
    return list(dict.fromkeys(c for cols in feature_inputs(temporal).values() for c in cols))


def required_raw_columns(temporal: bool, features: list[str]) -> list[str]:
    """Minimum raw input to build `features`: the identifiers, the inputs of the
    selected engineered features and the selected raw predictors (in that order).
    Inputs of engineered features that were not selected are not required."""
    lineage = feature_inputs(temporal)
    need = list(IDENTIFIER_INPUTS)
    for f in features:
        need += lineage.get(f, [f])
    return list(dict.fromkeys(need))


def build_features(df: pd.DataFrame, temporal: bool = True) -> pd.DataFrame:
    """Return df with engineered features; select predictors with preprocessing.feature_columns."""
    out = add_physical_features(df)
    if temporal:
        out = add_temporal_features(out)
    return out.drop(columns=ENGINEERED_RAW_DROP)

