"""Checks that the feature lineage map (src.feature_engineering.feature_inputs)
matches what build_features actually computes, and that the exported models list
the minimum raw input.

    python -m pytest tests -q
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.feature_engineering import (build_features, engineering_inputs,  # noqa: E402
                                     feature_inputs, required_raw_columns)
from src.inference import NEEPredictor, uses_legacy_precipitation  # noqa: E402
from src.preprocessing import DATE_COL, SITE_COL  # noqa: E402

RANGES = {  # plausible values, chosen so that no clip / threshold hides a change
    "temperature_2m": (280, 300), "dewpoint_temperature_2m": (260, 275),
    "surface_solar_radiation_downwards": (1e6, 3e7), "surface_sensible_heat_flux": (-5e6, 5e6),
    "total_precipitation": (0, 0.05), "lst_day": (270, 320), "lst_night": (260, 290),
    "ndvi": (0.1, 0.9), "evi2": (0.1, 0.8), "b8": (0.1, 0.5), "latitude": (30, 50),
    "volumetric_soil_water_layer_1": (0.1, 0.45),
}


def _frame(seed):
    """Two towers (northern and southern hemisphere), 150 days each, random inputs."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2020-01-01", periods=150)
    parts = []
    for site, sign in (("north", 1), ("south", -1)):
        d = pd.DataFrame({SITE_COL: site, DATE_COL: days})
        for c in engineering_inputs(True):
            lo, hi = RANGES.get(c, (-5, 5) if "component" in c else (10, 200))
            d[c] = rng.uniform(lo, hi, len(d))
        d["latitude"] = sign * d["latitude"].iloc[0]
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


@pytest.mark.parametrize("temporal", [True, False])
def test_map_lists_every_engineered_feature(temporal):
    df = _frame(0)
    engineered = set(build_features(df, temporal=temporal).columns) - set(df.columns)
    assert engineered == set(feature_inputs(temporal))


@pytest.mark.parametrize("temporal", [True, False])
def test_each_feature_depends_exactly_on_its_listed_inputs(temporal):
    df, other = _frame(0), _frame(1)
    lineage = feature_inputs(temporal)
    base = build_features(df, temporal=temporal)
    for c in engineering_inputs(temporal):
        d = df.copy()
        d[c] = -d[c] if c == "latitude" else other[c]
        out = build_features(d, temporal=temporal)
        changed = {f for f in lineage if not out[f].equals(base[f])}
        expected = {f for f, cols in lineage.items() if c in cols}
        assert changed == expected, f"{c}: changes {sorted(changed)}, map says {sorted(expected)}"


def test_required_columns_rebuild_the_features():
    features = ["apar_nirv", "ndvi_mean_15d", "doy_sin", "par_mean", "mtci", "elevation"]
    df = _frame(0).assign(mtci=1.0, elevation=100.0)
    need = required_raw_columns(True, features)
    assert "lst_day" not in need and "v_component_of_wind_10m" not in need
    minimal = df[[c for c in df.columns if c in need or c == DATE_COL]]
    minimal = minimal.assign(**{c: np.nan for c in engineering_inputs(True) if c not in need})
    pd.testing.assert_frame_equal(build_features(minimal)[features], build_features(df)[features])


@pytest.mark.parametrize("meta_path", sorted(ROOT.glob("models/*/metadata.json")),
                         ids=lambda p: p.parent.name)
def test_exported_metadata_is_up_to_date(meta_path):
    meta = json.loads(meta_path.read_text())
    temporal = meta["feature_engineering"]["temporal"]
    required = meta["raw_input"]["required_columns"]
    assert required == required_raw_columns(temporal, meta["feature_columns"])


def test_legacy_precipitation_models_are_refused(tmp_path):
    legacy = [p for p in sorted(ROOT.glob("models/*/metadata.json"))
              if uses_legacy_precipitation(json.loads(p.read_text()))]
    if not legacy:
        pytest.skip("no model exported with the old precipitation definition")
    with pytest.raises(ValueError, match="old precipitation definition"):
        NEEPredictor(legacy[0].parent)
