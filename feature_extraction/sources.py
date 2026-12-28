"""Earth Engine sources of the training predictors.

Collections, bands, scales and time windows are those of the inference API:

* the API's GLDAS fetcher also samples SoilMoi100_200cm_inst, which is not in the
  training set and is not extracted here;
* `total_precipitation` is the daily precipitation total (m): the sum of the day's values
  of the de-accumulated band `total_precipitation_hourly`, computed as in the API. 
* Elevation is sampled from SRTM (CGIAR/SRTM90_V4, 90 m) with the API's
  sampleElevation. 
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

# Daily window of the API fetchers (dataset_fetchers.days_window): +-5 days around the date
DAYS_WINDOW = 10


@dataclass(frozen=True)
class Source:
    name: str
    collection: str
    bands: tuple[str, ...]
    scale: int            # sampling scale (m)
    kind: str             # "daily" (mean of the day's images), "sentinel2", "sentinel1", "static"
    # ((source band, output column), ...): bands summed over the day instead ("daily" only)
    sum_bands: tuple[tuple[str, str], ...] = ()

    @property
    def columns(self) -> tuple[str, ...]:
        """Columns returned for every row: the averaged bands, then the summed ones."""
        return self.bands + tuple(out for _, out in self.sum_bands)


SOURCES = {s.name: s for s in [
    Source("era5", "ECMWF/ERA5_LAND/HOURLY", (
        "dewpoint_temperature_2m", "evaporation_from_bare_soil", "leaf_area_index_high_vegetation",
        "leaf_area_index_low_vegetation", "u_component_of_wind_10m",
        "volumetric_soil_water_layer_1", "temperature_2m", "v_component_of_wind_10m",
        "surface_sensible_heat_flux", "surface_solar_radiation_downwards"), 1000, "daily",
        sum_bands=(("total_precipitation_hourly", "total_precipitation"),)),
    Source("gldas", "NASA/GLDAS/V021/NOAH/G025/T3H",
           ("SoilMoi0_10cm_inst", "SoilMoi40_100cm_inst", "Wind_f_inst"), 1000, "daily"),
    Source("lst", "MODIS/061/MOD21C1", ("LST_Day", "LST_Night"), 1000, "daily"),
    Source("par", "MODIS/062/MCD18C2",
           ("GMT_0900_PAR", "GMT_1200_PAR", "GMT_1500_PAR", "GMT_2100_PAR"), 500, "daily"),
    Source("sentinel1", "COPERNICUS/S1_GRD", ("VV", "VH"), 10, "sentinel1"),
    Source("sentinel2", "COPERNICUS/S2_SR_HARMONIZED",
           ("B2", "B3", "B4", "B8", "B11", "B12", "B1", "B5", "B6", "B7", "B9", "B8A"), 30, "sentinel2"),
    Source("elevation", "CGIAR/SRTM90_V4", ("elevation",), 90, "static"),
]}


def fetch(source: Source, rows: pd.DataFrame) -> pd.DataFrame:
    """Sample `source` at every row (id, year, month, day, longitude, latitude).

    One Earth Engine request (getInfo) per call, so `rows` must have at most 5000
    rows (the number of elements a collection request can return)."""
    from . import ee_utils as eu   # imports `ee`; only needed when extracting

    points = eu.dataframe2Collection(rows)
    bands = list(source.bands)
    if source.kind == "daily":
        sampled = points.map(lambda f: eu.sampleDaily(f, bands, source.collection, scale=source.scale,
                                                      sum_bands=dict(source.sum_bands) or None))
    elif source.kind == "sentinel2":
        sampled = points.map(lambda f: eu.sampleDaily_sentinel2(f, bands, source.collection, source.scale,
                                                                days_window=DAYS_WINDOW))
    elif source.kind == "sentinel1":
        sampled = points.map(lambda f: eu.sampleDailyS1(f, bands, source.scale, days_window=DAYS_WINDOW))
    elif source.kind == "static":   # SRTM elevation, as the API's get_elevation_data
        sampled = points.map(eu.sampleElevation)
    else:
        raise ValueError(f"unknown source kind {source.kind!r}")
    info = sampled.getInfo()
    return pd.DataFrame([feature["properties"] for feature in info["features"]])
