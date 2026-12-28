# Re-extracting the training predictors from Google Earth Engine

This folder samples the Earth Engine predictors again for every row of `data/data_integrated_cropland.csv`. It uses
the same code as the inference API, so the training data and the API inputs come from the same, current version of
the Earth Engine collections.

## Files

| File | Content |
|---|---|
| `extract_features.py` | command-line script: batching, retries, saved batches, merge, indices, comparison |
| `sources.py` | the seven sources: collection, bands, scale and time window, as in the API's `dataset_fetchers.py` |
| `ee_utils.py` | point sampling; verbatim copy of the API's `app/utils/ee_utils.py` |
| `vegetation_indices.py` | Sentinel-2 indices (`calculate_indices`); verbatim copy of the API's `app/utils/vegetation_indices.py` |

Do not edit the two copies here. Change them in the API and copy them again, so that training and production stay
identical.

## Sources

| Source | Collection | Columns | Sampling |
|---|---|---|---|
| `era5` | `ECMWF/ERA5_LAND/HOURLY` | 10 ERA5-Land variables | mean of the day's hourly images; `total_precipitation`: sum of the day's `total_precipitation_hourly` values, 1 km |
| `gldas` | `NASA/GLDAS/V021/NOAH/G025/T3H` | `SoilMoi0_10cm_inst`, `SoilMoi40_100cm_inst`, `Wind_f_inst` | mean of the day's images, 1 km |
| `lst` | `MODIS/061/MOD21C1` | `LST_Day`, `LST_Night` | daily, 1 km |
| `par` | `MODIS/062/MCD18C2` | `GMT_0900_PAR` … `GMT_2100_PAR` | daily, 500 m |
| `sentinel1` | `COPERNICUS/S1_GRD` (IW, VV+VH) | `VV`, `VH` | mosaic of the images within ±5 days, 10 m |
| `sentinel2` | `COPERNICUS/S2_SR_HARMONIZED` (SCL cloud mask) | `B1`–`B12`, `B8A`, plus the 29 indices | mosaic of the images within ±5 days, 30 m |
| `elevation` | `CGIAR/SRTM90_V4` | `Elevation` | static, 90 m (the API's `sampleElevation`) |

The identifiers, FLUXNET fluxes, QC flags and `IGBP` are not extracted; they are copied from the training table.


The API's extra GLDAS layer (`SoilMoi100_200cm_inst`) is left out.

**Precipitation.** The hourly ERA5-Land band `total_precipitation` is a running total that grows from 00 UTC and
resets each day. The original training column `total_precipitation` is the daily mean of that running total, so it is not the daily precipitation: it is lower, and it depends on the time of day the rain fell. The extraction does not sample that band. It writes the real daily total (m) under the same name, `total_precipitation`: the sum of the day's hourly values of `total_precipitation_hourly`, as in the API's `total_precipitation` context column. Models exported before this change were trained on the old daily mean and are refused by `NEEPredictor`.

## Earth Engine limits

One request (`getInfo`) can return at most **5000 features**. The rows are therefore sorted by
`id` and sent in batches of at most 5000 rows (`--batch-size`). The results are concatenated afterwards.

* **Saved batches.** Each batch is written to `output/<run>/raw/<source>/batch_NNNN.csv` as soon as it arrives. If
  the run stops, for example on a quota error or a lost connection, run the same command again: saved batches are
  not requested again.
* **Retries.** Rate-limit and server errors ("Too many concurrent aggregations", 429, 503 …) are retried after
  30 s, 60 s, 120 s … (`--wait`, `--max-retries`).
* **Heavy batches.** A batch that hits "Computation timed out" or "User memory limit exceeded" is split in two
  (down to `--min-batch` rows), and the parts are concatenated. The source's next batches are then sent directly in
  equal pieces of at most half the smallest size that failed, so the failed attempts at larger sizes are not repeated for every batch; the pieces
  are concatenated, so each saved batch file still holds the whole batch. Sentinel-1 and Sentinel-2 are the heaviest
  sources (in the first full run, Sentinel-2 requests of 625 rows sometimes exceeded the memory limit; 312 rows worked, at
  about 8–10 minutes per 5000-row batch).

## Running

Install `earthengine-api` (it is in `requirements.txt`). Then authenticate either with the service-account key used
by the API (`--key` or `$GOOGLE_APPLICATION_CREDENTIALS`) or with `earthengine authenticate`. From the repository
root:

```sh
# quick test: 200 rows, all sources
python -m feature_extraction.extract_features --key ../code/service-account.json --limit 200 --run-dir feature_extraction/output/test

# full extraction (resumable: run the same command again after an interruption)
python -m feature_extraction.extract_features --key ../code/service-account.json

# rebuild the table from the saved batches, without calling Earth Engine
python -m feature_extraction.extract_features --assemble-only
```

Options: `--sources era5 par sentinel2` (a subset), `--project <gcp-project>`, `--output`, `--run-dir`. The run
directory is tied to its settings (input rows, `--limit`, `--batch-size`); the script refuses to mix batches from
different settings.

## Output

* `data/data_integrated_cropland_ee<YYYYMMDD>.csv`: a copy of the training table with every extracted column
  replaced by the new values. It has the same rows and column order; `total_precipitation` is the daily total. `-9999` (no image) is stored as an
  empty value, as in the training table. **The original `data_integrated_cropland.csv` is never modified.**
* `output/<run>/comparison.csv`: for each extracted column, against the training table:
  * the share of identical values;
  * Pearson r;
  * the mean, median absolute and median relative difference;
  * the missing values before and after.
  * `note`: for a column whose definition changed (`total_precipitation`), what changed.
* `output/<run>/manifest.json`: the settings, the sources, the start and end time, and the missing values per column.

To train on a new extraction, set the environment variable `NEE_DATA_PATH` to the new file (or change the default
`DATA_PATH` in `src/preprocessing.py`) and run the pipeline again.
