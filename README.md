# Daily NEE prediction for croplands

## Project overview

This project develops and compares AI models that predict **daily Net Ecosystem
Exchange (NEE)** of croplands from satellite-derived and meteorological predictors, using FLUXNET eddy-covariance
towers as ground truth.

- **Target:** `nee_vut_ref`, in g C m⁻² d⁻¹. NEE > 0 means the ecosystem releases CO₂ (carbon source); NEE < 0 means it takes up CO₂ (carbon sink).
- **Data:** 44,880 tower-days from 56 towers (IGBP CRO and CVM), 2017–2024. See [Training dataset](#training-dataset).
- **Goal:** predict NEE at towers the model has never seen, and get both the magnitude and the direction
  (sink or source) right.

**Validation.** Every model is evaluated with Leave-One-Site-Out cross-validation: each tower is held out once, and the model is trained on the others. Imputation, scaling, feature selection and hyperparameter tuning are all fitted inside each training fold. Metrics are computed per held-out tower and then aggregated across towers:
- regression: RMSE, MAE, R², MBE, Pearson r;
- sink/source classification: balanced accuracy, F1, MCC and confusion matrices.

**Models compared.**
- Baselines: mean predictor, linear and ridge regression.
- Tree ensembles: Random Forest, gradient boosting, XGBoost, LightGBM, CatBoost.
- SVR, MLP, GRU, LSTM.
- A two-stage model: a sink/source classifier, then a separate regressor for each class.

LightGBM with nested, tower-grouped hyperparameter tuning gave the best overall results across both regression
and sink/source metrics.

**Deployable models.** The final version of each model type (fitted on all towers, with 30 selected features) is
exported to ONNX in `models/<run>/`:
- `model.onnx`: the model, including its fitted preprocessing;
- `preprocessing/`: the fitted imputer, scaler and clipper, each saved separately;
- `metadata.json`: target, feature columns, input and output names, required raw columns (and the data sources
  they come from), and other details.

Prediction from raw data applies the same cleaning and feature engineering as training:

```python
from src.inference import NEEPredictor
pred = NEEPredictor("models/lightgbm_fs30__fe_ee20261227").predict(raw_df)   # site_id, date, nee_pred (g C m-2 d-1)
```

The training table is `src.preprocessing.DATA_PATH`: by default the re-extraction `data/data_integrated_cropland_ee20261227.csv`; 

`raw_df` only needs the columns in `metadata["raw_input"]["required_columns"]`: the identifiers, the inputs of the selected engineered features and the selected raw predictors. None of
the exported models uses Sentinel-1, GLDAS or MODIS LST, so production requests only need ERA5-Land, Sentinel-2,
MODIS PAR and the elevation (`metadata["raw_input"]["data_sources"]`). 

### Repository structure

| Path | Content |
|---|---|
| `data/data_integrated_cropland.csv` | original training dataset (FLUXNET + Earth Engine predictors) |
| `data/data_integrated_cropland_ee20261227.csv` | its Earth Engine re-extraction with the API's code (`feature_extraction/`): current training table (`src.preprocessing.DATA_PATH`) |
| `notebooks/00_eda.ipynb` … `06_two_stage_model.ipynb` | EDA, preprocessing, feature engineering, feature selection, ML, DL, evaluation, two-stage model |
| `notebooks/models/` | one notebook per model: data → configuration → LOSO evaluation → final model → ONNX export |
| `src/` | reusable code: loading and preprocessing, feature engineering and selection, models, validation, metrics, plots, ONNX export and inference |
| `scripts/` | long LOSO experiments, which write to `results/` |
| `tests/` | checks of the feature-input lineage and of the exported metadata (`python -m pytest tests -q`) |
| `feature_extraction/` | re-extraction of the Earth Engine predictors of the training table with the API's code, in batches of ≤ 5000 rows ([README](feature_extraction/README.md)) |
| `results/` | metrics and predictions per tower, configurations, figures, conclusions |
| `models/` | exported models |

Setup: Python 3.11 and `pip install -r requirements.txt`.

---

## Training dataset

`data/data_integrated_cropland.csv` holds one row per tower-day:
- FLUXNET identifiers and flux variables;
- predictors extracted from Google Earth Engine at the tower's location and date.

It is built in three steps.

### 1. Download the FLUXNET2015/ICOS & AmeriFlux  daily data

The flux data are the daily `FULLSET` files (`_DD_`) of FLUXNET-format products, downloaded from the official portals.
Each row's source file is recorded in the `filename` column.

| Files | Product | 
|---|---|
| `AMF_<SITE>_FLUXNET_FULLSET_DD_<years>_<version>.csv` | AmeriFlux FLUXNET product ([ameriflux.lbl.gov](https://ameriflux.lbl.gov)) | 
| `FLX_<SITE>_FLUXNET2015_FULLSET_DD_<years>_beta-3.csv` | European sites in FLUXNET2015 format, extended to 2020, release beta-3 ([fluxnet.org](https://fluxnet.org)) | 

The original FLUXNET2015 release ends in 2014, so the towers and years used here come from these two newer products.

### 2. Select cropland towers and good-quality days

1. **Land cover:** keep the towers whose IGBP class is **CRO** (croplands) or **CVM** (cropland/natural vegetation
   mosaics). This gives 56 towers.
2. **Quality of the target:** keep only days with **`NEE_VUT_REF_QC` ≥ 0.8**, that is, at least 80 % of the day's
   half-hours are measured or good-quality gap-filled. Days below 0.8 are removed.
3. **Period:** keep days from **2017 onwards**, when Sentinel-2 surface reflectance becomes available.

From the FLUXNET columns the table keeps the identifiers, NEE variants, QC flags, random uncertainty and
`GPP_NT_VUT_REF`. These columns are never used as predictors: `ID_COLS` in `src/preprocessing.py` excludes them,
because they would leak the target.

### 3. Extract the predictors from Google Earth Engine

For every remaining row, the predictors are extracted from Google Earth Engine using the tower's `longitude`,
`latitude` and the date (`year`, `month`, `day`). The extraction code is in the inference API project
(`co2-imax-prediction`):

- `app/utils/dataset_fetchers.py`: one function per data source (collection, bands, spatial scale);
- `app/utils/ee_utils.py`: point sampling and daily aggregation;
- `app/utils/vegetation_indices.py`: the Sentinel-2 vegetation indices.

| Source (Earth Engine collection) | Variables in the dataset | Sampling |
|---|---|---|
| ERA5-Land hourly (`ECMWF/ERA5_LAND/HOURLY`) | `temperature_2m`, `dewpoint_temperature_2m`, `u_component_of_wind_10m`, `v_component_of_wind_10m`, `surface_solar_radiation_downwards`, `surface_sensible_heat_flux`, `total_precipitation`, `evaporation_from_bare_soil`, `volumetric_soil_water_layer_1`, `leaf_area_index_high_vegetation`, `leaf_area_index_low_vegetation` | mean of the day's images, 1 km |
| Sentinel-2 L2A harmonized (`COPERNICUS/S2_SR_HARMONIZED`) | bands `B1`–`B12`, `B8A` | cloud-masked with the scene classification layer (SCL), mean of the acquisitions within ±5 days, 30 m |
| Vegetation indices computed from the Sentinel-2 bands (`calculate_indices`) | `NDVI`, `EVI`, `EVI2`, `tcg`, `tcw`, `ndmi`, `savi`, `MCARI2`, `NDYI`, `GARI`, `LSWI`, `DVI`, `FCVI`, `nbr`, `ndre1`–`ndre3`, `mtci`, `MSAVI2`, `NDWI`, `ci_green`, `ci_re1`–`ci_re3`, `green_nir`, `nir_swir2`, `blue_green`, `swir2_nir`, `gndvi` | — |
| Sentinel-1 GRD (`COPERNICUS/S1_GRD`, IW mode, VV+VH) | `VV`, `VH` (dB) | mean of the acquisitions within ±5 days, 10 m |
| MODIS LST (`MODIS/061/MOD21C1`) | `LST_Day`, `LST_Night` (K) | daily, 1 km |
| MODIS PAR (`MODIS/062/MCD18C2`) | `GMT_0900_PAR`, `GMT_1200_PAR`, `GMT_1500_PAR`, `GMT_2100_PAR` (W m⁻²) | daily, 500 m |
| GLDAS-2.1 Noah 3-hourly (`NASA/GLDAS/V021/NOAH/G025/T3H`) | `SoilMoi0_10cm_inst`, `SoilMoi40_100cm_inst`, `Wind_f_inst` | mean of the day's images, 1 km |

Notes on the extracted values:
- **Missing values:** when no image is available (for example, cloudy Sentinel-2 scenes or Sentinel-1 orbit gaps),
  the value is written as `-9999`. `src/preprocessing.prepare_raw` converts this code to NaN.
- **Sentinel-2 and Sentinel-1 repeat over several days.** Because of the ±5-day window, consecutive days share the
  same acquisitions. 
- **Unused fetchers:** `dataset_fetchers.py` also contains AgERA5 and further GLDAS variables, which are not part of this training set.
- **Re-extraction.** `feature_extraction/` samples these predictors again for every row of the training table with the API's current code. 

### 4. Merge the sources into the training table

Each Earth Engine source is sampled separately and returns its own table. Every table carries the same row keys:
`id` (a unique identifier given to each tower-day before extraction), `year`, `month`, `day`, `latitude` and
`longitude`. The tables are then merged into one row per tower-day:

1. **Merge the predictor tables.** The source tables are joined with inner merges on
   `id, year, month, day, latitude, longitude`. The API project applies the same pattern in
   `app/services/ee_service.py` (`fetch_ee_data`).
2. **Attach the FLUXNET columns.** The merged predictors are joined back to the filtered FLUXNET rows from step 2. This adds `SITE_ID`, `filename`, `IGBP`, the NEE variants, the QC flags, the random uncertainty and `GPP_NT_VUT_REF`.


