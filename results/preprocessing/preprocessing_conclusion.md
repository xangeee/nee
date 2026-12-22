### Summary of the extended preprocessing checks

| Check / step | Finding | Decision |
|---|---|---|
| Missing-value codes (-9999, -999, 9999, -6999, text) in **all 100 columns** | -9999 only in `nee_vut_ref_randunc` (481 days); no predictor, identifier or the target contains a code | `load_data` replaces exact -9999 in all numeric columns (no effect on predictors) |
| Duplicates, types, infinite / constant / identical columns | none, except `ndmi` = `lswi` = `ndwi` | keep `ndmi` only (unchanged) |
| Target | no NaN, plausible range, QC ≥ 0.81, extremes are real crop dynamics | keep all days, never transform NEE |
| Physical validity rules | 1 259 impossible predictor values (S2 reflectance outside (0, 1], B1 = 0, EVI outside [−1, 1], S1 < −40 dB); meteorology/LST/PAR/soil water all valid | implemented (`apply_validity_rules`, `load_data(clean=True)`); performance-neutral (see below) |
| Stale carried-forward S2/S1 data | 81 % of S2 days repeat the previous acquisition (age ≤ 9 d) | `s2_age_days`, `s1_age_days` implemented; no gain → not added to the feature set |
| Missing data | S1 12.8 %, PAR 4.2 %, LST 3–3.5 %; no tower fully missing; missingness is informative (cloudy days) | keep missing-value indicators with every imputer |
| Imputation method | see below | keep fold-fitted **median + indicators** (Ridge/SVR/MLP/RF) and **native NaN** (boosting) |

**Reconstruction accuracy vs. downstream skill.** When known values of held-out towers are hidden, the multivariate and
temporal imputers recover them far better than the median (NRMSE 0.3–0.6 instead of ≈ 1.0): KNN and clamped iterative
imputation are best for LST and PAR (they exploit air temperature, radiation and the other PAR hours), within-tower
interpolation / carry-forward is best for NDVI and S1 backscatter (slowly varying, autocorrelated series), and iterative
regression fails when a whole S2 acquisition is missing (NRMSE 1.3). However, **better reconstructed predictors do not
translate into better NEE predictions for unseen towers**:

* Across 3 model families and 7 imputation strategies the tower-mean RMSE changes by at most ±0.02 (Ridge, LightGBM) and
  −0.02 … +0.07 (MLP); no difference is significant in a paired Wilcoxon test over the 56 towers (all p > 0.17), and the
  number of towers that improve is always close to half (22–32 of 56).
* These differences are of the same size as the effect of only changing the random seed (MLP: RMSE 2.045–2.138, SD 0.04;
  LightGBM: 1.980–1.993), i.e. they are training noise.
* Why: the gappy variables are partly redundant with complete ones (ERA5 temperature, radiation and soil moisture,
  backward rolling means, other spectral indices), and the missing-value indicators already tell the model *that* a value
  is missing (e.g. a cloudy day). The prediction error is dominated by between-tower differences (crop type, management),
  not by the ~5 % imputed values.
* KNN (≈ 17 s per fold) and iterative imputation (≈ 2 min per fold) are 40–300 × more expensive than the median and,
  unlike it, are not robust (iterative diverges without clamping).
* Within-tower interpolation uses future predictor values (retrospective only) and degraded the MLP (+0.07 RMSE);
  carry-forward is operationally valid but gives no significant gain.

**Validity rules.** Setting the 1 259 impossible values to NaN changes the RMSE by −0.003 (Ridge), +0.004 (LightGBM) and
+0.03 (MLP, within its seed noise); not significant (p ≥ 0.36). The rules are scientifically correct and are kept
available as `load_data(clean=True)`, but the default pipeline and all reported results remain those computed without
them (the effect is negligible, and switching would make the stored results inconsistent with the code). The staleness
features did not help either (LightGBM −0.001, MLP +0.05; p ≥ 0.06).

**Final preprocessing (unchanged):** missing-value codes → NaN; duplicate indices removed; fold-fitted 0.5–99.5 %
winsorisation + median imputation + missing indicators + standardisation for linear/SVR/NN models, median imputation +
indicators for RF/GB, native NaN handling for LightGBM/CatBoost/XGBoost/HGB. The final LightGBM model therefore does not
need to be retrained.
