# Gear tooth surface-damage PHM (PHM Data Challenge US 2026)

Reusable pipeline for turning the organiser's vibration condition indicators and tooth
photographs into a damage health indicator, and for training edge-deployable models
(< 30 MB, ~3 s inference on Jetson / Raspberry Pi).

## Layout
```
gearphm/            library: config, io_hdf5 (loader), photos (catalog), features (minute/run tables),
                    damage_image (per-image metric), analysis (DataFrame -> DataFrame), plots (DataFrame -> Figure)
scripts/01,02,04    expensive cached stages (HDF5 -> parquet, photo catalog, image scoring)
scripts/03,05,06    thin wrappers that call gearphm.analysis / plots and save tables + figures
scripts/gear_phm_analysis.ipynb   the walkthrough: load -> features -> indicators -> image damage -> relationship
gearphm/vision/     image pipeline, one module per step: load, denoise, enhance, roi, classical, metrics, viz
scripts/image_pipeline.ipynb      step-by-step image pipeline on Exp-A/B/C photos (steps 1-5a run, 5b-7 planned)
docs/pipeline.md    pipeline definition, decisions and open points
reports/figures/    generated figures
```

## Interactive use
The notebook runs on the `Python (gear_phm)` kernel (registered from the venv with
`python -m ipykernel install --user --name gear_phm`). It reads the parquet caches written by
scripts 01, 02 and 04 and recomputes every analysis and figure through library calls, so a change
in `gearphm` is visible by re-running the cells. Re-execute headless with
`jupyter nbconvert --to notebook --execute --inplace scripts/gear_phm_analysis.ipynb`.

## Setup
```
python -m venv %USERPROFILE%\venvs\gear_phm      # any location outside OneDrive
%USERPROFILE%\venvs\gear_phm\Scripts\pip install -e .[notebooks]     # add ,unet for the U-Net (script 07)
set GEARPHM_DATA_ROOT=%USERPROFILE%\Data\gear_tooth_PHMDataChallengeUS_2026  # this is the default
git config filter.nbstrip.clean "python tools/nbstrip.py"                    # notebooks are committed without outputs
```
The repository holds code only. The data comes from the PHM North America 2026 Data Challenge and is not included:
the data root must contain `Train/` (organiser zips, extracted by hand into `raw/`), `Test/` and `Validation/`
(the zips and the two example submission files; scripts 08 / 21 and 24 extract these themselves).
Everything the code generates (tables, figures, submission files) is ignored by git.

## Full run order
Each stage reads what the earlier ones wrote, so a fresh data root needs this order once:
1. scripts 01-06 (sensor tables, photo catalog, image scores)
2. `scripts/image_pipeline.ipynb` (writes `processed/image_area_ratio_classical.csv`; trains the U-Net if script 07 was not run),
   then `scripts/sensor_pipeline.ipynb` (writes `processed/training_table_runs.parquet`)
3. scripts 08-09 (first EDA and models) and scripts 10-15 (earlier modelling track); both need the two tables of step 2
4. scripts 20-26 in order (current analysis); these need only scripts 01-03

## Run
```
python scripts/01_build_sensor_tables.py        # 1 Hz parquet per experiment + run_summary.csv
python scripts/02_build_photo_catalog.py        # photo_catalog.parquet
python scripts/03_eda_sensors.py                # CI screening + figures
python scripts/04_score_images.py               # image_damage.parquet (per image)
python scripts/05_damage_trajectories.py        # damage_per_tooth.csv, damage_trajectory.csv
python scripts/06_sensor_vs_image.py            # sensor_vs_image.csv, ci_vs_damage_corr.csv
python scripts/08_eda_train_test.py             # unpacks Test/ (Exp-D, E), EDA tables + figures
python scripts/09_baseline_models.py            # baselines, Ridge / monotone GBM / GPR, held-out-gear CV,
                                                #   importance, test predictions, reports/baseline/submission_DE.csv
```
**Current analysis, steps 1-3** (outputs in `reports/figures/analysis/`, figures 1-18; metric = MSE, the challenge metric;
label, predictions, MSE and submission files are the pit ratio on the 0-1 scale, `gearphm.labels.LABEL`):
```
python scripts/20_step1_damage_label.py   # pit ratio per photo (one face box per inspection), worst tooth, label + stage per run
python scripts/21_step2_features.py       # 216 engineered features, permutation tests + FDR, 8 selection methods compared in-fold
python scripts/22_step3_models.py         # Ridge / random forest / gradient boosting / Gaussian process, test gears D and E, submission
python scripts/23_step3_spall_fix.py     # model update: spall detector + spall level (used), weighting, blending compared; figures 15-18;
                                          #   second submission in reports/analysis/v2_spall_stage/submission.csv
python scripts/24_validation_exp_g.py    # validation gear Exp-G (sensor data only): features, comparison with the other gears,
                                         # current model for D, E, G; bounds on the organisers' values from the two leaderboard scores; figure 19
python scripts/25_feature_sets.py        # all 216 features against selected sets (and label as it is against increase since run 1) on held-out gears; figure 20
python scripts/26_calibrated_submissions.py   # both label versions scaled to the organisers' units; writes submission.csv (D, E) and
                                         # validation_submission.csv (G) to reports/analysis/v5_*/; figure 21
```
Library: `gearphm/engineering.py` (run statistics as log-ratios to run 1), `gearphm/selection.py` (`relevance_test`, `METHODS`),
`gearphm/labels.py` (`session_boxes`, `run_labels`), `gearphm/models.py` (`cv_predict`, `challenge_metrics`),
`gearphm/spall.py` (`SpallDetector`, `fit_predict`, `VARIANTS`; plugs into `cv_predict(fit_predict=...)`).
Submissions: `reports/analysis/submission.csv` is the step-3 model (script 22); the updated model is in `reports/analysis/v2_spall_stage/`.
Scripts 10-15 below are the earlier version (run medians, MAE, face box per photo, label in percent via `models.LABEL`) and are kept for reference; step 1 above
rewrites `processed/pit_ratio_per_image.csv`, so their numbers change if they are rerun.

Earlier modelling track (outputs in `reports/figures/modeling/`, figures 1-16, tables t01-t14):
```
python scripts/10_pit_ratio_images.py   # step 1: pit-area ratio of every photo (2,084 images) -> per tooth
python scripts/11_label_runs.py         # step 2: worst-tooth label per run (running max), labelled runs + minutes
python scripts/12_feature_selection.py  # step 3: CI relevance, redundancy, filter / forward selection per fold
python scripts/13_model_comparison.py   # steps 4+6: 2 baselines + 8 regressors x 3 CV designs
python scripts/14_hypothesis_tests.py   # step 5: 12 hypotheses + 2 validation checks, paired bootstrap / Wilcoxon
python scripts/15_test_predictions.py   # step 7: refit on A,B,C,F, predict test D,E, range check, submission
```
Library: `gearphm/labels.py` (image -> tooth -> run label, camera-view rule), `gearphm/selection.py`
(candidate CIs and selectors usable inside CV folds), `gearphm/models.py` (`cv_predict`, `paired_comparison`).

Run-level sensor -> damage models live in `gearphm/models.py` (features, folds, models, running-max
post-processing, metrics); outputs go to `reports/figures/baseline/`.
Known data issues are listed in `gearphm/config.py::KNOWN_ISSUES` and propagated as
`quality_flag` columns.
