# Gear tooth pitting: predicting surface damage from vibration data

Code for the PHM North America 2026 Data Challenge. A gear is run until a tooth fails; the task is to
predict how much of the tooth surface is damaged after every run, using only the sensor data.

The code does three things:

1. **Label**: measures the damaged area on every tooth photograph of the training gears and turns it into
   one damage value per run.
2. **Features**: summarises the vibration indicators of every run (216 features).
3. **Models**: predicts the damage value from the features, tests the models on gears they have not seen,
   and writes prediction files for the test and validation gears.

## What you need

- Python 3.10 or newer (Windows commands below; the code itself is not Windows-specific).
- The challenge data. It is **not** in this repository; download it from the challenge site.

Put the data in one folder (the "data root"):

```
<data root>/
  Train/         the organisers' zip files, as downloaded
  raw/           the training zips, extracted by hand:
    low-frequency (CIs + Oil + Environment)/Exp-A_HDF5_LF/Exp-A_HDF5_Run-1_LF/...
    photos/EXP-A/...
  Test/          low-frequency (CIs + Oil + Environment) (1).zip, example_submission.csv
  Validation/    Exp-G_HDF5_LF.zip, example_validation_submission.csv
```

The test and validation zips are unpacked by the scripts. Tables the code builds go to `<data root>/processed/`.

## Setup

```
python -m venv %USERPROFILE%\venvs\gear_phm
%USERPROFILE%\venvs\gear_phm\Scripts\activate
pip install -e .
set GEARPHM_DATA_ROOT=C:\path\to\data root
```

Without `GEARPHM_DATA_ROOT` the code looks in `%USERPROFILE%\Data\gear_tooth_PHMDataChallengeUS_2026`.

## Run

```
python scripts/run_all.py
```

This runs the steps below in order. `--list` shows them, `--from 21` continues from script 21.
Every script can also be run on its own.

| Script | What it does |
|---|---|
| `01_build_sensor_tables.py` | sensor files of the training gears, one table per experiment |
| `02_build_photo_catalog.py` | list of all tooth photographs |
| `03_eda_sensors.py` | one row per minute of sensor data |
| `20_step1_damage_label.py` | pit ratio of every photograph, damage label of every run |
| `21_step2_features.py` | 216 run features, relevance tests, feature selection |
| `22_step3_models.py` | Ridge, random forest, gradient boosting and Gaussian process on held-out gears |
| `23_step3_spall_fix.py` | spall stage: a detector for the final, heavy damage |
| `24_validation_exp_g.py` | validation gear compared with the other gears |
| `25_feature_sets.py` | all features against selected feature sets |
| `26_calibrated_submissions.py` | Methods 1 and 2 on the organisers' scale |
| `27_method3_jump_size.py` | Method 3: the spall level grows with the size of the sensor jump |

## Results

Everything is written to `reports/`, which git ignores:

- `reports/figures/analysis/`: figures and result tables (`s1_...` to `s7_...`, one prefix per step)
- `reports/analysis/`: prediction files, one folder per method (`submission.csv` for the test gears,
  `validation_submission.csv` for the validation gear)

Scripts 26 and 27 use leaderboard scores of earlier prediction files to set the scale of the predictions.
These scores are written in the scripts.

## Code layout

```
gearphm/             library
  config.py          paths, channel lists, known data issues
  io_hdf5.py         reads the sensor files
  features.py        minute table
  vision/            photograph -> tooth-face box -> pitting pixels
  labels.py          pit ratio per photograph, tooth and run
  engineering.py     run features
  selection.py       relevance tests and feature selection
  models.py          models, held-out designs, scores
  spall.py           spall detector and spall stage
  leaderboard.py     what the leaderboard scores say about the hidden values
scripts/             numbered steps and run_all.py
docs/pipeline.md     pipeline definition and decisions
```

## Other scripts

Scripts 04 to 15 and the three notebooks are earlier versions of the analysis, kept for reference; the steps
above do not need them. Notebooks are committed without outputs. To keep it that way after a clone:

```
git config filter.nbstrip.clean "python tools/nbstrip.py"
pip install -e .[notebooks]
```

Script 07 (a small U-Net for the photographs) needs `pip install -e .[unet]`.
