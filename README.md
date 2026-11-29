# Gear tooth pitting: predicting surface damage from vibration data

## The data

The data come from the PHM North America 2026 Data Challenge. They are not included in this repository.

- Seven gears were each run until a tooth failed. A test consists of runs of about six hours.
- **Sensor data** (all gears): vibration condition indicators, speed, torque, temperature and oil readings, one value per second.
- **Photographs** (training gears only): every one of the 28 teeth, taken after each run.
- **Training gears:** A, B, C, F. **Test gears:** D, E. **Validation gear:** G.

The task is to predict the damage on the tooth surface after every run from the sensor data alone.

## How to reproduce

**1. Get the data** from the challenge site and put it in one folder:

```
<data folder>/
  raw/
    low-frequency (CIs + Oil + Environment)/    training sensor zips, extracted
    photos/                                     training photo zips, extracted
  Test/          test zip and example_submission.csv, as downloaded
  Validation/    validation zip and example_validation_submission.csv, as downloaded
```

**2. Install** (Python 3.10 or newer):

```
pip install -e .
set GEARPHM_DATA_ROOT=<data folder>
```

**3. Run:**

```
python scripts/run_all.py
```

This runs every step in order: read the sensor data, measure the damage on the photographs, build the
features, train and test the models, and write the predictions. `python scripts/run_all.py --list` shows the steps.

## Output

- `reports/figures/analysis/`: figures and result tables
- `reports/analysis/`: prediction files for the test and validation gears

## Code

- `gearphm/`: the library (data loading, image processing, features, models)
- `scripts/`: the numbered steps that `run_all.py` runs; scripts 04 to 15 and the notebooks are earlier versions
