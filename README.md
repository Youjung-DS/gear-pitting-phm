# Gear tooth pitting: predicting surface damage from vibration data

## About this project

Gear teeth wear out by pitting: small pits form on the tooth surface, grow, and in the end a piece of
the surface breaks away (a spall). Inspecting the teeth means stopping the machine. This project tests
whether the damage can be estimated from sensor data alone, while the gear is running.

The work has four steps:

1. **Measure the damage.** Image processing finds the pitted area on every tooth photograph. The damage
   of a run is the pitted share of the worst tooth, from 0 to 1.
2. **Describe each run.** 216 features summarise the sensor signals of a run, each relative to the
   gear's first run.
3. **Predict the damage.** Four models (ridge regression, random forest, gradient boosting, Gaussian
   process) are compared on gears they were not trained on. A spall detector handles the sudden jump at
   the end of a gear's life.
4. **Run it on live data.** A small app applies the model to streaming sensor data, for use on an edge
   device.

**Results so far.** On training gears held out from the model, the mean squared error is 0.00125;
predicting the average damage for every run gives 0.00426. On the challenge leaderboard (mean squared
error on the organisers' own damage scale, lower is better) the test score went from 7.54 to 1.50 and
the validation score is 0.27. The later versions (Methods 3 to 5) are tuned with the leaderboard scores.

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
- `deployment/app/`: the app for streaming sensor data; scripts 29 to 31 export the model it uses
