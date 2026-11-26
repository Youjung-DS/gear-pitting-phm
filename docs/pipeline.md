# Data processing pipeline — gear tooth surface-damage PHM

Status: v0.1, defined 2026-10-06 (week 1). Every stage is a script in `scripts/` built on the
`gearphm` package, so it can be re-run end to end on another machine by setting
`GEARPHM_DATA_ROOT`.

```
raw zips ──► 00 extract ──► raw/ (HDF5 minute-files, photos)
                              │
          ┌───────────────────┴──────────────────────┐
          ▼                                          ▼
 01 sensor tables                            02 photo catalog
 1 Hz parquet per experiment                 one row per image
 (context + 26 CIs + oil, flags)             (exp, checkpoint, tooth, shot, variant)
          │                                          │
          ▼                                          ▼
 03 minute / run features                    04 image damage metric (per image)
 1-min medians, steady-state run medians     05 damage trajectories (per tooth → per checkpoint)
          │                                          │
          └──────────────► 06 alignment ◄────────────┘
                     run N (sensor)  ↔  photos "Run N"
                                 │
                                 ▼
                    training table  X = run/minute features,  y = damage target
                                 │
                                 ▼
                    07 model research (week 2)  →  08 edge evaluation (week 3)
```

## Stage 0 — Extraction (`scripts/extract` via `raw/`)
Nested zips are unpacked once into `raw/`. The "low-frequency (CIs).zip" archive is
byte-identical to the `CI` group inside "CIs + Oil + Environment" and is not used.

## Stage 1 — Sensor tables (`01_build_sensor_tables.py`, `gearphm.io_hdf5`)
* Input: one HDF5 file per minute. Groups: `Context` (5 channels, 1 Hz), `CI` (26 condition
  indicators, 1 Hz, computed on the radial accelerometer with 3-cycle TSA), `DM4500`/`ICM2`
  oil particle counters (1 value per file). Any group may be missing.
* Rules: timestamps parsed as UTC (`Z` suffix optional); files sorted by timestamp, not
  filename (several folders contain multiple acquisition sessions); files with fewer than
  30 samples dropped (acquisition-restart fragments); runs listed in `EXCLUDE_RUNS` dropped
  (Exp-A Run-2 is a copy of Run-1).
* Output: `processed/sensor_1hz/Exp-X.parquet` (one row per recorded second), a per-file
  census with `kept`/`has_ci`/`has_context` flags, and `run_summary.csv` with start/end,
  recorded hours, cumulative `op_hours` (recorded) and `op_hours_nominal` (adds the 6 h of
  the missing Exp-A Run-2 so photo checkpoints line up).

## Stage 2 — Photo catalog (`02_build_photo_catalog.py`, `gearphm.photos`)
Normalises four folder conventions into one table. Checkpoint order: new gear (-2),
break-in (-1), after run N (N). Variants: `all_teeth` (one shot per tooth), `all_teeth_2`
(second pass, Exp-C runs 5–12), `burst` (10 webcam shots, teeth 1–4 in early checkpoints),
`loose` (unlabelled). `tooth_valid` flags ids outside 1–28.

## Stage 3 — Sensor features (`03_eda_sensors.py`, `gearphm.features`)
* Minute level: median of every channel per minute-file (robust, cheap on an edge device).
* Steady state: minutes with `run_hours >= 1` (every run shows a 30–60 min thermal transient
  in temperature, rms, rms-TSA, FLEET_WTMADE).
* Run level: median and IQR over steady-state minutes.
* Normalisation for modelling: divide by (or subtract) the run-1 value of the same experiment.
  Absolute levels differ strongly between gear assemblies (Exp-F rms ≈ 1.8 g vs ≈ 3.5 g in A–C)
  and Exp-A ran at 120 ft-lbf instead of 100.

## Stage 4 — Image damage metric (`04_score_images.py`, `gearphm.damage_image`)
Deterministic, no training. Grey → 640 px wide → band-pass (DoG σ 1.5/4 px, pit scale) →
roughness = smoothed |band-pass| / sqrt(local brightness) (shot-noise scaling) →
tooth-face ROI from bright-column run → row-wise roughness profile → the pitch-line band is
the dominant localised peak. Metrics per image:

| metric | meaning | behaviour |
|---|---|---|
| `peak_ratio` | band roughness / sound-surface roughness | gradual, monotonic (micro-pitting) |
| `band_excess` | integrated excess roughness over the band | gradual + jumps on spalls |
| `band_height_frac`, `band_width_frac` | band extent | geometry |
| `spall_area_frac` | largest connected rough blob | large when a crater exists |

Validation on reference teeth: new ≈ 0.02–0.07, break-in 0.08–0.25, running 0.35–0.8,
known spalls 0.7–2.4 (band_excess). Burst repeatability: within-burst std 0.063 vs median
change between checkpoints 0.136 per tooth, so per-tooth values are noisy and aggregation
over 28 teeth is required.

## Stage 5 — Damage trajectories (`05_damage_trajectories.py`)
Per tooth: median over shots/passes. Per checkpoint: mean, median, max and top-3 mean over
teeth, with `hours` = nominal operating hours at that checkpoint. Candidate targets:
* `peak_ratio_mean` — distributed micro-pitting; monotonic in all four experiments
  (Spearman with checkpoint order 0.83–0.95).
* `band_excess_top3` / `band_excess_max` — worst-tooth severity; flat then sharp rise when
  macro-spalls appear (A run 5, B run 7, C run 12, F runs 6–8).

## Stage 6 — Alignment and training table (`06_sensor_vs_image.py`)
Photos "Run N" are paired with sensor run N (steady-state medians). Sensor indicators
correlate with the worst-tooth target but not with the mean target:

| target | best CIs (within-experiment Spearman, mean / min over experiments) |
|---|---|
| `band_excess_top3` | FLEET_WTMADE 0.77/0.60, M8Astar 0.72/0.48, M6Astar 0.72/0.48, FM4star 0.71/0.48, crest-TSA 0.70/0.45, ALR 0.63/0.40 |
| `peak_ratio_mean` | all ≤ 0.37 mean, negative minimum |

Implication: the organiser's ground truth ("spall size, aggregated e.g. by max") is the
sensor-observable quantity; the training target should be a worst-tooth statistic, with the
mean micro-pitting metric kept as an auxiliary/ordering constraint.

## Data splitting
* Primary: leave-one-experiment-out (4 folds). Test/validation experiments are unseen gears,
  so random splits over runs would leak gear-specific offsets.
* Within a fold, samples are run-level (31 rows) or minute-level (~10 000 rows with the
  run-level label broadcast, group-aware CV by run).
* Hold-out protocol mirrors the challenge: one prediction per run, monotone rescaling allowed.

## Open points
1. Target definition: worst-tooth (`top3`/`max`) vs mean, and whether to enforce monotonicity
   (cumulative max) in the label.
2. Whether to request the raw 102.4 kHz vibration from the organiser (only CIs provided so far)
   for custom features (TSA residual spectra, envelope at tooth-mesh sidebands).
3. Camera-setup change in Exp-C (run 5) and Exp-B (run 4): accept the metric as is, or
   normalise per camera session.
4. Exp-A: keep as training gear despite the 120 ft-lbf load and lost Run-2, or use only as a
   stress test.
