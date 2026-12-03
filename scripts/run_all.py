"""Run the whole analysis in order, from the raw data to the prediction files.

    python scripts/run_all.py              every step
    python scripts/run_all.py --from 21    start at script 21 (earlier steps already done)
    python scripts/run_all.py --list       show the steps and stop

Each step is one script in this folder; a step that fails stops the run.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

STEPS = [
    ("01_build_sensor_tables.py",   "sensor files of the training gears -> one table per experiment"),
    ("02_build_photo_catalog.py",   "list of all tooth photographs"),
    ("03_eda_sensors.py",           "one row per minute of sensor data"),
    ("20_step1_damage_label.py",    "pit ratio of every photograph -> damage label of every run"),
    ("21_step2_features.py",        "216 run features, relevance tests, feature selection (unpacks the test gears)"),
    ("22_step3_models.py",          "four models on held-out gears, first prediction file"),
    ("23_step3_spall_fix.py",       "spall stage"),
    ("24_validation_exp_g.py",      "validation gear (unpacks it), comparison with the other gears"),
    ("25_feature_sets.py",          "all features against selected feature sets"),
    ("26_calibrated_submissions.py", "Methods 1 and 2 on the organisers' scale"),
    ("27_method3_jump_size.py",     "Method 3: spall level grows with the size of the sensor jump"),
    ("28_method4_second_spall_rule.py", "Method 4: a second rule for a failure run that the detector misses"),
    ("32_method5_last_run_rule.py", "Method 5: the last run of a gear gets at least a failure level"),
]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--from", dest="start", type=int, default=1, help="number of the first script to run")
ap.add_argument("--list", action="store_true", help="show the steps and stop")
args = ap.parse_args()

here = Path(__file__).resolve().parent
todo = [(s, what) for s, what in STEPS if int(s[:2]) >= args.start]
for s, what in todo:
    print(f"{s:34s} {what}")
if args.list:
    sys.exit(0)
for s, what in todo:
    print(f"\n=== {s}: {what}", flush=True)
    t0 = time.time()
    r = subprocess.run([sys.executable, str(here / s)], cwd=here.parent)
    if r.returncode:
        sys.exit(f"{s} failed (exit code {r.returncode}); fix it and continue with: python scripts/run_all.py --from {int(s[:2])}")
    print(f"=== {s} done in {time.time() - t0:.0f} s", flush=True)
print("\nall steps done; results are in reports/")
