"""Step 1: consolidate the minute-level HDF5 files into one 1 Hz parquet per experiment,
plus per-file and per-run summary tables.  Re-run with --rebuild after loader changes.

Usage:  python scripts/01_build_sensor_tables.py [--exp A B] [--rebuild]
"""
import argparse
import pandas as pd
from gearphm.config import PATHS, EXPERIMENTS
from gearphm.io_hdf5 import build_experiment_table, run_summary

ap = argparse.ArgumentParser()
ap.add_argument("--exp", nargs="*", default=EXPERIMENTS)
ap.add_argument("--rebuild", action="store_true")
args = ap.parse_args()

out_dir = PATHS["processed"] / "sensor_1hz"
out_dir.mkdir(parents=True, exist_ok=True)
runs = []
for exp in args.exp:
    out = out_dir / f"Exp-{exp}.parquet"
    files_out = out.with_name(f"Exp-{exp}_files.parquet")
    if out.exists() and not args.rebuild:
        print("exists, skip:", out)
        data, files = pd.read_parquet(out), pd.read_parquet(files_out)
    else:
        data, files = build_experiment_table(exp)
        data.to_parquet(out, index=False)
        files.to_parquet(files_out, index=False)
        print(f"wrote {out}  rows={len(data):,}  cols={data.shape[1]}")
    runs.append(run_summary(data, files))
runs = pd.concat(runs, ignore_index=True)
runs.to_csv(PATHS["processed"] / "run_summary.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(runs.drop(columns=["quality_flag"]).to_string())
