"""Replay the original low-frequency HDF5 files in recorded order.

Run from the project root: python deployment/app/replay.py --exp D --max-files 12
No model inference, file copying, or changes to the research code.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Iterator

import pandas as pd

# Support launching the script directly from deployment/app/.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gearphm.config import EXCLUDE_RUNS, FILE_SECONDS, MIN_FILE_SAMPLES
from gearphm.io_hdf5 import _run_dirs, read_lf_file


@dataclass(frozen=True)
class ReplayEvent:
    exp: str
    run: int
    path: Path
    timestamp: pd.Timestamp
    file_number: int  # eligible files received within this run
    total_files: int  # eligible files received across this experiment
    trigger: bool    # regular prediction interval reached
    run_end: bool    # final eligible file in this historical run
    data: pd.DataFrame  # original 1 Hz data from read_lf_file
    meta: dict


def replay_files(exp: str, *, every: int = 3, speed: float = 0,
                 max_files: int | None = None, verbose: bool = False
                 ) -> Iterator[ReplayEvent]:
    """Yield eligible files; speed=0 disables pacing, speed=1 is nominal real time.

    For historical replay, each run is indexed by its embedded timestamps first.
    Only the current file's sensor values are delivered to the consumer. No
    feature calculation is performed during indexing. Pauses between runs are
    omitted. Overlapping timestamps and missing channels are not repaired here.
    """
    if every < 1 or speed < 0 or (max_files is not None and max_files < 1):
        raise ValueError("every and max_files must be positive; speed must be nonnegative")
    exp = exp.upper()
    dirs = _run_dirs(exp)
    if not dirs:
        raise FileNotFoundError(f"No extracted run folders found for Exp-{exp}; check GEARPHM_DATA_ROOT")

    total = 0
    previous_timestamp = None
    for run, directory in dirs:
        if (exp, run) in EXCLUDE_RUNS:
            if verbose:
                print(f"Exp-{exp} Run-{run}: excluded by config", flush=True)
            continue

        # Use the same reader/eligibility rules as build_experiment_table.
        # The pre-scan stores timestamps and paths, not the sensor arrays.
        manifest = []
        paths = sorted(directory.glob("*.hdf5"))
        for path in paths:
            data, meta = read_lf_file(path)
            if meta["n_samples"] >= MIN_FILE_SAMPLES and not pd.isna(meta["t_file"]):
                manifest.append((pd.Timestamp(meta["t_file"]), path))
            del data
        manifest.sort(key=lambda item: (item[0], item[1].name))
        if verbose:
            print(f"Exp-{exp} Run-{run}: {len(manifest)} eligible / {len(paths)} files", flush=True)

        for number, (timestamp, path) in enumerate(manifest, 1):
            if previous_timestamp is not None and timestamp < previous_timestamp:
                raise ValueError("Run folders are not in chronological order; inspect their timestamps")
            if total and speed > 0:
                time.sleep(FILE_SECONDS / speed)
            data, meta = read_lf_file(path)
            total += 1
            previous_timestamp = timestamp
            yield ReplayEvent(
                exp=exp, run=run, path=path, timestamp=timestamp,
                file_number=number, total_files=total,
                trigger=(number % every == 0), run_end=(number == len(manifest)),
                data=data, meta={**meta, "exp": exp, "run": run},
            )
            if max_files is not None and total >= max_files:
                return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", default="D", help="Experiment letter (default: D)")
    parser.add_argument("--every", type=int, default=3, help="Trigger interval in eligible files")
    parser.add_argument("--speed", type=float, default=0, help="Nominal replay speed multiplier; 0 = no delay")
    parser.add_argument("--max-files", type=int, default=None, help="Stop after this many eligible files")
    args = parser.parse_args()
    count = triggers = 0
    for event in replay_files(args.exp, every=args.every, speed=args.speed,
                              max_files=args.max_files, verbose=True):
        count += 1
        triggers += int(event.trigger)
        marks = []
        if event.trigger:
            marks.append("PREDICTION TRIGGER")
        if event.run_end:
            marks.append("RUN END")
        print(f"{event.total_files:04d} | {event.exp} Run-{event.run} | "
              f"file {event.file_number:03d} | {event.timestamp} | "
              f"{event.meta['n_samples']} samples | CI={event.meta['has_ci']} | "
              f"{event.path.name}" + (" | " + ", ".join(marks) if marks else ""), flush=True)
    if not count:
        raise RuntimeError("No eligible HDF5 files found")
    print(f"Replay complete: {count} files, {triggers} prediction triggers (no inference performed).")


if __name__ == "__main__":
    main()
