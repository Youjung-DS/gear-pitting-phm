"""Readers for the organiser's low-frequency HDF5 files (one file = one minute).

Each file may hold
  * ``Context/<ch>``                1 Hz context channels (speed, torque, temperature, accel RMS)
  * ``CI/<name>``                   1 Hz condition indicators computed on the radial accelerometer
  * ``DM4500 Data``, ``ICM2 Data``  one oil-particle count vector per file

Any of the three groups can be missing in individual files, so every reader is
defensive and records what it found.

Public API
----------
read_lf_file(path)            -> (DataFrame of 1 Hz rows, dict of file-level meta)
build_experiment_table(exp)   -> (DataFrame 1 Hz, DataFrame per-file meta)
run_summary(data, files)      -> per-run timing / operating-condition table
load_sensor_table(exp)        -> cached parquet
extract_test_archive()        -> unpack the nested test zip (Exp-D, Exp-E) once
extract_validation_archive()  -> unpack the validation zip (Exp-G) once
"""
from __future__ import annotations
import re
from pathlib import Path
import numpy as np
import pandas as pd
import h5py

from .config import (PATHS, CI_CHANNELS, CONTEXT_CHANNELS, OIL_GROUPS, KNOWN_ISSUES,
                     MIN_FILE_SAMPLES, EXCLUDE_RUNS, MISSING_RUN_HOURS)

_RUN_RE = re.compile(r"Run-(\d+)")
# File names: "LF_Dyno Gear303Run2_00045.hdf5", and for long recordings the logger splits one file
# into one-minute chunks: "LF_Dyno Gear303Run1_00148_chunk_00053.hdf5". file_idx must be unique per
# minute-file, so it combines both numbers: file_idx = index * 1000 + chunk.
_STEM_RE = re.compile(r"(Gear\d+Run\d+)_(\d{5})(?:_chunk_(\d{5}))?")


def _s(v):
    """Decode HDF5 attribute values that may be bytes."""
    return v.decode() if isinstance(v, (bytes, np.bytes_)) else str(v)


def _start_time(dset):
    t = dset.attrs.get("wf_start_time")
    if t is None:
        return None
    return pd.Timestamp(_s(t).rstrip("Z"))      # a few files store naive strings; all are UTC


def read_lf_file(path):
    """Read one minute-file into a 1 Hz DataFrame plus file-level metadata."""
    path = Path(path)
    m = _STEM_RE.search(path.name)
    meta = {"file": path.name, "stem": m.group(1) if m else path.stem,
            "file_idx": int(m.group(2)) * 1000 + int(m.group(3) or 0) if m else -1,
            "has_context": False, "has_ci": False, "has_oil": False,
            "n_samples": 0, "t_file": None}
    cols = {}
    with h5py.File(path, "r") as f:
        if "Context" in f:
            meta["has_context"] = True
            for ch in CONTEXT_CHANNELS:
                if ch in f["Context"]:
                    cols[ch] = f["Context"][ch][:].astype("float32")
                    if meta["t_file"] is None:
                        meta["t_file"] = _start_time(f["Context"][ch])
        if "CI" in f:
            meta["has_ci"] = True
            for ch in CI_CHANNELS:
                if ch in f["CI"]:
                    cols[ch] = f["CI"][ch][:].astype("float32")
                    if meta["t_file"] is None:
                        t0 = _start_time(f["CI"][ch])
                        off = float(f["CI"][ch].attrs.get("wf_start_offset", 0.0))
                        # CI timestamps lead the context timestamps by ~0.5 s; align to context convention
                        meta["t_file"] = None if t0 is None else t0 + pd.Timedelta(seconds=off - 0.5)
        oil = {}
        for g, prefix in OIL_GROUPS.items():
            if g in f:
                meta["has_oil"] = True
                for k in f[g]:
                    v = f[g][k][:]
                    oil[f"{prefix}_bin{k.split()[-1]}"] = float(v[0]) if v.size else np.nan
    n = max((len(v) for v in cols.values()), default=0)
    meta["n_samples"] = n
    if n == 0:
        return pd.DataFrame(), meta
    df = pd.DataFrame({k: np.pad(v, (0, n - len(v)), constant_values=np.nan) for k, v in cols.items()})
    df.insert(0, "sec", np.arange(n, dtype="int32"))
    for k, v in oil.items():
        df[k] = np.float32(v)
    return df, meta


def extract_test_archive(force=False):
    """Unpack the organiser's nested test zip (zip -> Exp-X zip -> Run-N zip -> minute-files) into
    PATHS['raw_lf_test']/Exp-X_HDF5_LF/Exp-X_HDF5_Run-N_LF/, the same layout as the training data."""
    import io, zipfile
    root = PATHS["raw_lf_test"]
    if root.exists() and any(root.glob("Exp-*_HDF5_LF/*_LF/*.hdf5")) and not force:
        return root
    with zipfile.ZipFile(PATHS["test_zip"]) as z:
        for name in z.namelist():
            if not name.endswith("_HDF5_LF.zip"):
                continue
            exp_dir = root / Path(name).stem
            with zipfile.ZipFile(io.BytesIO(z.read(name))) as ze:
                for run_zip in ze.namelist():
                    run_dir = exp_dir / Path(run_zip).stem
                    run_dir.mkdir(parents=True, exist_ok=True)
                    with zipfile.ZipFile(io.BytesIO(ze.read(run_zip))) as zr:
                        for f in zr.namelist():
                            if f.endswith(".hdf5"):
                                (run_dir / Path(f).name).write_bytes(zr.read(f))
    return root


def extract_validation_archive(force=False):
    """Unpack the validation zip (Exp-G zip -> Run-N zip -> minute-files) into
    PATHS['raw_lf_val']/Exp-G_HDF5_LF/Exp-G_HDF5_Run-N_LF/, the same layout as the training data."""
    import io, zipfile
    src = PATHS["val_zip"]
    exp_dir = PATHS["raw_lf_val"] / src.stem
    if any(exp_dir.glob("*_LF/*.hdf5")) and not force:
        return exp_dir
    with zipfile.ZipFile(src) as ze:
        for run_zip in ze.namelist():
            if not run_zip.endswith(".zip"):
                continue
            run_dir = exp_dir / Path(run_zip).stem
            run_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(io.BytesIO(ze.read(run_zip))) as zr:
                for f in zr.namelist():
                    if f.endswith(".hdf5"):
                        (run_dir / Path(f).name).write_bytes(zr.read(f))
    return exp_dir


def _run_dirs(exp):
    root = PATHS["raw_lf"] / f"Exp-{exp}_HDF5_LF"
    for other in ("raw_lf_test", "raw_lf_val"):             # test and validation experiments live in their own folders
        if not root.exists():
            root = PATHS[other] / f"Exp-{exp}_HDF5_LF"
    out = []
    for d in root.glob("*_LF"):
        mm = _RUN_RE.search(d.name)
        if mm:
            out.append((int(mm.group(1)), d))
    return sorted(out)


def build_experiment_table(exp, min_samples=MIN_FILE_SAMPLES, verbose=True):
    """Concatenate every minute-file of an experiment into one tidy 1 Hz table.

    Returns
    -------
    data  : one row per recorded second; columns exp, run, stem, file_idx, t, sec, channels..., op_hours
    files : one row per file with timing and content flags (fragments included, flagged by ``kept``)
    """
    data_parts, file_rows = [], []
    for run, d in _run_dirs(exp):
        files = sorted(d.glob("*.hdf5"))
        if verbose:
            print(f"Exp-{exp} Run-{run}: {len(files)} files", flush=True)
        for fp in files:
            df, meta = read_lf_file(fp)
            meta.update(exp=exp, run=run)
            meta["kept"] = (meta["n_samples"] >= min_samples and meta["t_file"] is not None
                            and (exp, run) not in EXCLUDE_RUNS)
            file_rows.append(meta)
            if not meta["kept"]:
                continue
            df.insert(0, "file_idx", meta["file_idx"])
            df.insert(0, "stem", meta["stem"])
            df.insert(0, "run", run)
            df.insert(0, "exp", exp)
            df["t"] = meta["t_file"].floor("s") + pd.to_timedelta(df["sec"], unit="s")
            data_parts.append(df)
    files = pd.DataFrame(file_rows)
    files["quality_flag"] = [KNOWN_ISSUES.get((exp, r), "") for r in files["run"]]
    data = pd.concat(data_parts, ignore_index=True)
    # Overlapping files (start-up files longer than 60 s, file-series restarts) record some seconds
    # twice. Keep one row per timestamp: the copy with the most non-missing channels.
    chans = [c for c in CI_CHANNELS + CONTEXT_CHANNELS if c in data.columns]
    data["_n_valid"] = data[chans].notna().sum(axis=1)
    n_before = len(data)
    data = (data.sort_values(["t", "_n_valid"], ascending=[True, False])
                .drop_duplicates("t", keep="first").drop(columns="_n_valid"))
    data.attrs["duplicate_seconds_removed"] = n_before - len(data)
    if verbose:
        print(f"Exp-{exp}: removed {n_before - len(data)} duplicated seconds", flush=True)
    data = data.sort_values(["t", "stem", "sec"]).reset_index(drop=True)
    # Elapsed *recorded* operating time in hours; pauses between files are not counted.
    data["op_hours"] = np.arange(len(data), dtype="float64") / 3600.0
    # Nominal operating hours also count runs that happened but have no usable sensor data.
    data["op_hours_nominal"] = data["op_hours"]
    for (e, r), h in MISSING_RUN_HOURS.items():
        if e == exp:
            data.loc[data["run"] > r, "op_hours_nominal"] += h
    data["quality_flag"] = data["run"].map(lambda r: KNOWN_ISSUES.get((exp, r), ""))
    return data, files


def run_summary(data, files):
    """Per-run timing table (start, end, recorded hours, cumulative hours, median operating point)."""
    g = data.groupby(["exp", "run"])
    s = g.agg(t_start=("t", "min"), t_end=("t", "max"), n_sec=("t", "size"),
              op_hours_end=("op_hours", "max"), op_hours_nominal_end=("op_hours_nominal", "max"),
              speed_rpm=("PAU Speed", "median"),
              torque_ftlbf=("PAU Torque", "median"), temp_degF=("Temperature", "median")).reset_index()
    s["recorded_hours"] = s["n_sec"] / 3600.0
    s["wall_hours"] = (s["t_end"] - s["t_start"]).dt.total_seconds() / 3600.0
    nf = files.groupby(["exp", "run"]).agg(
        n_files=("file", "size"), n_kept=("kept", "sum"),
        n_no_ci=("has_ci", lambda x: int((~x).sum())),
        n_no_context=("has_context", lambda x: int((~x).sum()))).reset_index()
    s = s.merge(nf, on=["exp", "run"])
    s["quality_flag"] = [KNOWN_ISSUES.get((e, r), "") for e, r in zip(s["exp"], s["run"])]
    return s


def load_sensor_table(exp, rebuild=False):
    """Load (or build and cache) the 1 Hz sensor table of one experiment."""
    out = PATHS["processed"] / "sensor_1hz" / f"Exp-{exp}.parquet"
    if out.exists() and not rebuild:
        return pd.read_parquet(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data, files = build_experiment_table(exp)
    data.to_parquet(out, index=False)
    files.to_parquet(out.with_name(f"Exp-{exp}_files.parquet"), index=False)
    return data
