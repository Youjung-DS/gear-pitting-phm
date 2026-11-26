"""Aggregation of the 1 Hz sensor tables into minute- and run-level feature tables.

Why minutes: one HDF5 file = one minute, the CIs are computed per second, and a
1-minute median is a robust, deployable summary (an edge device can emit one
feature vector per minute with negligible compute).
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .config import CI_CHANNELS, CONTEXT_CHANNELS, PATHS, EXPERIMENTS
from .io_hdf5 import load_sensor_table

FEATURE_CHANNELS = CONTEXT_CHANNELS + CI_CHANNELS
WARMUP_HOURS = 1.0      # first hour of each run is treated as thermal transient


def minute_table(data: pd.DataFrame) -> pd.DataFrame:
    """One row per minute-file: median of every channel plus timing columns."""
    keys = ["exp", "run", "stem", "file_idx"]
    chans = [c for c in FEATURE_CHANNELS if c in data.columns]
    oil = [c for c in data.columns if c.startswith(("dm4500_", "icm2_"))]
    g = data.groupby(keys, sort=False)
    out = g[chans].median()
    out[oil] = g[oil].first()
    out["n_sec"] = g.size()
    out["t"] = g["t"].min()
    out["op_hours"] = g["op_hours"].min()
    out["op_hours_nominal"] = g["op_hours_nominal"].min()
    out = out.reset_index().sort_values("t").reset_index(drop=True)
    out["run_hours"] = out.groupby(["exp", "run"])["op_hours"].transform(lambda s: s - s.min())
    out["steady"] = out["run_hours"] >= WARMUP_HOURS
    return out


def load_minute_table(rebuild: bool = False) -> pd.DataFrame:
    out = PATHS["processed"] / "minute_features.parquet"
    if out.exists() and not rebuild:
        return pd.read_parquet(out)
    parts = [minute_table(load_sensor_table(e)) for e in EXPERIMENTS]
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(out, index=False)
    return df


def run_table(minutes: pd.DataFrame, steady_only: bool = True) -> pd.DataFrame:
    """One row per run: median (and IQR) of every channel over the steady-state minutes."""
    m = minutes[minutes["steady"]] if steady_only else minutes
    chans = [c for c in FEATURE_CHANNELS if c in m.columns]
    g = m.groupby(["exp", "run"])
    med = g[chans].median()
    iqr = g[chans].quantile(0.75) - g[chans].quantile(0.25)
    iqr.columns = [f"{c}__iqr" for c in iqr.columns]
    out = pd.concat([med, iqr], axis=1)
    out["op_hours_end"] = g["op_hours"].max()
    out["op_hours_nominal_end"] = g["op_hours_nominal"].max()
    out["t_end"] = g["t"].max()
    out["n_min"] = g.size()
    return out.reset_index()
