"""Sensor-side helpers for understanding the data and building the training table.

    describe_hdf5(path)                  table of every dataset in one minute-file with its key attributes
    channel_glossary()                   what each channel is (organiser attributes + standard definitions)
    experiment_offsets(minutes)          median level of key channels per experiment (gear-to-gear offsets)
    reference_normalise(runs, n_ref=1)   ratio of each run's CI to the gear's first n_ref steady runs
    stage_from_area(area, thresholds)    healthy / pit / spall from the max pit-area ratio
    build_training_table(runs, area_per_tooth, thresholds)   run features + label + stage
    healthy_distance(minutes, ref_runs)  Mahalanobis distance of steady minutes from the healthy reference
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import h5py

from .config import CI_CHANNELS, CONTEXT_CHANNELS, EXPERIMENTS, MISSING_RUN_HOURS

STAGE_THRESHOLDS = (0.17, 0.33)      # max area ratio: < t1 healthy, < t2 pit, else spall
STAGES = ["healthy", "pit", "spall"]


def file_inventory() -> pd.DataFrame:
    """Number of one-minute HDF5 files per experiment and run, straight from the raw folders,
    with the minutes a run of that length would produce (1 file = 1 minute)."""
    import re
    from .config import PATHS
    rows = []
    for d in sorted(PATHS["raw_lf"].glob("Exp-*_HDF5_LF/*_LF")):
        exp = re.search(r"Exp-(\w)_HDF5", d.name).group(1)
        run = int(re.search(r"Run-(\d+)", d.name).group(1))
        rows.append(dict(exp=exp, run=run, files=len(list(d.glob("*.hdf5")))))
    return pd.DataFrame(rows).sort_values(["exp", "run"]).reset_index(drop=True)


def merge_summary() -> pd.DataFrame:
    """How the minute-files of each experiment become one table: files found, dropped, merged,
    seconds before and after de-duplication, minutes, steady minutes, runs and training rows."""
    from .config import PATHS, KNOWN_ISSUES, EXCLUDE_RUNS
    from .io_hdf5 import load_sensor_table
    from .features import load_minute_table, run_table
    m = load_minute_table(); r = run_table(m)
    tp = PATHS["processed"] / "training_table_runs.parquet"
    tr = pd.read_parquet(tp) if tp.exists() else None
    rows = []
    for e in EXPERIMENTS:
        f = pd.read_parquet(PATHS["processed"] / "sensor_1hz" / f"Exp-{e}_files.parquet")
        excl = f.run.map(lambda r_: (e, r_) in EXCLUDE_RUNS)
        rows.append({"experiment": f"Exp-{e}", "run folders": f.run.nunique(), "files found": len(f),
                     "dropped: duplicate run": int(excl.sum()), "dropped: fragments < 30 s": int((~f.kept & ~excl).sum()),
                     "files merged": int(f.kept.sum()), "seconds read": int(f.loc[f.kept, "n_samples"].sum()),
                     "seconds after de-duplication": len(load_sensor_table(e)),
                     "minutes": int((m.exp == e).sum()), "steady minutes": int(((m.exp == e) & m.steady).sum()),
                     "runs": int((r.exp == e).sum()),
                     "training rows": int((tr.exp == e).sum()) if tr is not None else None})
    out = pd.DataFrame(rows).set_index("experiment")
    out.loc["Total"] = out.sum()
    return out


def _s(v):
    return v.decode() if isinstance(v, (bytes, np.bytes_)) else v


def hdf5_tree(path, n_values: int = 4, attrs_of=("CI/FM4", "Context/PAU Speed")) -> str:
    """Text tree of an HDF5 file: groups, datasets with dtype, shape and first values, group
    attributes, and the full attribute list of the example datasets named in `attrs_of`."""
    import os
    def fmt(v):
        if isinstance(v, np.ndarray):
            return str([_s(x) for x in v.ravel()][:3])
        return str(_s(v))
    lines = [f"{os.path.basename(str(path))}   ({os.path.getsize(path) / 1024:.0f} KB)"]
    with h5py.File(path, "r") as h:
        groups = list(h.keys())
        for gi, g in enumerate(groups):
            last_g = gi == len(groups) - 1
            lines.append(("└── " if last_g else "├── ") + g + f"/   ({len(h[g])} datasets)")
            pre = "    " if last_g else "│   "
            for a, v in h[g].attrs.items():
                lines.append(pre + "│   @" + a + " = " + fmt(v))
            keys = list(h[g].keys())
            for ki, k in enumerate(keys):
                d = h[g][k]; v = d[:]
                f_ = (lambda x: str(int(x))) if np.issubdtype(d.dtype, np.integer) else (lambda x: f"{x:.4g}")
                vals = ", ".join(f_(x) for x in v[:n_values]) + (", …" if len(v) > n_values else "")
                lines.append(pre + ("└── " if ki == len(keys) - 1 else "├── ")
                             + f"{k:<14} {str(d.dtype):<8} shape={str(d.shape):<6} [{vals}]")
            for ds in attrs_of:
                if ds.split("/")[0] == g and ds in h:
                    lines.append(pre + f"      attributes of {ds}:")
                    for a, v in h[ds].attrs.items():
                        lines.append(pre + f"        @{a} = {fmt(v)}")
    return "\n".join(lines)


def describe_hdf5(path) -> pd.DataFrame:
    rows = []
    with h5py.File(path, "r") as f:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                a = {k: _s(v) for k, v in obj.attrs.items()}
                rows.append(dict(dataset=name, shape=obj.shape, dtype=str(obj.dtype),
                                 unit=a.get("NI_UnitDescription", ""), sensor=a.get("acc_channel", ""),
                                 start_time=str(a.get("wf_start_time", ""))[:19],
                                 step_s=a.get("wf_increment", ""), tsa_cycles=a.get("num_cycles", ""),
                                 tsa_points=a.get("M", ""), mesh_order=str(a.get("f_mesh", "")),
                                 baseline=str(a.get("baseline", "")).split("/")[-1]))
        f.visititems(visit)
    return pd.DataFrame(rows)


def channel_glossary() -> pd.DataFrame:
    g = [
        ("Context", "PAU Speed", "RPM", "shaft speed held by the loading unit (constant 1400)"),
        ("Context", "PAU Torque", "ft-lbf", "load torque (100; Exp-A 120)"),
        ("Context", "Temperature", "degF", "oil/gearbox temperature; warms 70 -> 125 over the first hour"),
        ("Context", "Accel1 RMS", "g", "1-s RMS of the axial accelerometer"),
        ("Context", "Accel2 RMS", "g", "1-s RMS of the radial accelerometer"),
        ("Raw signal stats", "rms", "g", "root-mean-square of the 1-s radial signal (overall vibration level)"),
        ("Raw signal stats", "ptp", "g", "peak-to-peak of the 1-s signal"),
        ("Raw signal stats", "kurtosis", "-", "4th standardised moment of the raw signal; impulsiveness (3 = Gaussian)"),
        ("Raw signal stats", "v_peak_mmps", "mm/s", "peak vibration velocity 10 Hz-10 kHz (ISO severity style)"),
        ("TSA", "rms-TSA", "g", "RMS of the time-synchronous average (23 revolutions per second at 1400 rpm, 4096 points per revolution)"),
        ("TSA", "crest-TSA", "-", "peak / RMS of the TSA"),
        ("TSA", "kurtosis-TSA", "-", "kurtosis of the TSA"),
        ("TSA", "FM0", "-", "peak-to-peak of TSA / sum of mesh-harmonic amplitudes (Stewart); tooth breakage"),
        ("Residual / difference", "FM4", "-", "kurtosis of the difference signal (TSA minus mesh harmonics and 1st sidebands); local tooth damage"),
        ("Residual / difference", "M6A", "-", "6th moment of the difference signal (normalised)"),
        ("Residual / difference", "M8A", "-", "8th moment of the difference signal (normalised)"),
        ("Residual / difference", "NA4", "-", "4th moment of the residual signal normalised by its running variance; progressing damage"),
        ("Residual / difference", "e_ratio", "-", "energy ratio: RMS(difference) / RMS(regular mesh signal)"),
        ("Residual / difference", "ALR", "-", "sideband indicator around mesh harmonics (bandwidth 14 orders, up to harmonic 15; organiser's definition)"),
        ("Baseline-normalised", "FM4star, M6Astar, M8Astar, NA4star", "-", "same indicators divided by their value in a fixed baseline file of the same gear (named in the attributes)"),
        ("Envelope", "rms-e_op, ptp-e_op, crest-e_op, kurtosis-e_op, skew-e_op, 5-e_op, 6-e_op", "-", "statistics of an envelope / order-domain signal ('e_op' in the organiser's naming; exact definition not documented)"),
        ("Learned", "FLEET_WTMADE", "-", "organiser's anomaly score: a fully connected autoencoder ('FCAE') on the compact FFT of the TSA, trained on run 1 of three other experiments at >= 110 degF and >= 98 ft-lbf (from the attributes)"),
        ("Oil", "dm4500_bin0..7, icm2_bin0..7", "count", "in-line particle counters, one reading per minute; may be ignored"),
    ]
    return pd.DataFrame(g, columns=["group", "channel", "unit", "meaning"])


def experiment_offsets(minutes: pd.DataFrame, channels=("rms", "rms-TSA", "FM4", "NA4", "FLEET_WTMADE", "Accel1 RMS", "Accel2 RMS")) -> pd.DataFrame:
    m = minutes[minutes.steady]
    return m.groupby("exp")[list(channels)].median().round(4)


def reference_normalise(runs: pd.DataFrame, n_ref: int = 1, channels=None) -> pd.DataFrame:
    """Divide each run's steady-state CI median by the median over the gear's first n_ref runs."""
    channels = channels or [c for c in CI_CHANNELS if c in runs.columns]
    out = runs.copy()
    for e, g in runs.groupby("exp"):
        ref = g.sort_values("run").head(n_ref)[channels].median()
        out.loc[g.index, [c + "__ref" for c in channels]] = (g[channels] / ref).values
    return out


def stage_from_area(area: pd.Series, thresholds=STAGE_THRESHOLDS) -> pd.Series:
    t1, t2 = thresholds
    return pd.cut(area, [-np.inf, t1, t2, np.inf], labels=STAGES)


def build_training_table(runs: pd.DataFrame, area_per_tooth: pd.DataFrame, thresholds=STAGE_THRESHOLDS) -> pd.DataFrame:
    """One row per sensor run with the image label measured after that run.

    area_per_tooth: columns exp, order, tooth, area_ratio (classical or learned). The label is the
    max over teeth, made non-decreasing within each gear (running maximum)."""
    lab = (area_per_tooth[area_per_tooth.order >= 1].groupby(["exp", "order"])["area_ratio"]
           .agg(area_max="max", area_mean="mean").reset_index().rename(columns={"order": "run"}))
    lab = lab.sort_values(["exp", "run"])
    lab["label_area_max"] = lab.groupby("exp")["area_max"].cummax()
    lab["stage"] = stage_from_area(lab["label_area_max"], thresholds)
    out = runs.merge(lab, on=["exp", "run"], how="inner")
    return out.sort_values(["exp", "run"]).reset_index(drop=True)


def healthy_distance(minutes: pd.DataFrame, ref_runs: int = 1, channels=None) -> pd.DataFrame:
    """Unsupervised health index: per gear, fit mean and covariance of the normalised steady-state
    minute vectors over the first ref_runs runs, then Mahalanobis distance of every steady minute.
    Returns the minute table with a 'healthy_distance' column (log scale)."""
    channels = channels or ["rms", "rms-TSA", "crest-TSA", "kurtosis-TSA", "FM4", "M6A", "NA4", "e_ratio",
                            "ALR", "FM4star", "M6Astar", "NA4star", "FLEET_WTMADE"]
    channels = [c for c in channels if c in minutes.columns]
    m = minutes[minutes.steady].copy()
    out = []
    for e, g in m.groupby("exp"):
        X = g[channels].values.astype(float)
        ok = np.isfinite(X).all(axis=1)
        is_ref = (g.run <= g.run.min() + ref_runs - 1).values & ok
        ref = X[is_ref]
        mu, sd = ref.mean(0), ref.std(0) + 1e-9
        Z = (X - mu) / sd                                   # per-channel scale from the healthy reference
        cov = np.cov(Z[is_ref].T) + 1e-3 * np.eye(len(channels))
        inv = np.linalg.pinv(cov)
        d = np.full(len(X), np.nan)
        d[ok] = np.sqrt(np.einsum("ij,jk,ik->i", Z[ok], inv, Z[ok]))
        gg = g.copy(); gg["healthy_distance"] = np.log1p(d); out.append(gg)
    return pd.concat(out)
