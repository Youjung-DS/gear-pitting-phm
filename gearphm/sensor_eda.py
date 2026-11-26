"""Exploratory analysis of the sensor data: what each channel means, missing values,
repeated / redundant data, archive comparison, and the relation of every channel to the
health indicator.

    CHANNEL_NOTES                        one or two sentences per channel: meaning and modelling relevance
    channel_table(relevance=None)        CHANNEL_NOTES as a DataFrame, optionally joined with relevance numbers
    missing_summary()                    % missing per channel and experiment at 1 Hz, and where it occurs
    duplicate_content()                  files whose CI arrays are identical to another file (content hash)
    archive_comparison()                 CI-only archive vs CI group of the full archive, file by file
    run_folder_series()                  logger file series (name stems) inside each run folder, with continuity
    channel_relevance(training_table)    within-gear Spearman of every channel's run median (/ first run) with the label
"""
from __future__ import annotations
import hashlib
import re
import numpy as np
import pandas as pd
import h5py
from scipy.stats import spearmanr

from .config import PATHS, CI_CHANNELS, CONTEXT_CHANNELS, EXPERIMENTS

TSA_BASED = [c for c in CI_CHANNELS if c not in ("rms", "ptp", "kurtosis", "v_peak_mmps", "FLEET_WTMADE")]

# group, meaning, modelling relevance (kept short on purpose; evidence in the notebook)
CHANNEL_NOTES = {
    # ---- context
    "PAU Speed": ("Context", "Shaft speed set by the loading unit, held at 1400 rpm.",
                  "Constant in every run, so it carries no damage information; used only to detect ramp-up/ramp-down and to verify the operating point."),
    "PAU Torque": ("Context", "Load torque applied to the gear (100 ft-lbf; 120 ft-lbf in Exp-A).",
                   "Not a damage signal, but higher load raises vibration levels and speeds up damage; needed as a context input so a load change is not read as damage."),
    "Temperature": ("Context", "Oil/gearbox temperature; rises from about 70 to 125 °F in the first hour of each run.",
                    "Changes lubricant viscosity and shifts several indicators during warm-up; used to define steady state and as a covariate, not as a damage input."),
    "Accel1 RMS": ("Context", "1-s RMS of the axial accelerometer, the only information from the axial sensor.",
                   "Falls over the life of every gear relative to run 1; whether that reflects damage or continued running-in still has to be checked. Candidate input."),
    "Accel2 RMS": ("Context", "1-s RMS of the radial accelerometer.",
                   "Within 1 % of the CI 'rms' in every gear, so it duplicates that indicator; one of the two is enough."),
    # ---- raw-signal statistics
    "rms": ("Raw-signal statistic", "Root-mean-square (energy) of the 1-s radial vibration signal.",
            "Overall level; responds to load, temperature and gear assembly as much as to damage, so it is only useful after normalisation to a reference run."),
    "ptp": ("Raw-signal statistic", "Peak-to-peak amplitude of the 1-s raw signal.",
            "Sensitive to single impacts but also to noise and outliers; strongly affected by warm-up."),
    "kurtosis": ("Raw-signal statistic", "Peakedness of the raw signal (3 for Gaussian noise).",
                 "Rises with impulsive events, but on the raw signal these are diluted by other vibration sources; weak on its own."),
    "v_peak_mmps": ("Raw-signal statistic", "Peak vibration velocity in 10 Hz–10 kHz, similar to ISO machine-severity measures.",
                    "General condition level familiar to plant engineers; mixed trend across gears."),
    # ---- TSA statistics
    "rms-TSA": ("TSA statistic", "Energy of the time-synchronous average, i.e. of the gear's own vibration.",
                "Tracks rms closely (same cluster); overall meshing level rather than local damage."),
    "crest-TSA": ("TSA statistic", "Peak divided by RMS of the TSA.",
                  "Rises when one tooth produces a local peak in the revolution; among the indicators most related to worst-tooth damage."),
    "kurtosis-TSA": ("TSA statistic", "Peakedness of the TSA.",
                     "Rises with localised defects but is sensitive to warm-up; inconsistent sign across gears."),
    "FM0": ("TSA statistic", "Peak-to-peak of the TSA divided by the sum of mesh-harmonic amplitudes.",
            "Designed for major faults such as tooth breakage; nearly flat for pitting, low value here."),
    # ---- difference / residual signal
    "FM4": ("Gear CI (difference signal)", "Kurtosis of the difference signal (TSA minus regular meshing and first sidebands).",
            "Classic indicator of localised damage on one or a few teeth; loses contrast when damage spreads over all teeth."),
    "M6A": ("Gear CI (difference signal)", "Sixth normalised moment of the difference signal.",
            "More sensitive to isolated peaks than FM4 but redundant with it (same cluster) and with a very large range."),
    "M8A": ("Gear CI (difference signal)", "Eighth normalised moment of the difference signal.",
            "Even more peak-sensitive than M6A; redundant with FM4."),
    "NA4": ("Gear CI (residual signal)", "Kurtosis of the residual signal normalised by its running variance over the test history.",
            "Designed to keep rising as damage progresses instead of falling back like FM4; weak in this data."),
    "e_ratio": ("Gear CI (energy)", "Energy ratio: RMS of the difference signal over RMS of the regular meshing signal.",
                "Grows when damage spreads over many teeth (distributed wear), complementing FM4; inconsistent sign across gears."),
    "ALR": ("Gear CI (sidebands)", "Sideband level ratio around the mesh harmonics (organiser's definition, up to harmonic 15).",
            "Sideband growth reflects modulation by damaged teeth; strongly related to the health indicator in B and F."),
    # ---- baseline-normalised
    "FM4star": ("Baseline-normalised CI", "FM4 divided by its value in a fixed baseline file of the same gear.",
                "Removes gear-to-gear offsets; among the strongest relations to the health indicator, but very noisy from second to second, so it needs median aggregation."),
    "M6Astar": ("Baseline-normalised CI", "M6A divided by its baseline value.", "Same behaviour as FM4star (same cluster)."),
    "M8Astar": ("Baseline-normalised CI", "M8A divided by its baseline value.", "Same behaviour as FM4star (same cluster)."),
    "NA4star": ("Baseline-normalised CI", "NA4 divided by its baseline value.",
                "Strong in Exp-F, weak or negative elsewhere."),
    # ---- envelope family
    "rms-e_op": ("Envelope statistic", "RMS of the envelope of a TSA-derived signal (amplitude modulation).",
                 "Amplitude-type envelope level; not redundant with rms on the corrected run table."),
    "ptp-e_op": ("Envelope statistic", "Peak-to-peak of the envelope.", "Amplitude-type envelope level; not redundant with rms."),
    "crest-e_op": ("Envelope statistic", "Peak / RMS of the envelope.", "Shape-type; strongly affected by warm-up; inconsistent sign."),
    "kurtosis-e_op": ("Envelope statistic", "Kurtosis of the envelope.", "Shape-type; noisy; mostly decreasing over life."),
    "skew-e_op": ("Envelope statistic", "Skewness of the envelope.", "Shape-type; inconsistent sign across gears."),
    "5-e_op": ("Envelope statistic", "Fifth moment of the envelope.", "Redundant with 6-e_op (rank correlation above 0.9)."),
    "6-e_op": ("Envelope statistic", "Sixth moment of the envelope.", "Redundant with 5-e_op (rank correlation above 0.9)."),
    # ---- learned
    "FLEET_WTMADE": ("Learned score", "Anomaly score of an autoencoder trained by the organiser on healthy runs of other experiments, applied to the TSA spectrum.",
                     "Strongest single relation to the health indicator in B and F; drifts with warm-up and its level differs between gears."),
    # ---- oil
    "DM4500 bins 0–7": ("Oil", "Cumulative count of particles in eight size bins (≤60 µm to >700 µm), one reading per minute.",
                        "The counter only increases, so its level mainly measures elapsed operation (correlation with run order 0.98–1.00); the debris rate per hour relates only weakly to damage. Not used as a damage input."),
    "ICM2 bins 0–7": ("Oil", "Particle counts per size bin from a second oil sensor, one reading per minute.",
                      "No consistent relation to the health indicator; not used."),
}


def channel_table(relevance: pd.DataFrame | None = None) -> pd.DataFrame:
    t = pd.DataFrame([(k, *v) for k, v in CHANNEL_NOTES.items()], columns=["channel", "group", "meaning", "modelling relevance"])
    if relevance is not None:
        t = t.merge(relevance, on="channel", how="left")
    return t


def missing_summary(tables: dict) -> pd.DataFrame:
    """% of seconds missing per channel and experiment, from the 1 Hz tables."""
    cols = CONTEXT_CHANNELS + CI_CHANNELS
    return pd.DataFrame({e: 100 * d[cols].isna().mean() for e, d in tables.items()}).round(2)


def _cache(name):
    p = PATHS["processed"] / "eda"; p.mkdir(parents=True, exist_ok=True)
    return p / name


def duplicate_content(use_cache: bool = True) -> pd.DataFrame:
    """Content hash of the CI group of every file; returns the files whose content appears more than once."""
    cp = _cache("duplicate_content.parquet")
    if use_cache and cp.exists():
        return pd.read_parquet(cp)
    rows = []
    for fp in sorted(PATHS["raw_lf"].glob("Exp-*/*/*.hdf5")):
        with h5py.File(fp, "r") as h:
            if "CI" not in h:
                continue
            hsh = hashlib.md5(b"".join(h["CI"][k][:].tobytes() for k in sorted(h["CI"]))).hexdigest()
        rows.append(dict(exp=re.search(r"Exp-(\w)_", fp.parts[-3]).group(1),
                         run=int(re.search(r"Run-(\d+)", fp.parts[-2]).group(1)), file=fp.name, hash=hsh))
    d = pd.DataFrame(rows)
    d = d[d.duplicated("hash", keep=False)].sort_values(["hash", "exp", "run"]).reset_index(drop=True)
    d.to_parquet(cp, index=False)
    return d


def archive_comparison(use_cache: bool = True) -> dict:
    """Compare every file of the CI-only archive with the CI group of the matching full-archive file."""
    import json
    cp = _cache("archive_comparison.json")
    if use_cache and cp.exists():
        return json.loads(cp.read_text())
    ci_root = PATHS["raw"] / "low-frequency (CIs)"
    n = same = differ = missing = 0
    for fp in ci_root.glob("Exp-*/*/*.hdf5"):
        lf = PATHS["raw_lf"] / fp.parts[-3].replace("_CI", "_LF") / fp.parts[-2].replace("_CI", "_LF") / fp.name.replace("CI_", "LF_")
        n += 1
        if not lf.exists():
            missing += 1; continue
        with h5py.File(fp, "r") as a, h5py.File(lf, "r") as b:
            ok = ("CI" in a and "CI" in b and sorted(a["CI"]) == sorted(b["CI"])
                  and all(np.array_equal(a["CI"][k][:], b["CI"][k][:], equal_nan=True) for k in a["CI"]))
        same += ok; differ += not ok
    n_lf = len(list(PATHS["raw_lf"].glob("Exp-*/*/*.hdf5")))
    res = dict(ci_archive_files=n, full_archive_files=n_lf, identical=int(same), different=int(differ), no_counterpart=missing)
    cp.write_text(json.dumps(res))
    return res


def run_folder_series(files: pd.DataFrame) -> pd.DataFrame:
    """Logger file series (file-name stems such as 'Gear233Run2') inside each run folder.
    `files` is the concatenated per-file census (sensor_1hz/Exp-X_files.parquet)."""
    f = files.dropna(subset=["t_file"]).copy()
    f["t_file"] = pd.to_datetime(f["t_file"])
    out = []
    for (e, r), g in f.groupby(["exp", "run"]):
        g = g.sort_values("t_file")
        series = list(dict.fromkeys(g["stem"].str.replace(r"^Gear\d+", "", regex=True)))
        gap = g["t_file"].diff().dt.total_seconds().max()
        out.append(dict(exp=e, run=r, files=len(g), file_series=len(series),
                        series_in_time_order=", ".join(series[:4]) + (" …" if len(series) > 4 else ""),
                        max_gap_s=round(gap) if pd.notna(gap) else None))
    return pd.DataFrame(out)


def channel_relevance(minutes: pd.DataFrame, training_table: pd.DataFrame, label="label_area_max") -> pd.DataFrame:
    """Within-gear Spearman between each channel's steady-state run median (divided by the gear's first
    run) and the label. Constant channels give NaN."""
    m = minutes[minutes.steady]
    oil = [c for c in m.columns if c.startswith(("dm4500_", "icm2_"))]
    chans = CONTEXT_CHANNELS + CI_CHANNELS + oil
    R = m.groupby(["exp", "run"])[chans].median().reset_index().merge(training_table[["exp", "run", label]], on=["exp", "run"])
    for c in chans:
        R[c] = R.groupby("exp")[c].transform(lambda s: s / s.iloc[0] if s.iloc[0] else s)
    rows = []
    for c in chans:
        with np.errstate(all="ignore"):
            rho = {e: spearmanr(g[c], g[label]).statistic for e, g in R.groupby("exp")}
        v = np.array(list(rho.values()), float)
        rows.append(dict(channel=c, rho_mean=np.nanmean(v) if np.isfinite(v).any() else np.nan,
                         **{f"rho_{e}": x for e, x in rho.items()}))
    return pd.DataFrame(rows).round(2)
