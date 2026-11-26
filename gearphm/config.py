"""Central configuration: paths, constants, channel groups and known data quirks.

Everything specific to *this* machine lives in ``PATHS`` and can be overridden
with the ``GEARPHM_DATA_ROOT`` environment variable, so the same code runs on
another workstation or an edge device without edits.
"""
from __future__ import annotations
import os
from pathlib import Path

# --------------------------------------------------------------------------- paths
_DATA_ROOT = Path(os.environ.get("GEARPHM_DATA_ROOT",
                                 Path.home() / "Data" / "gear_tooth_PHMDataChallengeUS_2026"))
PATHS = {
    "data_root": _DATA_ROOT,
    "raw_zips":  _DATA_ROOT / "Train",                       # organiser zips (untouched)
    "raw":       _DATA_ROOT / "raw",                         # extracted zips
    "raw_lf":    _DATA_ROOT / "raw" / "low-frequency (CIs + Oil + Environment)",
    "raw_photos": _DATA_ROOT / "raw" / "photos",
    "test_zip":  _DATA_ROOT / "Test" / "low-frequency (CIs + Oil + Environment) (1).zip",
    "raw_lf_test": _DATA_ROOT / "raw" / "test_lf",          # extracted test experiments (D, E), same layout as raw_lf
    "val_zip":   _DATA_ROOT / "Validation" / "Exp-G_HDF5_LF.zip",
    "raw_lf_val": _DATA_ROOT / "raw" / "validation_lf",    # extracted validation experiment (G), same layout as raw_lf
    "processed": _DATA_ROOT / "processed",                   # parquet tables, derived labels
    "project":   Path(__file__).resolve().parents[1],
    "figures":   Path(__file__).resolve().parents[1] / "reports" / "figures",
}
for _k in ("processed", "figures"):
    PATHS[_k].mkdir(parents=True, exist_ok=True)

def save_csv(df, path, **kw):
    """Write a CSV; if the file is open in another program (Excel locks it), warn instead of failing."""
    try:
        df.to_csv(path, **kw)
        return True
    except PermissionError:
        print(f"WARNING: {path} is open in another program and was not updated")
        return False


# --------------------------------------------------------------------------- constants
EXPERIMENTS = ["A", "B", "C", "F"]          # training experiments with photos
TEST_EXPERIMENTS = ["D", "E"]               # test experiments: sensor data only, leaderboard feedback once a day
VALIDATION_EXPERIMENTS = ["G"]              # validation experiment: sensor data only, final evaluation, no feedback
N_TEETH = 28
FS_VIB_HZ = 102_400                         # raw accelerometer sampling rate (raw data not yet provided)
FS_LF_HZ = 1                                # context + CI cadence
FILE_SECONDS = 60                           # one HDF5 file = one minute
NOMINAL_RUN_HOURS = 6.0
MIN_FILE_SAMPLES = 30                       # drop acquisition-restart fragments shorter than this

# Context channels (1 Hz, LabVIEW)
CONTEXT_CHANNELS = ["Accel1 RMS", "Accel2 RMS", "PAU Speed", "PAU Torque", "Temperature"]
CONTEXT_UNITS = {"Accel1 RMS": "g", "Accel2 RMS": "g", "PAU Speed": "RPM",
                 "PAU Torque": "ft-lbf", "Temperature": "degF"}

# Condition indicators (1 s segments, radial accelerometer "Accel 2")
CI_RAW_STATS   = ["rms", "ptp", "kurtosis", "v_peak_mmps"]             # on the raw signal
CI_TSA         = ["rms-TSA", "crest-TSA", "kurtosis-TSA", "FM0"]        # on the time-synchronous average
CI_RESIDUAL    = ["FM4", "M6A", "M8A", "NA4", "e_ratio", "ALR"]         # classical gear CIs (difference / residual)
CI_STAR        = ["FM4star", "M6Astar", "M8Astar", "NA4star"]           # baseline-normalised variants
CI_ENVELOPE    = ["rms-e_op", "ptp-e_op", "crest-e_op", "kurtosis-e_op", "skew-e_op", "5-e_op", "6-e_op"]
CI_LEARNED     = ["FLEET_WTMADE"]                                       # organiser-trained anomaly score
CI_CHANNELS = CI_RAW_STATS + CI_TSA + CI_RESIDUAL + CI_STAR + CI_ENVELOPE + CI_LEARNED

OIL_GROUPS = {"DM4500 Data": "dm4500", "ICM2 Data": "icm2"}   # particle counters, 1 value per file

# --------------------------------------------------------------------------- known data issues
# Quirks found during the data audit on 2026-10-06. The loaders consult this
# dictionary to populate ``quality_flag``; keep it authoritative.
KNOWN_ISSUES = {
    ("A", 2): "Sensor files are a byte-level copy of Run-1 (367/372 identical, all CI arrays equal). "
              "Photos for Run-2 exist (shot 2024-09-18), so the true Run-2 sensor data is missing. "
              "Exclude from sensor-side training; keep the photo checkpoint.",
    ("F", 2): "Folder also contains ~85 one-second acquisition-restart files (stems Run3..Run86); "
              "main session is stem Run2 (358 files). Loader drops fragments < MIN_FILE_SAMPLES.",
    ("F", 4): "Two acquisition sessions (stems Run6: 313 files, Run7: 32 files) plus ~180 one-second "
              "fragments. Sort by timestamp, drop fragments.",
    ("F", 5): "Main session is stem Run11 (371 files) preceded by short start-up sessions.",
    ("C", 1): "Two contiguous acquisition sessions (stems Run1, Run2).",
    ("C", 9): "Two contiguous acquisition sessions (stems Run9, Run10); files not in filename order.",
}

# Runs whose sensor files must not enter the 1 Hz data table (they stay in the file census).
EXCLUDE_RUNS = {("A", 2)}
# Runs that physically happened (photos exist) but have no usable sensor data: assumed duration in hours.
MISSING_RUN_HOURS = {("A", 2): 6.0}
