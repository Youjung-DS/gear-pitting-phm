"""Feature engineering: from minute-level condition indicators to run-level features.

Every channel (26 organiser CIs + axial accelerometer RMS) gives eight features per run. All are
changes relative to the same gear's first run (its healthy reference, value 0), so gear-to-gear
offsets cancel.

    med     median level of the run                     log-ratio to the run-1 median
    iqr     spread (inter-quartile range)               log-ratio to the run-1 spread
    p95     95th percentile (peaks)                     log-ratio to the run-1 median
    last    median of the last hour of the run          log-ratio to the run-1 median (state closest to the photo)
    slope   last hour against first steady hour         log(last / first)             (change inside the run)
    dprev   med of this run minus med of the previous run                             (change between runs)
    cumex   sum over runs so far of med x run hours                                   (accumulated excess over healthy)
    rmax    largest med so far                                                        (monotone version of med)

The run window is the steady part of the run (first hour removed); runs with fewer than
MIN_STEADY steady minutes use their second half. Baseline artefacts (a *star run value more than
STAR_RATIO times the gear's median) are replaced by the nearest run of the same gear, for the *star
CIs and ALR.

    run_statistics(minutes)   raw statistics per run and channel
    engineer(minutes)         the normalised feature table (one row per run)
    feature_names(channels)   list of feature columns;  split(name) -> (channel, statistic)
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .config import CI_CHANNELS
from .models import MIN_STEADY, STAR_RATIO

CHANNELS = CI_CHANNELS + ["Accel1 RMS"]
STATS = {"med": "median level", "iqr": "spread (IQR)", "p95": "95th percentile",
         "last": "last hour of the run", "slope": "change inside the run",
         "dprev": "change from previous run", "cumex": "accumulated excess", "rmax": "running maximum"}
_RAW = ["med", "iqr", "p95", "first", "last"]
ADDITIVE = ("ALR", "FM0")            # can be <= 0: relative change instead of a log-ratio


def feature_names(channels=CHANNELS, stats=STATS) -> list:
    return [f"{c}__{s}" for c in channels for s in stats]


def split(name: str) -> tuple:
    c, s = name.rsplit("__", 1)
    return c, s


def pretty(name: str) -> str:
    c, s = split(name)
    return f"{c} [{s}]"


def run_statistics(minutes: pd.DataFrame, channels=CHANNELS, min_steady: int = MIN_STEADY, edge: int = 60) -> pd.DataFrame:
    """Raw statistics per run: median, IQR, 95th percentile, and the median of the first / last
    `edge` minutes of the run window. Also hours (end of run), duration and window used."""
    channels = [c for c in channels if c in minutes.columns]
    rows = []
    for (e, r), g in minutes.groupby(["exp", "run"], sort=True):
        w, window = g[g.steady], "steady"
        if len(w) < min_steady:
            w, window = g[g.run_hours >= g.run_hours.max() / 2], "second half"
        w = w.sort_values("run_hours")
        k = max(1, min(edge, len(w) // 2))
        X = w[channels]
        q = X.quantile([0.25, 0.5, 0.75, 0.95])
        row = {"exp": e, "run": r, "hours": g.op_hours_nominal.max(), "duration": g.run_hours.max(),
               "n_min": len(w), "window": window}
        for c in channels:
            row[f"{c}__med"] = q.loc[0.5, c]
            row[f"{c}__iqr"] = q.loc[0.75, c] - q.loc[0.25, c]
            row[f"{c}__p95"] = q.loc[0.95, c]
            row[f"{c}__first"] = X[c].iloc[:k].median()
            row[f"{c}__last"] = X[c].iloc[-k:].median()
        rows.append(row)
    return pd.DataFrame(rows)


BASELINE_CHANNELS = ["ALR"]          # besides the *star CIs: also computed against the stored baseline


def _clean_baseline(raw: pd.DataFrame, channels, star_ratio: float) -> pd.DataFrame:
    """A run is a baseline artefact when one of its *star medians is more than star_ratio times the
    gear's median (Exp-A run 1: FM4star 1505 against about 10). All statistics of the channels that
    use the stored baseline (*star CIs and ALR) are then replaced by the nearest run of the gear."""
    out = raw.sort_values(["exp", "run"]).copy()
    stars = [c for c in channels if c.endswith("star")]
    bad = pd.Series(False, index=out.index)
    for c in stars:
        bad |= out[f"{c}__med"] > star_ratio * out.groupby("exp")[f"{c}__med"].transform("median")
    for c in stars + [c for c in BASELINE_CHANNELS if c in channels]:
        cols = [f"{c}__{k}" for k in _RAW]
        out.loc[bad, cols] = np.nan
        out[cols] = out.groupby("exp")[cols].transform(lambda v: v.bfill().ffill())
    out["baseline_artefact"] = bad
    return out


def engineer(minutes: pd.DataFrame, channels=CHANNELS, min_steady: int = MIN_STEADY,
             star_ratio: float = STAR_RATIO, additive=ADDITIVE) -> pd.DataFrame:
    """Run-level feature table: exp, run, hours, duration, n_min, window + 8 features per channel.

    Change from the healthy reference is measured as a log-ratio, log(x / run-1 value), which is 0
    for a healthy gear, symmetric for rises and falls, and keeps the very large end-of-life readings
    (thousands of times the healthy value for the higher-order CIs) on a usable scale. Channels that
    can be zero or negative (`additive`: ALR, FM0) use the relative change (x - ref) / |ref| instead."""
    channels = [c for c in channels if c in minutes.columns]
    raw = _clean_baseline(run_statistics(minutes, channels, min_steady), channels, star_ratio)
    out = raw[["exp", "run", "hours", "duration", "n_min", "window", "baseline_artefact"]].copy()
    grp = raw.groupby("exp")
    new = {}
    for c in channels:
        ref = grp[f"{c}__med"].transform("first")
        ref_iqr = grp[f"{c}__iqr"].transform("first")
        if c in additive:
            rel = lambda x: (x - ref) / ref.abs()
            first, last = rel(raw[f"{c}__first"]), rel(raw[f"{c}__last"])
            new[f"{c}__iqr"] = (raw[f"{c}__iqr"] - ref_iqr) / ref_iqr
        else:
            rel = lambda x: np.log(x / ref)
            first, last = rel(raw[f"{c}__first"]), rel(raw[f"{c}__last"])
            new[f"{c}__iqr"] = np.log(raw[f"{c}__iqr"] / ref_iqr)
        med = rel(raw[f"{c}__med"])
        new[f"{c}__med"] = med
        new[f"{c}__p95"] = rel(raw[f"{c}__p95"])
        new[f"{c}__last"] = last
        new[f"{c}__slope"] = last - first
        new[f"{c}__dprev"] = med.groupby(raw.exp).diff().fillna(0.0)
        new[f"{c}__cumex"] = (med * raw.duration).groupby(raw.exp).cumsum()
        new[f"{c}__rmax"] = med.groupby(raw.exp).cummax()
    cols = [f"{c}__{k}" for c in channels for k in STATS]
    return pd.concat([out, pd.DataFrame(new, index=raw.index)[cols]], axis=1).reset_index(drop=True)


def own_history_rise(table: pd.DataFrame, feature: str, floor: float, min_runs: int = 3) -> np.ndarray:
    """Rise of a feature against the gear's OWN earlier runs: (value - median of the earlier runs) /
    spread of the earlier runs (IQR-based SD, at least `floor`). 0 while fewer than `min_runs` earlier
    runs exist. Uses only runs before the current one, so it can be computed while the gear is running.
    `table` must be sorted by exp, run; the result is in the same order."""
    out = []
    for _, g in table.groupby("exp", sort=False):
        x = g[feature].values.astype(float); z = np.zeros(len(x))
        for i in range(min_runs, len(x)):
            h = x[:i]
            z[i] = (x[i] - np.median(h)) / max((np.quantile(h, 0.75) - np.quantile(h, 0.25)) / 1.349, floor)
        out.append(z)
    return np.concatenate(out)


def rise_floor(train: pd.DataFrame, feature: str) -> float:
    """Typical run-to-run spread of a feature inside a training gear (last run left out): the lower
    limit of the spread in `own_history_rise`, so that a very quiet gear does not turn noise into a rise."""
    sd = [(g[feature].iloc[:-1].quantile(0.75) - g[feature].iloc[:-1].quantile(0.25)) / 1.349 for _, g in train.groupby("exp", sort=False)]
    return float(max(np.median(sd), 1e-6))
