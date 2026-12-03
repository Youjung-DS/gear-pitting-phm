"""Causal, experimental Method 4 features from replayed HDF5 files.

Run from project root: python deployment/app/online_features.py --exp D --max-files 380
No model inference or retraining. Both modes share the completed-run history.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gearphm import engineering as E
from gearphm.config import MISSING_RUN_HOURS
from gearphm.features import minute_table, WARMUP_HOURS
from replay import ReplayEvent, replay_files


@dataclass
class FeatureUpdate:
    exp: str
    run: int
    file_number: int
    timestamp: pd.Timestamp
    run_end: bool
    # Empty during baseline commissioning. One row per mode otherwise.
    rows: dict[str, pd.Series]
    # Snapshot of earlier completed runs, BEFORE the current run is committed.
    history: pd.DataFrame
    # Complete-run feature row, committed only at a real run boundary.
    completed: pd.Series | None


class OnlineFeatures:
    """One instance per gear. Run boundaries come from the replay source.

    Overlapping timestamps are intentionally retained; elapsed time counts
    recorded samples in arrival order, not unique wall-clock seconds.
    The first completed run is the fixed healthy reference. No future-run
    artifact replacement is used. Both modes use the same completed-run state;
    provisional estimates never enter that history. The sliding window selects
    the last N eligible files, not N newly fabricated experimental runs.
    """

    def __init__(self, sliding_files: int = 3):
        if sliding_files < 1:
            raise ValueError('sliding_files must be positive')
        self.sliding_files = sliding_files
        self.features = E.feature_names()
        self.exp = None
        self.run = None
        self._parts: list[pd.DataFrame] = []
        self._history: list[pd.Series] = []
        self._reference: pd.Series | None = None
        self._seconds_before = 0
        self._run_seconds = 0
        self._last_number = 0

    def history(self) -> pd.DataFrame:
        return pd.DataFrame(self._history, columns=['exp', 'run', 'hours', 'duration', 'n_min', 'window'] + self.features)

    def _append(self, event: ReplayEvent):
        if self.exp is None:
            self.exp = event.exp
        if event.exp != self.exp:
            raise ValueError('Use a separate OnlineFeatures instance for each gear')
        if self.run is None:
            if event.file_number != 1:
                raise ValueError('Start replay from the first file of a run')
            self.run = event.run
        if event.run != self.run or event.file_number != self._last_number + 1:
            raise ValueError('Missing or out-of-order file, or previous run was not finalized')
        self._last_number = event.file_number
        d = event.data.copy()
        d['exp'], d['run'] = event.exp, event.run
        d['stem'], d['file_idx'] = event.meta['stem'], event.meta['file_idx']
        d['t'] = event.timestamp.floor('s') + pd.to_timedelta(d['sec'], unit='s')
        # Treat files as sequential incoming measurements, even if their
        # recorded timestamps overlap. Aggregate each file exactly once.
        d['op_hours'] = (self._seconds_before + self._run_seconds + np.arange(len(d), dtype='float64')) / 3600
        missing = sum(h for (e, r), h in MISSING_RUN_HOURS.items() if e == self.exp and r < self.run)
        d['op_hours_nominal'] = d['op_hours'] + missing
        for c in E.CHANNELS:
            if c not in d:
                d[c] = np.nan
        minute = minute_table(d)
        # minute_table on a single file resets run_hours; restore the
        # elapsed recorded time since the actual start of this run.
        minute['run_hours'] = self._run_seconds / 3600
        minute['steady'] = minute['run_hours'] >= WARMUP_HOURS
        self._parts.append(minute)
        self._run_seconds += len(d)

    def _minutes(self):
        return pd.concat(self._parts, ignore_index=True)

    @staticmethod
    def _raw(minutes: pd.DataFrame) -> pd.Series:
        return E.run_statistics(minutes, channels=E.CHANNELS).iloc[0]

    def _normalise(self, raw: pd.Series) -> pd.Series:
        ref = self._reference
        if ref is None:
            raise RuntimeError('Healthy reference has not been established')
        prev = self._history[-1] if self._history else None
        out = {k: raw[k] for k in ['exp', 'run', 'hours', 'duration', 'n_min', 'window']}
        for c in E.CHANNELS:
            r, ri = float(ref[f'{c}__med']), float(ref[f'{c}__iqr'])
            def rel(v):
                v = float(v)
                with np.errstate(divide='ignore', invalid='ignore'):
                    return float(np.divide(v - r, abs(r)) if c in E.ADDITIVE else np.log(np.divide(v, r)))
            with np.errstate(divide='ignore', invalid='ignore'):
                iqr = float(np.divide(raw[f'{c}__iqr'] - ri, ri) if c in E.ADDITIVE else np.log(np.divide(raw[f'{c}__iqr'], ri)))
            med, first, last = (rel(raw[f'{c}__{k}']) for k in ('med', 'first', 'last'))
            med = med if np.isfinite(med) else np.nan
            old_med = prev[f'{c}__med'] if prev is not None else med
            old_cum = prev[f'{c}__cumex'] if prev is not None else 0.0
            old_max = prev[f'{c}__rmax'] if prev is not None else np.nan
            diff = med - old_med
            vals = dict(med=med, iqr=iqr, p95=rel(raw[f'{c}__p95']), last=last,
                        slope=last-first, dprev=diff if np.isfinite(diff) else 0.0,
                        cumex=(old_cum if np.isfinite(old_cum) else self._last_finite(f'{c}__cumex', 0.0)) + med * raw['duration'],
                        rmax=np.fmax(old_max if np.isfinite(old_max) else self._last_finite(f'{c}__rmax', np.nan), med) if np.isfinite(med) else np.nan)
            out.update({f'{c}__{k}': float(v) if np.isfinite(v) else np.nan for k, v in vals.items()})
        return pd.Series(out)

    def _last_finite(self, key, default):
        for row in reversed(self._history):
            if np.isfinite(row[key]):
                return row[key]
        return default

    def consume(self, event: ReplayEvent) -> FeatureUpdate | None:
        self._append(event)
        if not (event.trigger or event.run_end):
            return None
        if self._reference is None and not event.run_end:
            return None  # first-run commissioning; no future baseline access
        minutes = self._minutes()
        full = self._raw(minutes)
        history = self.history()
        rows = {}
        completed = None
        if self._reference is not None and event.trigger:
            recent = minutes.tail(self.sliding_files)
            if not recent.empty:
                # Preserve actual elapsed run time, even for a short window.
                # cumex remains the original med * elapsed-duration formula;
                # for sliding this is an extrapolation, not an integral of CI.
                short = self._raw(recent)
                short['duration'], short['hours'] = full['duration'], full['hours']
                rows['sliding'] = self._normalise(short)
            rows['expanding'] = self._normalise(full)
        if event.run_end:
            if self._reference is None:
                self._reference = full.copy()
            completed = self._normalise(full)
            self._history.append(completed)
            self._seconds_before += self._run_seconds
            self._run_seconds = 0
            self.run = None
            self._parts.clear()
            self._last_number = 0
        return FeatureUpdate(event.exp, event.run, event.file_number, event.timestamp,
                             event.run_end, rows, history, completed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exp', default='D')
    p.add_argument('--every', type=int, default=3)
    p.add_argument('--window', type=int, default=3)
    p.add_argument('--max-files', type=int, default=None)
    p.add_argument('--speed', type=float, default=0)
    args = p.parse_args()
    state = OnlineFeatures(args.window)
    updates = 0
    for event in replay_files(args.exp, every=args.every, speed=args.speed, max_files=args.max_files, verbose=True):
        u = state.consume(event)
        if u is None:
            continue
        if u.completed is not None:
            print(f'{u.exp} Run-{u.run}: complete-run history committed | history rows: {len(state.history())}', flush=True)
        for mode, row in u.rows.items():
            x = row[state.features].to_numpy(dtype=float)
            print(f'{u.exp} Run-{u.run} file {u.file_number}: {mode:9s} | features={len(x)} | finite={np.isfinite(x).sum()} | n_min={row.n_min} | window={row.window} | M6Astar__p95={row["M6Astar__p95"]:.6f}', flush=True)
        updates += bool(u.rows)
    print(f'Feature replay complete: {updates} prediction events; {len(state.history())} completed runs. No inference performed.')


if __name__ == '__main__':
    main()
