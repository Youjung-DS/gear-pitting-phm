"""Experimental Method 4 streaming replay, with no retraining.

Run from project root:
    python deployment/app/stream_inference.py --exp D --every 3 --window 3 --max-files 383 --speed 0

The two modes share completed-run history, but never commit provisional rows.
Outputs are provisional estimates on a run-trained model, not validated
three-minute damage measurements. Timestamp overlaps are retained upstream.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd

from method4 import predict_method4
from online_features import OnlineFeatures, FeatureUpdate
from replay import replay_files

ROOT = Path(__file__).resolve().parents[1]
FIELDS = [
    'exp', 'run', 'file_number', 'timestamp', 'mode', 'run_end',
    'hours', 'duration', 'n_min', 'window', 'finite_features', 'model_version',
    'status', 'reason', 'regular', 'votes', 'jump', 'second', 'prediction',
    'feature_ms', 'inference_ms',
]


def load_artifacts(model_dir: Path):
    # Only load trusted, locally exported model artifacts.
    bundle = joblib.load(model_dir / 'gpr_bundle.joblib')
    with (model_dir / 'method4_config.json').open(encoding='utf-8') as f:
        config = json.load(f)
    if config['method'] != 4:
        raise ValueError('Expected Method 4 configuration')
    return bundle, config


def infer_row(update: FeatureUpdate, row: pd.Series, mode: str,
              bundle: dict, config: dict, feature_ms: float) -> dict:
    """Evaluate earlier completed runs + ONE current provisional/complete row.

    Missing non-detector features may be imputed by the fitted GPR pipeline.
    Do not silently impute missing detector values or change the frozen rules.
    If an applicable detector needs missing values, report a skipped prediction.
    """
    features = list(bundle['features'])
    table = pd.concat([update.history, row.to_frame().T], ignore_index=True)
    X = table[features].to_numpy(dtype=float)
    X = X.copy()
    X[~np.isfinite(X)] = np.nan
    record = dict(
        exp=update.exp, run=update.run, file_number=update.file_number,
        timestamp=str(update.timestamp), mode=mode, run_end=update.run_end,
        hours=float(row['hours']), duration=float(row['duration']),
        n_min=int(row['n_min']), window=str(row['window']),
        finite_features=int(np.isfinite(X[-1]).sum()),
        model_version=config['version'], status='skipped', reason='',
        regular=None, votes=None, jump=None, second=None, prediction=None,
        feature_ms=round(feature_ms, 3), inference_ms=None,
    )
    start = time.perf_counter()
    ix = {name: i for i, name in enumerate(features)}
    primary = [r['feature'] for r in config['primary_detector']]
    missing = [f for f in primary if not np.isfinite(X[:, ix[f]]).all()]
    # The secondary rule uses the current row and earlier completed runs,
    # but only activates after at least three earlier runs exist.
    if len(table) >= 4:
        missing.extend(f for f in config['rise_floors']
                       if not np.isfinite(X[:, ix[f]]).all())
    if missing:
        record['reason'] = 'Missing detector data in current/completed history: ' + ', '.join(sorted(set(missing)))
    else:
        result = predict_method4(X, table['exp'].to_numpy(dtype=str),
                                 table['run'].to_numpy(dtype=int), bundle, config)
        numeric = [float(result[k][-1]) for k in ('regular', 'votes', 'jump', 'predictions')]
        if not np.isfinite(numeric).all():
            record['reason'] = 'Non-finite Method 4 output'
        else:
            record.update(status='ok', regular=numeric[0], votes=numeric[1],
                          jump=numeric[2], second=bool(result['second'][-1]), prediction=numeric[3])
    record['inference_ms'] = round((time.perf_counter() - start) * 1000, 3)
    return record


def run_stream(exp: str, *, every: int, window: int, speed: float,
               max_files: int | None, model_dir: Path, output: Path):
    bundle, config = load_artifacts(model_dir)
    state = OnlineFeatures(window)
    if list(bundle['features']) != list(state.features):
        raise ValueError('Online feature schema differs from the trained model')
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = {'ok': 0, 'skipped': 0}
    event_times = []
    completed_runs = 0
    with output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for event in replay_files(exp, every=every, speed=speed, max_files=max_files, verbose=True):
            event_start = time.perf_counter()
            update = state.consume(event)
            feature_ms = (time.perf_counter() - event_start) * 1000
            if update is None:
                continue
            rows = dict(update.rows)
            # Completed-run reference is reported separately, even when the
            # run ends between regular triggers. Baseline commissioning is
            # represented by its completed-run reference only.
            if update.completed is not None:
                rows['completed'] = update.completed
                completed_runs += 1
            records = [infer_row(update, row, mode, bundle, config, feature_ms)
                       for mode, row in rows.items()]
            event_ms = (time.perf_counter() - event_start) * 1000
            if records:
                event_times.append(event_ms)
            for r in records:
                writer.writerow(r)
                counts[r['status']] += 1
                tag = f"{r['exp']} Run-{r['run']} file {r['file_number']} | {r['mode']:9s}"
                if r['status'] == 'ok':
                    print(f"{tag} | damage={r['prediction']:.4f} | votes={r['votes']:.2f} | second={r['second']} | inference={r['inference_ms']:.2f} ms", flush=True)
                else:
                    print(f"{tag} | SKIPPED: {r['reason']}", flush=True)
            f.flush()
    print(f"Streaming replay complete: {counts['ok']} predictions, {counts['skipped']} skipped; {completed_runs} completed runs (including commissioning).")
    if event_times:
        print(f"Feature + inference processing per output event (all modes): mean={np.mean(event_times):.3f} ms, P95={np.percentile(event_times, 95):.3f} ms, max={np.max(event_times):.3f} ms")
        print('Timing excludes HDF5 reading, replay pacing, earlier non-trigger file processing and CSV output; not an end-to-end benchmark.')
    print(f'Saved: {output}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exp', default='D')
    p.add_argument('--every', type=int, default=3)
    p.add_argument('--window', type=int, default=3)
    p.add_argument('--max-files', type=int, default=None)
    p.add_argument('--speed', type=float, default=0)
    p.add_argument('--model-dir', type=Path, default=ROOT / 'models' / 'v1.0.0')
    p.add_argument('--output', type=Path, default=None)
    a = p.parse_args()
    output = a.output if a.output is not None else ROOT / 'results' / f'stream_{a.exp.upper()}.csv'
    run_stream(a.exp, every=a.every, window=a.window, speed=a.speed,
               max_files=a.max_files, model_dir=a.model_dir, output=output)


if __name__ == '__main__':
    main()
