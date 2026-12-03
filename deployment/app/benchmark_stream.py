"""Benchmark file-to-prediction compute on the edge, with replay pacing disabled.

Run from project root: python deployment/app/benchmark_stream.py --exp D
No training, no changes to replay data or the existing result CSV.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

import replay
from online_features import OnlineFeatures
from stream_inference import ROOT, infer_row, load_artifacts


def report(name, values):
    if not values:
        print(f'{name}: no samples')
        return
    a = np.asarray(values)
    print(f'{name}: n={len(a)}, mean={a.mean():.3f} ms, '
          f'P95={np.percentile(a, 95):.3f} ms, max={a.max():.3f} ms, '
          f'over 3000 ms={np.count_nonzero(a > 3000)}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exp', default='D')
    p.add_argument('--every', type=int, default=3)
    p.add_argument('--window', type=int, default=3)
    p.add_argument('--max-files', type=int)
    a = p.parse_args()
    model_dir = ROOT / 'models' / 'v1.0.0'
    bundle, config = load_artifacts(model_dir)
    state = OnlineFeatures(a.window)
    if list(bundle['features']) != list(state.features):
        raise ValueError('Online feature schema differs from model')
    size = sum((model_dir / name).stat().st_size for name in
               ('gpr_bundle.joblib', 'method4_config.json'))
    print(f'Combined model artifacts: {size:,} bytes ({size/1e6:.6f} MB)')

    # The replay iterator scans each run to build its historical manifest,
    # then reads the current file immediately before yielding the event.
    # Capture that last read only, not manifest construction or arrival waits.
    original_read = replay.read_lf_file
    last_read_ms = 0.0
    def timed_read(path):
        nonlocal last_read_ms
        start = time.perf_counter()
        result = original_read(path)
        last_read_ms = (time.perf_counter() - start) * 1000
        return result

    replay.read_lf_file = timed_read
    file_times, trigger_times, interval_times, boundary_times = [], [], [], []
    interval_ms = 0.0
    ok = skipped = files = 0
    try:
        for event in replay.replay_files(a.exp, every=a.every, speed=0,
                                         max_files=a.max_files, verbose=True):
            read_ms = last_read_ms
            start = time.perf_counter()
            update = state.consume(event)
            feature_ms = (time.perf_counter() - start) * 1000
            records = []
            if update is not None:
                rows = dict(update.rows)
                if update.completed is not None:
                    rows['completed'] = update.completed
                records = [infer_row(update, row, mode, bundle, config, feature_ms)
                           for mode, row in rows.items()]
            total_ms = read_ms + (time.perf_counter() - start) * 1000
            files += 1
            file_times.append(total_ms)
            interval_ms += total_ms
            ok += sum(r['status'] == 'ok' for r in records)
            skipped += sum(r['status'] == 'skipped' for r in records)
            if records:
                if update.rows:
                    trigger_times.append(total_ms)
                    interval_times.append(interval_ms)
                elif event.run_end:
                    boundary_times.append(total_ms)
            # Reset at each scheduled trigger, including during commissioning,
            # and at actual run boundaries. Do not count waiting for files.
            if event.trigger or event.run_end:
                interval_ms = 0.0
    finally:
        replay.read_lf_file = original_read

    print(f'Files: {files}; successful predictions: {ok}; skipped: {skipped}')
    report('Per incoming file (including non-trigger files)', file_times)
    report('Trigger file to predictions (both modes)', trigger_times)
    report('Total compute since preceding trigger/boundary', interval_times)
    report('Completed-only boundary file', boundary_times)
    print('Includes HDF5 reading, minute aggregation, feature engineering and inference.')
    print('Excludes manifest pre-scan, model loading, acquisition/arrival waits, CSV output and HTTP transport.')


if __name__ == '__main__':
    main()
