"""Method 4 inference on engineered run-level features; no fitting.

Run directly to verify against the exported PC reference file.
"""
import json
from pathlib import Path

import joblib
import numpy as np


def predict_method4(X, exp, run, bundle, config):
    """Predict from complete per-gear run histories; preserve input row order."""
    X, exp, run = np.asarray(X), np.asarray(exp), np.asarray(run)
    features = list(bundle['features'])
    if X.ndim != 2 or X.shape[1] != len(features) or len(X) != len(exp) or len(X) != len(run):
        raise ValueError('Input dimensions do not match the feature schema or run identifiers')
    if len(set(zip(exp.tolist(), run.tolist()))) != len(X):
        raise ValueError('Duplicate gear/run identifiers')
    index = {name: i for i, name in enumerate(features)}
    regular = np.ravel(bundle['model'].predict(X))

    # Primary detector: fraction of features beyond their signed thresholds.
    detector = config['primary_detector']
    delta = np.column_stack([
        r['sign'] * X[:, index[r['feature']]] - r['threshold']
        for r in detector
    ])
    votes = (delta > 0).mean(axis=1)
    jump = np.log1p(np.maximum((delta / np.array([r['sd'] for r in detector])).mean(axis=1), 0.0))

    # Secondary detector: compare each run with earlier runs of the same gear.
    rises = {}
    groups = [np.flatnonzero(exp == e) for e in np.unique(exp)]
    groups = [idx[np.argsort(run[idx])] for idx in groups]
    for feature, floor in config['rise_floors'].items():
        z = np.zeros(len(X))
        for idx in groups:
            values = X[idx, index[feature]].astype(float)
            for i in range(3, len(idx)):
                h = values[:i]
                spread = (np.quantile(h, .75) - np.quantile(h, .25)) / 1.349
                z[idx[i]] = (values[i] - np.median(h)) / max(spread, floor)
        rises[feature] = z
    thresholds = config['secondary_thresholds']
    slope_votes = sum((rises[f] > t).astype(int) for f, t in thresholds.items() if f != 'ALR__p95')
    second = (rises['ALR__p95'] > thresholds['ALR__p95']) & (slope_votes >= 2)

    # Apply calibration and both rules in the original script 28 order.
    p = config['calibration']
    z = np.maximum(p['a'] + p['b'] * regular, 0.0)
    z = np.maximum(z, second * p['LA'])
    z = z + votes * (np.maximum(z, p['L0'] + p['c'] * jump) - z)
    for idx in groups:
        z[idx] = np.maximum.accumulate(z[idx])
    return dict(regular=regular, votes=votes, jump=jump, second=second, predictions=z)


def verify():
    root = Path(__file__).resolve().parents[1]
    model_dir = root / 'models' / 'v1.0.0'
    bundle = joblib.load(model_dir / 'gpr_bundle.joblib')
    with (model_dir / 'method4_config.json').open() as f:
        config = json.load(f)
    with np.load(root / 'test_data' / 'method4_reference.npz', allow_pickle=False) as ref:
        result = predict_method4(ref['X'], ref['exp'], ref['run'], bundle, config)
        print('Input shape:', ref['X'].shape)
        for key, actual in result.items():
            expected = ref[key]
            if key in ('votes', 'second'):
                np.testing.assert_array_equal(actual, expected)
            else:
                np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-8)
            print(f'{key}: PASSED (max difference {np.max(np.abs(actual.astype(float) - expected.astype(float))):.3e})')
        print('Method 4 predictions by gear:')
        for e in np.unique(ref['exp']):
            idx = np.flatnonzero(ref['exp'] == e)
            idx = idx[np.argsort(ref['run'][idx])]
            print(e, np.round(result['predictions'][idx], 4))
    print('Complete Method 4 verification PASSED!')


if __name__ == '__main__':
    verify()
