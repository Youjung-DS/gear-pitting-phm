"""Fixes for the under-predicted last (spall) run of a gear.

Three ideas, each usable inside a cross-validation fold through `models.cv_predict(fit_predict=...)`:

  spall stage   a detector decides whether a run shows a spall; if so the prediction switches from the
                regular regressor to a separate spall level (mean label of the training spall runs);
                `SpallDetector.jump_size` measures how far beyond the thresholds a run is, for a spall
                level that grows with the size of the sensor jump (scripts/27)
  weighting     spall runs count `weight` times in the training loss (tree models), or the regressor
                is trained on the log of the label
  blending      the mean of two regressors, one of which can predict beyond the training range

    SpallDetector(k).fit(train, pool)   k best-separating features of the training gears, each with a threshold
    fit_predict(...)                    one fitted variant -> (info, prediction)
    variant(**settings)                 the same as a callable for models.cv_predict
    VARIANTS                            registry: key -> (name, idea, settings)

Everything is learned from the training gears only: the detector's features and thresholds, the
spall level and the regressor.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import labels as L, models as M

LABEL = L.LABEL                      # pit-area ratio on the 0-1 scale
SPALL_CUT = L.STAGE_CUTS[1]          # 0.33; a run at or above it is a spall run


def is_spall(y, cut=None) -> np.ndarray:
    """Spall runs: label at or above `cut` (default SPALL_CUT; pass another cut for a label on another scale)."""
    return np.asarray(y, float) >= (SPALL_CUT if cut is None else cut)


def separation(train: pd.DataFrame, pool, label=LABEL, cut=None) -> pd.DataFrame:
    """How well each feature separates spall from non-spall runs in the training gears.

    score = gap between the lowest spall value and the highest non-spall value, in standard
    deviations of the non-spall runs (negative when the two groups overlap); threshold = middle of
    the gap; sign = +1 when spall runs are higher."""
    sp = is_spall(train[label], cut); rows = []
    for f in pool:
        x = train[f].values.astype(float)
        if not np.isfinite(x).all() or np.std(x[~sp]) == 0:
            continue
        s = 1.0 if np.median(x[sp]) >= np.median(x[~sp]) else -1.0
        z = s * x; gap = z[sp].min() - z[~sp].max()
        rows.append({"feature": f, "sign": s, "threshold": z[~sp].max() + gap / 2, "score": gap / np.std(z[~sp]), "sd": np.std(z[~sp])})
    return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)


class SpallDetector:
    """Votes of the k features that separate spall from non-spall runs best in the training gears.
    `proba` is the share of features beyond their threshold (0 = no sign of a spall, 1 = all agree)."""

    def __init__(self, k: int = 3, cut=None):
        self.k = k; self.cut = cut

    def fit(self, train: pd.DataFrame, pool, label=LABEL):
        self.table = separation(train, pool, label, self.cut).head(self.k)
        self.level = float(train.loc[is_spall(train[label], self.cut), label].mean())      # the separate spall prediction
        return self

    def proba(self, test: pd.DataFrame) -> np.ndarray:
        votes = [(r.sign * test[r.feature].values.astype(float)) > r.threshold for r in self.table.itertuples()]
        return np.mean(votes, axis=0)

    def exceedance(self, test: pd.DataFrame) -> np.ndarray:
        """How far each run is beyond the thresholds: mean over the detector features of
        (value - threshold) / SD of the non-spall training runs. Negative = below the thresholds."""
        e = [(r.sign * test[r.feature].values.astype(float) - r.threshold) / r.sd for r in self.table.itertuples()]
        return np.mean(e, axis=0)

    def jump_size(self, test: pd.DataFrame) -> np.ndarray:
        """Size of the sensor jump on a log scale: log(1 + exceedance), 0 for runs below the thresholds.
        The log keeps a jump of 30 SD (far outside the training gears) from growing without limit."""
        return np.log1p(np.maximum(self.exceedance(test), 0.0))


def _fit_regressor(model, train, feats, label, weight=None, log=False, cut=None):
    y = train[label].values
    mdl = M.make_model(model, M.feature_signs(train, feats, label) if model == "gbm" else None, feats)
    kw = {}
    if weight is not None:
        if model not in ("gbm", "rf"):
            raise ValueError("run weights are implemented for the tree models (gbm, rf)")
        kw["sample_weight"] = np.where(is_spall(y, cut), float(weight), 1.0)
    mdl.fit(train[feats].values, np.log(y) if log else y, **kw)
    return (lambda d: np.exp(np.ravel(mdl.predict(d[feats].values)))) if log else (lambda d: np.ravel(mdl.predict(d[feats].values)))


def fit_predict(model, train, test, feats, label=LABEL, weight=None, log=False, blend=None, detector_k=0, cut=None):
    """Fit one variant on `train`, predict `test`. Returns (info, prediction); info holds the
    regular prediction, the detector and its spall probability when a spall stage is used."""
    predict = _fit_regressor(model, train, feats, label, weight, log, cut)
    reg = predict(test)
    if blend:
        reg = (reg + _fit_regressor(blend, train, feats, label)(test)) / 2
    info = {"regular": reg}
    if not detector_k:
        return info, reg
    det = SpallDetector(detector_k, cut).fit(train, feats, label)
    p = det.proba(test)
    info.update(detector=det, p_spall=p)
    return info, reg + p * (np.maximum(reg, det.level) - reg)


def variant(**settings):
    """A variant as the `fit_predict` callable of models.cv_predict."""
    def f(model, train, test, feats, label=LABEL):
        return fit_predict(model, train, test, feats, label, **settings)
    f.settings = settings
    return f


# key -> (name, which idea it tests, settings)
VARIANTS = {
    "plain":        ("Unchanged model", "reference", {}),
    "w2":           ("Spall runs weighted x 2", "weighting", dict(weight=2)),
    "w3":           ("Spall runs weighted x 3", "weighting", dict(weight=3)),
    "w5":           ("Spall runs weighted x 5", "weighting", dict(weight=5)),
    "w8":           ("Spall runs weighted x 8", "weighting", dict(weight=8)),
    "log":          ("Trained on the log of the label", "weighting", dict(log=True)),
    "blend_ridge":  ("Blended with Ridge (mean of the two)", "blending", dict(blend="ridge")),
    "blend_gpr":    ("Blended with Gaussian process (mean of the two)", "blending", dict(blend="gpr")),
    "det1":         ("Spall stage, 1 detector feature", "spall stage", dict(detector_k=1)),
    "det3":         ("Spall stage, 3 detector features", "spall stage", dict(detector_k=3)),
    "det5":         ("Spall stage, 5 detector features", "spall stage", dict(detector_k=5)),
    "det3_w3":      ("Spall stage (3 features) + spall runs weighted x 3", "spall stage + weighting", dict(detector_k=3, weight=3)),
}
