"""Steps 6-7: segmentation accuracy and area-ratio error against reference masks."""
from __future__ import annotations
import numpy as np
import pandas as pd


def confusion(pred: np.ndarray, truth: np.ndarray, roi: np.ndarray | None = None) -> dict:
    p, t = pred.astype(bool), truth.astype(bool)
    if roi is not None:
        p, t = p & roi, t & roi
    tp = np.logical_and(p, t).sum(); fp = np.logical_and(p, ~t).sum(); fn = np.logical_and(~p, t).sum()
    return dict(tp=int(tp), fp=int(fp), fn=int(fn))


def segmentation_scores(pred: np.ndarray, truth: np.ndarray, roi: np.ndarray | None = None) -> dict:
    c = confusion(pred, truth, roi)
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    iou = tp / (tp + fp + fn) if tp + fp + fn else np.nan
    dice = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    return dict(iou=iou, dice=dice, precision=prec, recall=rec)


def area_ratio(mask: np.ndarray, roi: np.ndarray) -> float:
    r = roi.sum()
    return float(np.logical_and(mask, roi).sum() / r) if r else np.nan


def area_error(pred: np.ndarray, truth: np.ndarray, roi: np.ndarray) -> dict:
    a_p, a_t = area_ratio(pred, roi), area_ratio(truth, roi)
    return dict(area_pred=a_p, area_true=a_t, abs_error=a_p - a_t,
                rel_error=(a_p - a_t) / a_t if a_t else np.nan)


def score_table(pairs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]) -> pd.DataFrame:
    """pairs: [(name, pred, truth, roi), ...] -> one row per image with all metrics."""
    rows = []
    for name, pred, truth, roi in pairs:
        rows.append({"image": name, **segmentation_scores(pred, truth, roi), **area_error(pred, truth, roi)})
    return pd.DataFrame(rows).set_index("image")
