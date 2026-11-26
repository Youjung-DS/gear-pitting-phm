"""Step 4: the effective tooth surface (region of interest).

Why: the frame contains the dark side walls, the glare above the chamfer and the gear body
below. All three produce false "pits". An intensity threshold (Otsu) does not work here
because the pitting band and the spall craters are themselves dark and would be cut out.
The face is instead located from its geometry, which is the same for every photo of a
tooth-on-a-jig setup:

  * columns: the longest run of columns whose mean brightness is above a fraction of the
    maximum (the side walls are dark);
  * top: below the last strong horizontal brightness edge in the upper part of the frame
    (the glare-to-face transition and the chamfer line);
  * bottom: a fixed margin (gear body);
  * a safety margin is removed on the left / right.

The first attempt (blur, Otsu threshold, largest bright component) is kept as
otsu_face_mask for comparison only.
"""
from __future__ import annotations
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d


def face_geometry(img: np.ndarray, blur: int = 15, col_frac: float = 0.55, shrink_frac: float = 0.08,
                  row_margin: tuple = (0.08, 0.08), chamfer_search: float = 0.30,
                  edge_thresh: float = 0.015, edge_pad: int = 6) -> dict:
    """The geometric face rule with its intermediate quantities (for plots and checks).

    blur            box blur before profiling (suppresses pits and grain)
    col_frac        column is 'face' if its mean brightness > col_frac * max column brightness
    shrink_frac     fraction of the face width removed on each side
    row_margin      rows cut at the top / bottom of the frame (fractions of the height)
    chamfer_search  look for the chamfer / glare edge in this top fraction of the remaining rows
    edge_thresh     a row is an 'edge' if |d brightness / d row| > edge_thresh * face brightness;
                    the face starts below the last such row in the search zone
    edge_pad        rows added below that edge

    Returns dict with the box (x0, x1, y0, y1), the column profile and its threshold, the row
    profile, its gradient, the edge threshold and the search zone (rows y_min .. y_search).
    """
    h, w = img.shape
    b = cv2.blur(img, (blur, blur)).astype(np.float32)
    col = b.mean(axis=0)
    col_thr = col_frac * col.max()
    xs = np.where(col > col_thr)[0]
    if xs.size == 0:
        return dict(box=None, col=col, col_thr=col_thr)
    breaks = np.where(np.diff(xs) > 1)[0]
    seg = max(np.split(xs, breaks + 1), key=len)
    bx0, bx1 = int(seg[0]), int(seg[-1]) + 1
    pad = int((bx1 - bx0) * shrink_frac)
    x0, x1 = bx0 + pad, bx1 - pad
    y0, y1 = int(h * row_margin[0]), h - int(h * row_margin[1])
    y_min = y0
    row = gaussian_filter1d(b[:, x0:x1].mean(axis=1), 2)
    ytop = y0 + int((y1 - y0) * chamfer_search)
    face_level = np.median(row[ytop:y1])
    grad_full = np.abs(np.gradient(row))
    grad = grad_full[y0:ytop]
    strong = np.where(grad > edge_thresh * face_level)[0]
    edge_row = None
    if strong.size:
        edge_row = y0 + int(strong[-1])
        y0 = min(edge_row + edge_pad, ytop)
    return dict(box=(x0, x1, y0, y1), bright_cols=(bx0, bx1), col=col, col_thr=col_thr, row=row,
                grad=grad_full, edge_thr=edge_thresh * face_level, y_min=y_min, y_search=ytop,
                edge_row=edge_row)


def tooth_face_mask(img: np.ndarray, **params) -> np.ndarray:
    """Boolean mask of the tooth face (geometric rule, parameters as in face_geometry)."""
    g = face_geometry(img, **params)
    m = np.zeros(img.shape, bool)
    if g["box"] is not None:
        x0, x1, y0, y1 = g["box"]
        m[y0:y1, x0:x1] = True
    return m


def otsu_face_mask(img: np.ndarray, blur: int = 15, row_margin: tuple = (0.06, 0.06)) -> np.ndarray:
    """First attempt, kept only for comparison: blur, Otsu threshold, largest bright component.
    It fails on damaged teeth because the pitting band and spall craters are dark and fall
    below the Otsu threshold, so they are cut out of the face (or split it in two)."""
    h, w = img.shape
    b = cv2.blur(img, (blur, blur))
    _, th = cv2.threshold(b, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th[: int(h * row_margin[0])] = 0
    th[h - int(h * row_margin[1]):] = 0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(th, 8)
    if n <= 1:
        return np.zeros((h, w), bool)
    big = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return lab == big


def face_bbox(mask: np.ndarray) -> tuple:
    ys, xs = np.where(mask)
    if ys.size == 0:
        return (0, 0, 0, 0)
    return int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum(); union = np.logical_or(a, b).sum()
    return float(inter / union) if union else np.nan


def coverage(face: np.ndarray, damage: np.ndarray) -> float:
    """Fraction of damage pixels that lie inside the face mask (should be close to 1)."""
    d = damage.sum()
    return float(np.logical_and(face, damage).sum() / d) if d else np.nan
