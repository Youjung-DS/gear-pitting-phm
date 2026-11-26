"""Image-based damage quantification for a single tooth photograph (sub-problem 1).

What the photos show
--------------------
* A brand-new tooth has a matte, grainy ground finish over the whole flank.
* Running polishes the flank; micro-pitting then grows as a *localised* rough
  stripe along the pitch line, widening and roughening with time.
* Late in life, macro-spalls (large craters) appear on a few teeth and extend the
  rough region far below the pitch line.

Therefore "damage" is defined as *localised excess roughness*: a peak in the
row-wise roughness profile that stands out from the surrounding flank.  A
uniformly rough (new) flank or a uniformly smooth (polished) flank both score ~0.
Everything is normalised per image, so camera / lighting changes between photo
sessions have limited influence.

Pipeline (deterministic, no learning; parameters in DEFAULTS)
  1. grey, downscale to ``work_w`` px wide, flatten slow illumination
  2. roughness map  r = gauss(|I_flat - gauss(I_flat, s_small)|, s_big)
  3. tooth-face ROI: longest run of bright columns (cuts side walls), shrunk by
     ``col_shrink``; rows cut by fixed margins
  4. row profile  prof(y) = mean_x r ; floor = low percentile of prof
     peak/prominence of the profile; band rows = contiguous rows around the peak
     with prof > floor + band_level * prominence
  5. metrics (all dimensionless, 0 for an undamaged flank):
       band_height_frac   band rows / ROI rows
       band_width_frac    fraction of columns inside the band that are rough
       band_excess        sum over band rows of (prof - floor) / floor / ROI rows
                          -> "how much extra roughness, integrated over the band"
       peak_ratio         peak / floor
       spall_area_frac    largest connected rough blob / ROI area
       damage_area_frac   rough pixels / ROI area
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
import cv2

DEFAULTS = dict(work_w=640, col_frac=0.55, col_shrink=0.08, row_margin=(0.12, 0.10),
                flat_sigma=25, flat_floor=30.0, norm_pow=0.5, s_small=1.5, s_mid=4.0, s_big=3.0,
                floor_pct=20, band_level=0.4, min_peak_ratio=1.25, smooth_rows=5,
                open_px=5, min_blob_px=400)

METRICS = ["band_height_frac", "band_width_frac", "band_excess", "peak_ratio",
           "spall_area_frac", "below_band_frac", "damage_area_frac"]


@dataclass
class DamageResult:
    band_height_frac: float
    band_width_frac: float
    band_excess: float
    peak_ratio: float
    spall_area_frac: float
    below_band_frac: float   # rough pixels below the band (macro-spalls extend down the flank) / ROI area
    damage_area_frac: float
    roi: tuple            # (x0, x1, y0, y1) in work-image pixels
    band_rows: tuple      # (y_top, y_bot) in work-image pixels, (-1, -1) if none


def _roi(gray, col_frac, col_shrink, row_margin):
    h, w = gray.shape
    col_mean = cv2.blur(gray, (15, 15)).mean(axis=0)
    xs = np.where(col_mean > col_frac * col_mean.max())[0]
    y0, y1 = int(h * row_margin[0]), int(h * (1 - row_margin[1]))
    if xs.size == 0:
        return 0, w, y0, y1
    breaks = np.where(np.diff(xs) > 1)[0]
    seg = max(np.split(xs, breaks + 1), key=len)
    x0, x1 = int(seg[0]), int(seg[-1]) + 1
    pad = int((x1 - x0) * col_shrink)
    return x0 + pad, x1 - pad, y0, y1


def roughness_map(path, p):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    scale = p["work_w"] / img.shape[1]
    g = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32)
    base = cv2.GaussianBlur(g, (0, 0), p["flat_sigma"])
    # band-pass (difference of Gaussians) tuned to pit size: suppresses fine grain / noise
    # and slow illumination; normalised by base**norm_pow (0.5 = shot-noise scaling)
    bp = cv2.GaussianBlur(g, (0, 0), p["s_small"]) - cv2.GaussianBlur(g, (0, 0), p["s_mid"])
    hp = np.abs(bp) / np.power(base + p["flat_floor"], p["norm_pow"])
    return g, cv2.GaussianBlur(hp, (0, 0), p["s_big"])


def analyze_image(path, params=None, return_maps=False):
    p = {**DEFAULTS, **(params or {})}
    g, rough = roughness_map(path, p)
    x0, x1, y0, y1 = _roi(g, p["col_frac"], p["col_shrink"], p["row_margin"])
    r = rough[y0:y1, x0:x1]
    hh, ww = r.shape
    prof = r.mean(axis=1)
    k = p["smooth_rows"]
    prof_s = np.convolve(prof, np.ones(k) / k, mode="same")
    floor = np.percentile(prof_s, p["floor_pct"]) + 1e-6
    ipk = int(np.argmax(prof_s)); peak = prof_s[ipk]
    ratio = float(peak / floor)
    level = floor + p["band_level"] * (peak - floor)
    if ratio < p["min_peak_ratio"]:
        yt = yb = -1; height = width = excess = 0.0
        mask = np.zeros_like(r, dtype=np.uint8)
    else:
        yt = ipk
        while yt > 0 and prof_s[yt - 1] > level:
            yt -= 1
        yb = ipk + 1
        while yb < hh and prof_s[yb] > level:
            yb += 1
        height = (yb - yt) / hh
        excess = float(np.sum(np.clip(prof_s[yt:yb] - floor, 0, None)) / floor / hh)
        colprof = r[yt:yb].mean(axis=0)
        width = float((colprof > level).mean())
        mask = (r > level).astype(np.uint8)
        kern = cv2.getStructuringElement(cv2.MORPH_RECT, (3, p["open_px"]))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kern)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    areas = stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.array([0])
    below = float(mask[yb + 3:].sum() / mask.size) if yb > 0 else 0.0
    res = DamageResult(float(height), width, excess, ratio,
                       float(areas.max() / mask.size), below, float(mask.mean()),
                       (x0, x1, y0, y1), (y0 + yt if yt >= 0 else -1, y0 + yb if yb >= 0 else -1))
    if return_maps:
        return res, dict(gray=g, rough=rough, mask=mask.astype(bool), profile=prof_s, floor=floor, level=level)
    return res


def result_dict(res: DamageResult) -> dict:
    d = asdict(res); d.pop("roi"); d.pop("band_rows")
    return d
