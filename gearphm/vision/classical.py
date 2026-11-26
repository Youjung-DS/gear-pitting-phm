"""Step 5a: training-free pit candidate mask inside the face mask, and its area ratio.

This is the baseline the learned model has to beat, and the source of pre-annotations.
It reuses the roughness map of gearphm.damage_image (band-pass tuned to pit size,
normalised by local brightness) but decides the threshold from the face only.
"""
from __future__ import annotations
import numpy as np
import cv2

from ..damage_image import DEFAULTS, roughness_map


def roughness_steps(img: np.ndarray, face: np.ndarray, k: float = 2.5, floor_pct: float = 30,
                    open_px: int = 3, min_blob_px: int = 40, params: dict | None = None) -> dict:
    """Every intermediate product of the classical pit rule (for plots and checks).

    bandpass   difference of Gaussians (sigma s_small - s_mid): keeps pit-sized structure
    base       heavily blurred image (local brightness)
    rough      |bandpass| / sqrt(base + floor), smoothed: the roughness map
    floor      floor_pct-th percentile of rough inside the face (roughness of sound metal)
    threshold  k * floor
    raw        rough > threshold inside the face
    opened     raw after a open_px x open_px morphological opening
    mask       opened without connected blobs smaller than min_blob_px
    """
    p = {**DEFAULTS, **(params or {}), "work_w": img.shape[1]}
    g = img.astype(np.float32)
    base = cv2.GaussianBlur(g, (0, 0), p["flat_sigma"])
    bp = cv2.GaussianBlur(g, (0, 0), p["s_small"]) - cv2.GaussianBlur(g, (0, 0), p["s_mid"])
    rough = cv2.GaussianBlur(np.abs(bp) / np.power(base + p["flat_floor"], p["norm_pow"]), (0, 0), p["s_big"])
    out = dict(bandpass=bp, base=base, rough=rough)
    r_face = rough[face]
    if r_face.size == 0:
        z = np.zeros_like(face)
        return {**out, "floor": np.nan, "threshold": np.nan, "raw": z, "opened": z, "mask": z, "blob_areas": []}
    floor = float(np.percentile(r_face, floor_pct)); thr = k * floor
    raw = ((rough > thr) & face).astype(np.uint8)
    opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((open_px, open_px), np.uint8)) if open_px > 1 else raw
    n, lab, stats, _ = cv2.connectedComponentsWithStats(opened, 8)
    keep = np.zeros_like(opened); areas = []
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        if a >= min_blob_px:
            keep[lab == i] = 1; areas.append(int(a))
    return {**out, "floor": floor, "threshold": float(thr), "raw": raw.astype(bool),
            "opened": opened.astype(bool), "mask": keep.astype(bool), "blob_areas": areas}


def pit_candidate_mask(img: np.ndarray, face: np.ndarray, k: float = 2.5, floor_pct: float = 30,
                       open_px: int = 3, min_blob_px: int = 40, params: dict | None = None) -> tuple:
    """Rough pixels inside the face: roughness > k * (floor_pct-th percentile of face roughness).
    Returns (mask, info) with info = area ratio, blob count, largest blob ratio, threshold."""
    s = roughness_steps(img, face, k, floor_pct, open_px, min_blob_px, params)
    face_px = face.sum()
    if face_px == 0:
        return s["mask"], dict(area_ratio=np.nan, n_blobs=0, largest_ratio=np.nan, threshold=np.nan)
    areas = s["blob_areas"]
    info = dict(area_ratio=float(s["mask"].sum() / face_px), n_blobs=len(areas),
                largest_ratio=float(max(areas) / face_px) if areas else 0.0, threshold=s["threshold"])
    return s["mask"], info
