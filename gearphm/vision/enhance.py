"""Step 3: grey-scale enhancement options and how to compare them."""
from __future__ import annotations
import numpy as np
import pandas as pd
import cv2


def hist_equalize(img: np.ndarray) -> np.ndarray:
    """Global histogram equalisation (whole frame)."""
    return cv2.equalizeHist(img)


def clahe(img: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    """Contrast-limited adaptive histogram equalisation."""
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(img)


def flatten_illumination(img: np.ndarray, sigma: float = 25, floor: float = 30.0) -> np.ndarray:
    """Divide by a heavily blurred copy to remove the lamp gradient; rescaled to the input mean."""
    g = img.astype(np.float32)
    base = cv2.GaussianBlur(g, (0, 0), sigma)
    flat = g / (base + floor)
    flat = flat * (g.mean() / flat.mean())
    return np.clip(flat, 0, 255).astype(np.uint8)


ENHANCERS = {
    "original": lambda im: im,
    "global_hist_eq": hist_equalize,
    "clahe": clahe,
    "flatten": flatten_illumination,
    "flatten+clahe": lambda im: clahe(flatten_illumination(im)),
}


def apply_enhancers(img: np.ndarray, names=None) -> dict:
    names = names or list(ENHANCERS)
    return {n: ENHANCERS[n](img) for n in names}


def enhancement_stats(images: dict, mask: np.ndarray | None = None,
                      band_mask: np.ndarray | None = None) -> pd.DataFrame:
    """Per enhanced image: mean / std inside the face mask, and the contrast of the band
    region against the rest of the face (|mean_band - mean_rest| / std_face)."""
    rows = []
    for n, im in images.items():
        g = im.astype(np.float32)
        face = g[mask] if mask is not None else g.ravel()
        row = dict(method=n, mean=face.mean(), std=face.std())
        if band_mask is not None and mask is not None:
            inb = g[band_mask & mask]; outb = g[mask & ~band_mask]
            row["band_contrast"] = abs(inb.mean() - outb.mean()) / (face.std() + 1e-6)
        rows.append(row)
    return pd.DataFrame(rows).set_index("method")
