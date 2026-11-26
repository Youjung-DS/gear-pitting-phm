"""Step 2: noise estimation and denoising.

The test for a denoiser here is not "does it look smoother" but "does it keep the pits":
pits are a few pixels wide, so we track the high-frequency energy that survives.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import cv2

METHODS = ("none", "gaussian", "median", "bilateral", "nlmeans")


def denoise(img: np.ndarray, method: str = "none", **kw) -> np.ndarray:
    if method == "none":
        return img.copy()
    if method == "gaussian":
        return cv2.GaussianBlur(img, (0, 0), kw.get("sigma", 1.0))
    if method == "median":
        return cv2.medianBlur(img, kw.get("ksize", 3))
    if method == "bilateral":
        return cv2.bilateralFilter(img, kw.get("d", 5), kw.get("sigma_color", 25), kw.get("sigma_space", 5))
    if method == "nlmeans":
        return cv2.fastNlMeansDenoising(img, None, h=kw.get("h", 7), templateWindowSize=7, searchWindowSize=21)
    raise ValueError(method)


def noise_sigma(img: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Immerkaer's fast noise estimate: std of additive noise from a Laplacian-type kernel.
    Texture inflates it, so compare images with the same content rather than read it as truth."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    r = cv2.filter2D(img.astype(np.float32), -1, k)
    if mask is not None:
        r = r[mask]
    n = r.size
    return float(np.sqrt(np.pi / 2) * np.abs(r).sum() / (6 * n)) if n else np.nan


def highpass_energy(img: np.ndarray, s_small: float = 1.5, s_mid: float = 4.0,
                    mask: np.ndarray | None = None) -> float:
    """Energy at pit scale: band-pass (difference of Gaussians s_small / s_mid), so that
    single-pixel noise counts little and pit-sized structure counts fully."""
    g = img.astype(np.float32)
    bp = cv2.GaussianBlur(g, (0, 0), s_small) - cv2.GaussianBlur(g, (0, 0), s_mid)
    return float(np.mean(bp[mask] ** 2)) if mask is not None else float(np.mean(bp ** 2))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return float(10 * np.log10(255 ** 2 / mse)) if mse > 0 else np.inf


def compare_denoisers(img: np.ndarray, configs: dict, mask: np.ndarray | None = None,
                      detail_mask: np.ndarray | None = None) -> tuple[dict, pd.DataFrame]:
    """configs: {name: (method, kwargs)}. Returns the denoised images and a table with
    noise estimate, high-pass energy retained in the detail region (e.g. the pitting band),
    and PSNR against the input."""
    out, rows = {}, []
    e0 = highpass_energy(img, mask=detail_mask)
    for name, (method, kw) in configs.items():
        d = denoise(img, method, **kw)
        out[name] = d
        rows.append(dict(method=name, noise_sigma=noise_sigma(d, mask),
                         detail_retained=highpass_energy(d, mask=detail_mask) / e0,
                         psnr_vs_input=psnr(img, d)))
    return out, pd.DataFrame(rows).set_index("method")
