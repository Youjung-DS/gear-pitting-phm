"""Overlays and grids for the image-pipeline notebooks."""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
import cv2

ORANGE = (235, 104, 52); BLUE = (42, 120, 214); GREEN = (27, 175, 122)


def to_rgb(img: np.ndarray) -> np.ndarray:
    return np.repeat(img[..., None], 3, axis=2) if img.ndim == 2 else img


def overlay(img: np.ndarray, mask: np.ndarray, color=ORANGE, alpha: float = 0.45,
            outline: bool = True) -> np.ndarray:
    rgb = to_rgb(img).astype(np.float32).copy()
    col = np.array(color, dtype=np.float32)
    rgb[mask] = (1 - alpha) * rgb[mask] + alpha * col
    out = rgb.astype(np.uint8)
    if outline:
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, tuple(int(c) for c in color), 1)
    return out


def grid(images: dict | list, titles=None, ncol: int = 4, size: float = 3.2, cmap="gray",
         title_size: int = 9, figure_title: str | None = None):
    """Show a dict {title: image} or a list of images in a grid; returns the figure.
    figure_title goes above the grid (use it for 'Figure N. ...')."""
    if isinstance(images, dict):
        titles, images = list(images.keys()), list(images.values())
    n = len(images); nrow = int(np.ceil(n / ncol))
    h, w = images[0].shape[:2]
    fig, axes = plt.subplots(nrow, ncol, figsize=(size * ncol, size * nrow * h / w + 0.45 * nrow + (0.5 if figure_title else 0)), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, im, t in zip(axes.flat, images, titles or [""] * n):
        ax.imshow(im, cmap=cmap if im.ndim == 2 else None, vmin=0 if im.ndim == 2 else None, vmax=255 if im.ndim == 2 else None)
        ax.set_title(t, fontsize=title_size, loc="left")
    if figure_title:
        fig.suptitle(figure_title, fontsize=12, x=0.01, ha="left", y=0.995)
    fig.tight_layout()
    return fig


def crop(img: np.ndarray, box: tuple) -> np.ndarray:
    x0, x1, y0, y1 = box
    return img[y0:y1, x0:x1]


def hist(images: dict, mask: np.ndarray | None = None):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for n, im in images.items():
        v = im[mask] if mask is not None else im.ravel()
        ax.hist(v, bins=64, range=(0, 255), histtype="step", lw=1.2, label=n)
    ax.set_xlabel("grey level"); ax.set_ylabel("pixels"); ax.legend(fontsize=8)
    return fig
