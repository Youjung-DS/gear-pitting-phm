"""Step 1: which images to process, and how to read them."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import cv2

from ..photos import load_photo_catalog


def image_table(exps=("A", "B", "C"), one_per_tooth=True, catalog=None) -> pd.DataFrame:
    """Images to process: valid teeth of the chosen experiments.

    one_per_tooth=True keeps one image per (exp, checkpoint, tooth): the labelled
    "Tooth NN.jpg" frame when it exists, else the first shot of the webcam burst.
    Columns: exp, checkpoint, order, tooth, variant, shot, path.
    """
    cat = load_photo_catalog() if catalog is None else catalog
    t = cat[cat.exp.isin(exps) & cat.tooth_valid].copy()
    if one_per_tooth:
        t["pref"] = t.variant.map({"all_teeth": 0, "all_teeth_2": 1, "burst": 2}).fillna(9)
        t = t[(t.variant != "burst") | (t.shot == 1)]
        t = t.sort_values(["exp", "order", "tooth", "pref"]).drop_duplicates(["exp", "order", "tooth"])
        t = t.drop(columns="pref")
    t["tooth"] = t["tooth"].astype(int)
    return t.sort_values(["exp", "order", "tooth"]).reset_index(drop=True)[
        ["exp", "checkpoint", "order", "tooth", "variant", "shot", "path"]]


def read_image(path, work_w: int | None = 640, gray: bool = True) -> np.ndarray:
    """Read an image as uint8; optionally downscale to work_w pixels wide (area interpolation)."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    if not gray:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if work_w and img.shape[1] != work_w:
        s = work_w / img.shape[1]
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


def image_info(path) -> dict:
    p = Path(path)
    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    return dict(path=p.name, width=img.shape[1], height=img.shape[0],
                channels=1 if img.ndim == 2 else img.shape[2], dtype=str(img.dtype),
                file_kb=round(p.stat().st_size / 1024, 1))
