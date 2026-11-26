"""Quick visual tools for the tooth photographs (montages for inspection)."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from .config import PATHS
from .photos import load_photo_catalog


def _thumb(path, size):
    im = Image.open(path).convert("RGB")
    im.thumbnail(size)
    return im


def tooth_montage(exp, tooth, variant="all_teeth", thumb=(480, 270), cat=None, out=None):
    """One tooth across every checkpoint of an experiment (left to right = time)."""
    cat = load_photo_catalog() if cat is None else cat
    sel = cat[(cat.exp == exp) & (cat.tooth == tooth) & (cat.variant == variant) & (cat.shot == 0)]
    if sel.empty:   # teeth 1-4 in early runs only exist as bursts
        sel = cat[(cat.exp == exp) & (cat.tooth == tooth) & (cat.variant == "burst") & (cat.shot == 1)]
    sel = sel.sort_values("order")
    n = len(sel)
    ncol = min(n, 7)
    nrow = int(np.ceil(n / ncol))
    W, H = thumb[0], thumb[1] + 22
    canvas = Image.new("RGB", (ncol * W, nrow * H), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (_, r) in enumerate(sel.iterrows()):
        im = _thumb(r.path, thumb)
        x, y = (i % ncol) * W, (i // ncol) * H
        canvas.paste(im, (x, y + 22))
        draw.text((x + 4, y + 4), f"Exp-{exp} T{tooth:02d}  {r.checkpoint}", fill="black")
    out = Path(out or PATHS["figures"] / f"montage_Exp-{exp}_tooth{tooth:02d}.jpg")
    canvas.save(out, quality=85)
    return out


def checkpoint_montage(exp, checkpoint_order, variant="all_teeth", thumb=(320, 180), cat=None, out=None):
    """All 28 teeth at one checkpoint (4 rows x 7)."""
    cat = load_photo_catalog() if cat is None else cat
    sel = cat[(cat.exp == exp) & (cat.order == checkpoint_order) & cat.tooth_valid & (cat.shot <= 1)]
    sel = sel[sel.variant.isin([variant, "burst"])].sort_values(["tooth", "variant"]).drop_duplicates("tooth")
    W, H = thumb[0], thumb[1] + 18
    canvas = Image.new("RGB", (7 * W, 4 * H), "white")
    draw = ImageDraw.Draw(canvas)
    for _, r in sel.iterrows():
        i = int(r.tooth) - 1
        x, y = (i % 7) * W, (i // 7) * H
        canvas.paste(_thumb(r.path, thumb), (x, y + 18))
        draw.text((x + 4, y + 2), f"T{int(r.tooth):02d} {r.checkpoint}", fill="black")
    out = Path(out or PATHS["figures"] / f"montage_Exp-{exp}_cp{checkpoint_order:+d}.jpg")
    canvas.save(out, quality=85)
    return out
