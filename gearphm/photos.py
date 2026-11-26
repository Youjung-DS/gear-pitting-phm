"""Catalog of the tooth-surface photographs.

Folder conventions differ between experiments, so the catalog normalises them:

    photos/EXP-A/Exp-A_Photos_Run-1/Run 1/All Teeth/Tooth 05.jpg     -> variant "all_teeth"
    photos/EXP-A/Exp-A_Photos_Run-1/Run 1/Tooth 1/WIN_2024...jpg      -> variant "burst" (webcam burst, ~10 shots)
    photos/EXP-C/Exp-C_Photos_Run-7/Run 7/All Teeth 2/Tooth 05.jpg    -> variant "all_teeth_2" (second pass)
    photos/EXP-C/Exp-C_Photos_Run-5/Run 5/WIN_2024...jpg              -> variant "loose" (tooth unknown)
    photos/EXP-F/Exp-F_Photos_Run-8/Run 8/Tooth 01.jpg                -> variant "all_teeth"

Checkpoint order: "0 Hours - Test Start" / "Pre Run" = -2, "Break In" = -1, "Run N" = N.
The relative order of Exp-F "Pre Run" vs "Break In" is an assumption to be
verified with the image damage metric.
"""
from __future__ import annotations
import re
from pathlib import Path
import pandas as pd

from .config import PATHS, N_TEETH

_TOOTH_RE = re.compile(r"Tooth\s*0*(\d+)(?:-(\d+))?", re.I)
_WIN_RE = re.compile(r"WIN_(\d{4})(\d{2})(\d{2})_(\d{2})_(\d{2})_(\d{2})")


def checkpoint_order(name):
    n = name.lower()
    if "test start" in n or "pre run" in n or "pre-run" in n:
        return -2
    if "break" in n:
        return -1
    m = re.search(r"run\s*(\d+)", n)
    return int(m.group(1)) if m else -99


def build_photo_catalog(root=None):
    root = Path(root or PATHS["raw_photos"])
    rows = []
    for exp_dir in sorted(root.glob("EXP-*")):
        exp = exp_dir.name.split("-")[1]
        for zip_dir in sorted(exp_dir.iterdir()):
            if not zip_dir.is_dir():
                continue
            inner = [d for d in zip_dir.iterdir() if d.is_dir()]
            cp_dir = inner[0] if len(inner) == 1 else zip_dir      # e.g. ".../Run 1"
            cp_name = cp_dir.name
            order = checkpoint_order(cp_name)
            for p in cp_dir.rglob("*.jpg"):
                rel = p.relative_to(cp_dir).parts
                sub = rel[0] if len(rel) > 1 else ""
                tooth, shot, variant = None, 0, "all_teeth"
                m = _TOOTH_RE.search(p.stem)
                if sub.lower().startswith("all teeth"):
                    variant = "all_teeth" if sub.strip().lower() == "all teeth" else "all_teeth_2"
                elif sub.lower().startswith("tooth"):
                    variant = "burst"
                    tooth = int(_TOOTH_RE.search(sub).group(1))
                elif sub == "" and p.name.startswith("WIN_"):
                    variant = "loose"
                if m and tooth is None:
                    tooth = int(m.group(1))
                    shot = int(m.group(2) or 0)
                wm = _WIN_RE.search(p.name)
                ts = (pd.Timestamp(f"{wm.group(1)}-{wm.group(2)}-{wm.group(3)} "
                                   f"{wm.group(4)}:{wm.group(5)}:{wm.group(6)}") if wm else pd.NaT)
                rows.append(dict(exp=exp, checkpoint=cp_name, order=order, variant=variant,
                                 tooth=tooth, shot=shot, shot_time=ts, path=str(p),
                                 zip_name=zip_dir.name))
    cat = pd.DataFrame(rows)
    cat["tooth"] = cat["tooth"].astype("Int64")
    cat["tooth_valid"] = cat["tooth"].between(1, N_TEETH).fillna(False).astype(bool)
    cat = cat.sort_values(["exp", "order", "variant", "tooth", "shot_time", "path"]).reset_index(drop=True)
    is_b = cat["variant"] == "burst"
    cat.loc[is_b, "shot"] = cat[is_b].groupby(["exp", "order", "tooth"]).cumcount() + 1
    return cat


def photo_inventory(cat=None) -> pd.DataFrame:
    """Photos per experiment and checkpoint: single frames, 10-shot bursts, second pass,
    unlabelled frames, total, and how many distinct teeth (1-28) are covered."""
    cat = load_photo_catalog() if cat is None else cat
    inv = cat.pivot_table(index=["exp", "order", "checkpoint"], columns="variant", values="path",
                          aggfunc="count", fill_value=0)
    for c in ("all_teeth", "burst", "all_teeth_2", "loose"):
        if c not in inv: inv[c] = 0
    inv = inv[["all_teeth", "burst", "all_teeth_2", "loose"]]
    inv.columns = ["single frames", "burst shots", "second pass", "unlabelled"]
    inv["photos"] = inv.sum(axis=1)
    inv["teeth covered"] = cat[cat.tooth_valid].groupby(["exp", "order", "checkpoint"])["tooth"].nunique()
    return inv.reset_index()


def load_photo_catalog(rebuild=False):
    out = PATHS["processed"] / "photo_catalog.parquet"
    if out.exists() and not rebuild:
        return pd.read_parquet(out)
    cat = build_photo_catalog()
    cat.to_parquet(out, index=False)
    return cat
