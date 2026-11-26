"""Modelling step 1: pit-area ratio of every tooth photograph (Exp-A, B, C, F).

Rule (training-free, gearphm.vision): tooth-face mask from the frame geometry, roughness map
(band-pass at pit scale / local brightness), pixel = pit if roughness > 2.5 x the 30th percentile
of the face, opening + blobs >= 40 px. Ratio = pit pixels / face pixels.

Outputs
  processed/pit_ratio_per_image.csv    one row per image (all shots, incl. webcam bursts)
  processed/pit_ratio_per_tooth.csv    median over shots per (exp, checkpoint, tooth)
  reports/figures/modeling/t01_images.csv, t02_repeatability.csv
  reports/figures/modeling/t03_camera_views.csv
  reports/figures/modeling/fig01_pit_masks.png, fig02_tooth_ratios.png, fig03_tooth_heatmap.png,
                           fig04_camera_views.png

Usage: python scripts/10_pit_ratio_images.py [--force]
"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gearphm.config import PATHS, EXPERIMENTS, save_csv
from gearphm.plotting import apply_style, EXP_COLORS, INK2, MUTED
from gearphm.vision import load, roi, classical, viz
from gearphm import labels as L

apply_style()
OUT = PATHS["figures"] / "modeling"; OUT.mkdir(parents=True, exist_ok=True)
P_IMG, P_TOOTH = PATHS["processed"] / "pit_ratio_per_image.csv", PATHS["processed"] / "pit_ratio_per_tooth.csv"

# ----------------------------------------------------------------------------- score every image
if P_IMG.exists() and "--force" not in sys.argv:
    img = pd.read_csv(P_IMG)
else:
    table = load.image_table(tuple(EXPERIMENTS), one_per_tooth=False)
    print(f"scoring {len(table)} images ...")
    img = L.score_images(table)
    save_csv(img, P_IMG, index=False)
tooth = L.tooth_ratios(img)
save_csv(tooth, P_TOOTH, index=False)

# ----------------------------------------------------------------------------- tables
t01 = img.groupby("exp").agg(images=("path", "size"), checkpoints=("order", "nunique"),
                             teeth=("tooth", "nunique"),
                             burst_images=("variant", lambda s: int((s == "burst").sum())),
                             face_frac_median=("face_frac", "median"),
                             pit_ratio_median=("area_ratio", "median"),
                             pit_ratio_max=("area_ratio", "max")).round(3).reset_index()
save_csv(t01, OUT / "t01_images.csv", index=False); print(t01.to_string(index=False))
t02 = L.shot_repeatability(img).round(4)
save_csv(t02, OUT / "t02_repeatability.csv", index=False); print(t02.to_string(index=False))

# ----------------------------------------------------------------------------- Figure 1: example masks
pick = []
b = tooth[tooth.exp == "B"]
pick.append(("Exp-B break-in (healthy)", b[b.order == -1].nsmallest(1, "area_ratio").iloc[0]))
pick.append(("Exp-B after run 4 (median tooth)", b[b.order == 4].sort_values("area_ratio").iloc[14]))
pick.append(("Exp-B after run 7 (worst tooth)", b[b.order == 7].nlargest(1, "area_ratio").iloc[0]))
c = tooth[tooth.exp == "C"]
pick.append(("Exp-C after run 12 (worst tooth)", c[c.order == 12].nlargest(1, "area_ratio").iloc[0]))
fig, axes = plt.subplots(2, 4, figsize=(11, 4.6))
for j, (title, r) in enumerate(pick):
    ok = L.consistent_view(img)
    path = img[ok & (img.exp == r.exp) & (img.order == r.order) & (img.tooth == r.tooth)].path.iloc[0]
    im = load.read_image(path); face = roi.tooth_face_mask(im); pm, info = classical.pit_candidate_mask(im, face)
    axes[0, j].imshow(im, cmap="gray"); axes[0, j].set_title(f"{title}\ntooth {r.tooth}", loc="left", fontsize=8)
    ov = viz.overlay(viz.overlay(im, face, viz.BLUE, alpha=0.18), pm, viz.ORANGE, alpha=0.75, outline=False)
    axes[1, j].imshow(ov); axes[1, j].set_title(f"pit ratio {100 * info['area_ratio']:.1f} %", loc="left", fontsize=8)
for a in axes.ravel():
    a.set_xticks([]); a.set_yticks([]); a.grid(False)
fig.suptitle("Figure 1. Pit-area ratio per image: photo (top), tooth face in blue and pit pixels in orange (bottom)",
             x=0.01, ha="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig01_pit_masks.png"); plt.close(fig)

# ----------------------------------------------------------------------------- Figure 2: per-tooth ratios
fig, axes = plt.subplots(1, 4, figsize=(12, 3.6), sharey=True)
for ax, e in zip(axes, EXPERIMENTS):
    g = tooth[tooth.exp == e]
    orders = sorted(g.order.unique())
    data = [100 * g[g.order == o].area_ratio.values for o in orders]
    ax.boxplot(data, positions=range(len(orders)), widths=0.55, showfliers=False,
               medianprops=dict(color=INK2), boxprops=dict(color=MUTED), whiskerprops=dict(color=MUTED),
               capprops=dict(color=MUTED))
    for k, d in enumerate(data):
        ax.plot(np.full(len(d), k) + np.random.default_rng(k).uniform(-0.18, 0.18, len(d)), d, ".",
                color=EXP_COLORS[e], ms=2.5, alpha=0.5)
    ax.plot(range(len(orders)), [d.max() for d in data], "-^", color=EXP_COLORS[e], ms=4, label="max (worst tooth)")
    ax.set_xticks(range(len(orders)), ["new" if o == -2 else "BI" if o == -1 else str(o) for o in orders], fontsize=7)
    ax.set_title(f"Exp-{e}", loc="left"); ax.set_xlabel("checkpoint (BI = break-in, N = after run N)")
    for y in L.STAGE_CUTS:
        ax.axhline(100 * y, color=MUTED, lw=0.7, ls=":")
axes[0].set_ylabel("pit-area ratio per tooth (%)"); axes[0].legend(loc="upper left")
fig.suptitle("Figure 2. Pit-area ratio of the 28 teeth at every photo checkpoint (dots), box = spread, line = worst tooth",
             x=0.01, ha="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig02_tooth_ratios.png"); plt.close(fig)

# ----------------------------------------------------------------------------- Figure 3: tooth x checkpoint heatmap
fig, axes = plt.subplots(1, 4, figsize=(12, 4.2), sharey=True)
for ax, e in zip(axes, EXPERIMENTS):
    g = tooth[tooth.exp == e].pivot(index="tooth", columns="order", values="area_ratio")
    im = ax.imshow(100 * g.values, aspect="auto", cmap="Blues", vmin=0, vmax=45, origin="lower",
                   extent=(-0.5, g.shape[1] - 0.5, 0.5, 28.5))
    for k, o in enumerate(g.columns):
        t = g[o].idxmax(); ax.plot(k, t, "o", mfc="none", mec="#e34948", ms=6, mew=1.2)
    ax.set_xticks(range(g.shape[1]), ["new" if o == -2 else "BI" if o == -1 else str(o) for o in g.columns], fontsize=7)
    ax.set_title(f"Exp-{e}", loc="left"); ax.set_xlabel("checkpoint"); ax.grid(False)
axes[0].set_ylabel("tooth number")
cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.01); cb.set_label("pit-area ratio (%)")
fig.suptitle("Figure 3. Pit-area ratio per tooth and checkpoint; red circle = worst tooth (the one that sets the label)",
             x=0.01, ha="left", fontsize=10)
fig.savefig(OUT / "fig03_tooth_heatmap.png"); plt.close(fig)
# ----------------------------------------------------------------------------- Table 3 / Figure 4: camera views in Exp-C
cv = img[(img.exp == "C") & (img.variant != "burst")].copy()
cv["view"] = np.where(L.consistent_view(cv), "original view", "new close-up view")
t03 = cv.groupby(["order", "view"]).area_ratio.agg(["median", "max"]).unstack("view").round(3)
t03.columns = [f"{v} {s}" for s, v in t03.columns]
save_csv(t03.reset_index(), OUT / "t03_camera_views.csv", index=False); print(t03.to_string())
fig = plt.figure(figsize=(12, 3.4)); gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.5])
for k, (o, v, ttl) in enumerate([(4, "all_teeth", "run 4: original view"), (5, "all_teeth_2", "run 5 'All Teeth 2': original"),
                                 (5, "all_teeth", "run 5 'All Teeth': new view")]):
    pth = cv[(cv.order == o) & (cv.variant == v) & (cv.tooth == 10)].path.iloc[0]
    a = fig.add_subplot(gs[k]); a.imshow(load.read_image(pth, gray=False)); a.set_title(f"tooth 10, {ttl}", loc="left", fontsize=7.5)
    a.set_xticks([]); a.set_yticks([]); a.grid(False)
a = fig.add_subplot(gs[3])
for v, st in [("original view", dict(color=EXP_COLORS["C"], marker="o")), ("new close-up view", dict(color=MUTED, marker="s", ls="--"))]:
    g = cv[cv.view == v].groupby(["order", "tooth"]).area_ratio.median().groupby("order").max()
    g = g[g.index >= 1]; a.plot(g.index, 100 * g.values, label=v, **st)
a.axvline(4.5, color=MUTED, lw=0.8, ls=":"); a.text(4.6, 40, "camera change", fontsize=7, color=INK2)
a.set_xlabel("checkpoint (after run N)"); a.set_ylabel("worst-tooth pit ratio (%)"); a.legend(loc="upper left")
fig.suptitle("Figure 4. Exp-C camera change: from run 5 two views exist; only the original view is used for the label",
             x=0.01, ha="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig04_camera_views.png"); plt.close(fig)
print("written to", OUT)
