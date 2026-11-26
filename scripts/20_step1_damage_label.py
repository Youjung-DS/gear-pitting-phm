"""Step 1: gear-tooth damage quantification and the label of every run.

  1. pit-area ratio of every tooth photograph (original -> region of interest -> pitting found -> ratio);
     the region of interest is one tooth-face box per inspection, the same for all 28 teeth
  2. per run: the tooth with the highest ratio; label = running maximum of that value (0-1 scale)
  3. stage: healthy / pit / spall from the thresholds; the last run of every experiment is spall
     (each experiment is a run-to-failure test stopped at the first spalled tooth)

Outputs
  processed/pit_ratio_per_image.csv, pit_ratio_per_tooth.csv, run_labels.csv
  reports/figures/analysis/s1_t1_images.csv, s1_t2_run_labels.csv, s1_t3_roi_effect.csv
  reports/figures/analysis/s1_fig1_quantification.png   original / ROI / roughness / pitting + ratio
                           s1_fig2_last_run.png          worst tooth of the last run, all experiments
                           s1_fig3_heatmap.png           pit ratio per tooth and checkpoint
                           s1_fig4_labels.png            label and stage per run

Usage: python scripts/20_step1_damage_label.py [--force]     (--force re-scores all 2,084 images, ~40 s)
"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from gearphm.config import PATHS, EXPERIMENTS, save_csv
from gearphm.features import load_minute_table
from gearphm.plotting import apply_style, EXP_COLORS, INK, INK2, MUTED
from gearphm.vision import load, roi, classical, viz
from gearphm import labels as L

apply_style()
OUT = PATHS["figures"] / "analysis"; OUT.mkdir(parents=True, exist_ok=True)
P_IMG = PATHS["processed"] / "pit_ratio_per_image.csv"

# ----------------------------------------------------------------------------- 1. pit ratio of every image
if P_IMG.exists() and "--force" not in sys.argv and "box_y0" in pd.read_csv(P_IMG, nrows=1).columns:
    img = pd.read_csv(P_IMG)
else:
    table = load.image_table(tuple(EXPERIMENTS), one_per_tooth=False)
    print(f"scoring {len(table)} images ...")
    img = L.score_images(table); save_csv(img, P_IMG, index=False)
tooth = L.tooth_ratios(img)
save_csv(tooth, PATHS["processed"] / "pit_ratio_per_tooth.csv", index=False)

# ----------------------------------------------------------------------------- 2-3. label and stage per run
lab = L.run_labels(tooth, last_run_is_spall=True)
hours = load_minute_table().groupby(["exp", "run"]).op_hours_nominal.max().rename("hours").reset_index()
dup = (hours.exp == "A") & (hours.run == 2)                 # Exp-A run 2: sensor files are a copy of run 1
lab = lab.merge(hours[~dup], on=["exp", "run"], how="left")
lab["sensor_data"] = lab.hours.notna()
save_csv(lab, PATHS["processed"] / "run_labels.csv", index=False)

ok = L.consistent_view(img)
t1 = img.groupby("exp").agg(images=("path", "size"), checkpoints=("order", "nunique"), teeth=("tooth", "nunique")).reset_index()
t1["images used for the label"] = img[ok].groupby("exp").size().values
t1 = t1.merge(L.shot_repeatability(img)[["exp", "within_tooth_sd", "between_tooth_sd"]], on="exp", how="left")
t1["shot-to-shot SD"] = t1.pop("within_tooth_sd").round(4)
t1["tooth-to-tooth SD"] = t1.pop("between_tooth_sd").round(4)
save_csv(t1, OUT / "s1_t1_images.csv", index=False); print(t1.to_string(index=False))

t2 = pd.DataFrame({"exp": lab.exp, "run": lab.run, "hours": lab.hours.round(1), "worst tooth": "T" + lab.worst_tooth.astype(str),
                   "worst-tooth ratio": lab.area_max.round(4), "2nd tooth": lab.area_2nd.round(4),
                   "mean over 28 teeth": lab.area_mean.round(4), "label": lab.label.round(4),
                   "stage": lab.stage, "stage basis": lab.stage_basis,
                   "sensor data": np.where(lab.sensor_data, "yes", "no (lost)")})
save_csv(t2, OUT / "s1_t2_run_labels.csv", index=False); print(t2.to_string(index=False))

# effect of the consistent face box: label with the box found on each photo separately
old = L.run_labels(L.tooth_ratios(img.assign(area_ratio=img.area_ratio_photo_roi)))
t3 = lab[["exp", "run"]].assign(**{"label, one box per inspection": lab.label.round(4),
                                  "label, box per photo": old.label.round(4).values})
t3["difference"] = (lab.label.values - old.label.values).round(4)
save_csv(t3, OUT / "s1_t3_roi_effect.csv", index=False)
rp = L.shot_repeatability(img.assign(area_ratio=img.area_ratio_photo_roi))
print("largest label change from the consistent box: %.3f; shot-to-shot SD per photo box:" % t3["difference"].abs().max(),
      rp.within_tooth_sd.round(4).tolist())


def photo(exp, order, tooth_no):
    r = img[ok & (img.exp == exp) & (img.order == order) & (img.tooth == tooth_no)]
    r = r[r.variant != "burst"] if (r.variant != "burst").any() else r
    return r.iloc[0]


def quantify(row):
    grey = load.read_image(row.path); colour = load.read_image(row.path, gray=False)
    face = L.face_mask_of(row, grey.shape)                     # the inspection's face box
    st = classical.roughness_steps(grey, face)
    ratio = st["mask"].sum() / max(face.sum(), 1)
    return colour, grey, face, st, ratio


def clean(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


# ----------------------------------------------------------------------------- Figure 1: quantification, stage by stage
cases = [("healthy: new gear", "B", -2, 10), ("pitting: after run 3", "B", 3, 10), ("spall: after run 7 (last run)", "B", 7, 14)]
heads = ["(a) original photograph", "(b) region of interest: tooth face", "(c) roughness map inside the face",
         "(d) pitting found"]
fig, axes = plt.subplots(3, 4, figsize=(12.4, 6.4))
for i, (name, e, o, t) in enumerate(cases):
    colour, grey, face, st, ratio = quantify(photo(e, o, t))
    axes[i, 0].imshow(colour)
    axes[i, 1].imshow(viz.overlay(grey, face, viz.BLUE, alpha=0.35))
    axes[i, 2].imshow(np.where(face, st["rough"], np.nan), cmap="magma", vmin=0, vmax=np.nanpercentile(st["rough"][face], 99.5))
    axes[i, 2].set_facecolor("#111111")
    axes[i, 3].imshow(viz.overlay(viz.overlay(grey, face, viz.BLUE, alpha=0.15), st["mask"], viz.ORANGE, alpha=0.75, outline=False))
    axes[i, 0].set_ylabel(f"{name}\nExp-{e}, tooth {t}", fontsize=8.5, color=INK)
    axes[i, 1].set_title(f"same box for all teeth of the inspection ({100 * face.mean():.0f} % of frame)", loc="left", fontsize=8, color=INK2)
    axes[i, 2].set_title(f"threshold = 2.5 x sound-metal level ({st['threshold']:.2f})", loc="left", fontsize=8, color=INK2)
    axes[i, 3].set_title(f"pit ratio = pit / face = {ratio:.3f}", loc="left", fontsize=9, color=INK, fontweight="bold")
for j, h in enumerate(heads):
    axes[0, j].text(0, 1.17, h, transform=axes[0, j].transAxes, fontsize=9.5, fontweight="bold", color=INK)
for a in axes.ravel():
    clean(a)
fig.suptitle("Figure 1. Damage quantification of one tooth photograph: original, region of interest, pitting found, pit ratio",
             x=0.01, ha="left", fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(OUT / "s1_fig1_quantification.png"); plt.close(fig)

# ----------------------------------------------------------------------------- Figure 2: last run of every experiment
fig, axes = plt.subplots(3, 4, figsize=(12.4, 6.2))
for j, e in enumerate(EXPERIMENTS):
    r = lab[lab.exp == e].iloc[-1]
    colour, grey, face, st, ratio = quantify(photo(e, r.run, r.worst_tooth))
    axes[0, j].imshow(colour); axes[1, j].imshow(viz.overlay(grey, face, viz.BLUE, alpha=0.35))
    axes[2, j].imshow(viz.overlay(viz.overlay(grey, face, viz.BLUE, alpha=0.15), st["mask"], viz.ORANGE, alpha=0.75, outline=False))
    axes[0, j].set_title(f"Exp-{e}, after run {r.run} (last), tooth {r.worst_tooth}", loc="left", fontsize=9, color=INK)
    axes[2, j].set_title(f"pit ratio {r.area_max:.3f}  ->  stage: spall", loc="left", fontsize=9, color=INK, fontweight="bold")
for i, h in enumerate(["original", "region of interest", "pitting found"]):
    axes[i, 0].set_ylabel(h, fontsize=9, color=INK)
for a in axes.ravel():
    clean(a)
fig.suptitle("Figure 2. Worst tooth after the last run of each experiment: every experiment ends with a spalled tooth",
             x=0.01, ha="left", fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(OUT / "s1_fig2_last_run.png"); plt.close(fig)

# ----------------------------------------------------------------------------- Figure 3: tooth x checkpoint heatmap
fig, axes = plt.subplots(1, 4, figsize=(12, 4.2), sharey=True)
for ax, e in zip(axes, EXPERIMENTS):
    g = tooth[tooth.exp == e].pivot(index="tooth", columns="order", values="area_ratio")
    im = ax.imshow(g.values, aspect="auto", cmap="Blues", vmin=0, vmax=0.45, origin="lower",
                   extent=(-0.5, g.shape[1] - 0.5, 0.5, 28.5))
    for k, o in enumerate(g.columns):
        ax.plot(k, g[o].idxmax(), "o", mfc="none", mec="#e34948", ms=6, mew=1.2)
    ax.set_xticks(range(g.shape[1]), ["new" if o == -2 else "BI" if o == -1 else str(o) for o in g.columns], fontsize=7)
    ax.set_title(f"Exp-{e}", loc="left"); ax.set_xlabel("checkpoint (BI = break-in, N = after run N)", fontsize=8); ax.grid(False)
axes[0].set_ylabel("tooth number")
cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.01); cb.set_label("pit-area ratio (0-1)")
fig.suptitle("Figure 3. Pit-area ratio per tooth and checkpoint; red circle = worst tooth (the one that sets the label)",
             x=0.01, ha="left", fontsize=10)
fig.savefig(OUT / "s1_fig3_heatmap.png"); plt.close(fig)

# ----------------------------------------------------------------------------- Figure 4: label and stage per run
MK = {"healthy": dict(marker="o", mfc="white"), "pit": dict(marker="o"), "spall": dict(marker="*", ms=13)}
fig, axes = plt.subplots(1, 4, figsize=(12, 3.6), sharey=True)
for ax, e in zip(axes, EXPERIMENTS):
    g = lab[lab.exp == e]; c = EXP_COLORS[e]
    ax.plot(g.run, g.area_mean, "-", color=c, alpha=0.4, lw=1)
    ax.plot(g.run, g.area_max, "x", color=MUTED, ms=4, mew=0.9)
    ax.plot(g.run, g.label, "-", color=c, lw=1.6)
    for _, r in g.iterrows():
        ax.plot(r.run, r.label, ls="", color=c, mec=c, **{"ms": 6, **MK[r.stage]})
        ax.text(r.run, r.label + 0.022, f"T{r.worst_tooth}", fontsize=6, color=INK2, ha="center")
    for r in g[~g.sensor_data].run:
        ax.axvspan(r - 0.4, r + 0.4, color=MUTED, alpha=0.15, lw=0); ax.text(r, 0.04, "no sensor\ndata", fontsize=6, color=INK2, ha="center")
    for y in L.STAGE_CUTS:
        ax.axhline(y, color=MUTED, lw=0.7, ls=":")
    ax.set_title(f"Exp-{e}", loc="left"); ax.set_xlabel("run"); ax.set_xticks(g.run); ax.set_ylim(0, 0.56)
axes[0].set_ylabel("pit-area ratio (0-1)")
axes[0].text(0.62, 0.178, "pit 0.17", fontsize=6.5, color=INK2); axes[0].text(0.62, 0.338, "spall 0.33", fontsize=6.5, color=INK2)
h = [Line2D([], [], color=INK, lw=1.6, label="label = running max of the worst tooth"),
     Line2D([], [], color=MUTED, marker="x", ls="", label="worst tooth, raw"),
     Line2D([], [], color=INK, alpha=0.4, lw=1, label="mean over 28 teeth"),
     Line2D([], [], color=INK, marker="o", mfc="white", ls="", label="healthy"),
     Line2D([], [], color=INK, marker="o", ls="", label="pit"),
     Line2D([], [], color=INK, marker="*", ms=11, ls="", label="spall (threshold, or last run)")]
fig.legend(handles=h, loc="lower center", ncol=6, fontsize=7.5, bbox_to_anchor=(0.5, -0.04))
fig.suptitle("Figure 4. Label of every run (T = tooth that sets it) and its stage; the last run of each experiment is spall",
             x=0.01, ha="left", fontsize=10)
fig.tight_layout(rect=(0, 0.04, 1, 0.97)); fig.savefig(OUT / "s1_fig4_labels.png"); plt.close(fig)
print("written to", OUT)
