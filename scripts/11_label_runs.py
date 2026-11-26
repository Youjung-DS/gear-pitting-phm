"""Modelling step 2: worst-tooth label per run, attached to the condition-indicator data.

label(run N) = running max over checkpoints <= N of  max over 28 teeth of the pit-area ratio
               measured after run N (original camera view only, median over repeated shots).

Outputs
  processed/run_labels.csv          one row per photo checkpoint after a run
  processed/labelled_runs.parquet   run-level CI medians + label (one row per run with sensor data)
  processed/labelled_minutes.parquet  every minute of CI data with label_end and label_interp
  reports/figures/modeling/t04_run_labels.csv, t05_labelled_data.csv
  reports/figures/modeling/fig05_run_labels.png, fig06_labelled_minutes.png

Usage: python scripts/11_label_runs.py   (needs step 1 and processed/minute_features.parquet)
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gearphm.config import PATHS, EXPERIMENTS, KNOWN_ISSUES, save_csv
from gearphm.features import load_minute_table
from gearphm.plotting import apply_style, EXP_COLORS, INK2, MUTED, INK
from gearphm import labels as L, models as M

apply_style()
OUT = PATHS["figures"] / "modeling"; OUT.mkdir(parents=True, exist_ok=True)

tooth = pd.read_csv(PATHS["processed"] / "pit_ratio_per_tooth.csv")
lab = L.run_labels(tooth)
save_csv(lab, PATHS["processed"] / "run_labels.csv", index=False)

# ----------------------------------------------------------------------------- label the CI data
minutes = M.add_oil(load_minute_table())
dup = [(e, r) for (e, r), txt in KNOWN_ISSUES.items() if "byte-level copy" in txt]
for e, r in dup:                                    # Exp-A run 2: sensor files are a copy of run 1
    minutes = minutes[~((minutes.exp == e) & (minutes.run == r))]
lm = L.label_minutes(minutes, lab)
lm.to_parquet(PATHS["processed"] / "labelled_minutes.parquet", index=False)

runs = M.clean_star(M.run_features(minutes))
lr = runs.merge(lab[["exp", "run", "area_max", "worst_tooth", "area_mean", "label", "label_mean", "stage"]],
                on=["exp", "run"], how="inner")
lr["label_pct"], lr["label_mean_pct"] = 100 * lr.label, 100 * lr.label_mean
lr.to_parquet(PATHS["processed"] / "labelled_runs.parquet", index=False)

# ----------------------------------------------------------------------------- tables
old = pd.read_parquet(PATHS["processed"] / "training_table_runs.parquet")[["exp", "run", "label_area_max"]]
t04 = lab.merge(lr[["exp", "run", "hours", "n_min", "window"]], on=["exp", "run"], how="left") \
         .merge(old, on=["exp", "run"], how="left")
t04 = t04.assign(**{"worst tooth max (%)": 100 * t04.area_max, "2nd tooth (%)": 100 * t04.area_2nd,
                    "mean over teeth (%)": 100 * t04.area_mean, "label (%)": 100 * t04.label,
                    "previous label, single frame (%)": 100 * t04.label_area_max,
                    "sensor data": np.where(t04.hours.notna(), "yes", "no (lost)")})
t04 = t04[["exp", "run", "hours", "worst_tooth", "worst tooth max (%)", "2nd tooth (%)", "mean over teeth (%)",
           "label (%)", "stage", "previous label, single frame (%)", "sensor data", "n_min", "window"]]
save_csv(t04.round(2), OUT / "t04_run_labels.csv", index=False); print(t04.round(1).to_string(index=False))

t05 = pd.DataFrame([{"experiment": e, "runs labelled": (lr.exp == e).sum(),
                     "minutes labelled": (lm.exp == e).sum(), "steady minutes": int(lm[lm.exp == e].steady.sum()),
                     "label first run (%)": round(100 * lab[lab.exp == e].label.iloc[0], 1),
                     "label last run (%)": round(100 * lab[lab.exp == e].label.iloc[-1], 1),
                     "final stage": lab[lab.exp == e].stage.iloc[-1]} for e in EXPERIMENTS])
save_csv(t05, OUT / "t05_labelled_data.csv", index=False); print(t05.to_string(index=False))

# ----------------------------------------------------------------------------- Figure 5: labels per run
fig, axes = plt.subplots(1, 4, figsize=(12, 3.5), sharey=True)
for ax, e in zip(axes, EXPERIMENTS):
    g = lab[lab.exp == e]; c = EXP_COLORS[e]
    ax.plot(g.run, 100 * g.area_mean, "-", color=c, alpha=0.45, lw=1, label="mean over teeth")
    ax.plot(g.run, 100 * g.area_max, "o", mfc="none", mec=c, ms=6, label="worst tooth (raw)")
    ax.plot(g.run, 100 * g.label, "-o", color=c, ms=3.5, label="label (running max)")
    for r, t, v in zip(g.run, g.worst_tooth, g.area_max):
        ax.text(r, 100 * v + 1.2, f"T{t}", fontsize=6, color=INK2, ha="center")
    nosens = g[~g.run.isin(lr[lr.exp == e].run)]
    for r in nosens.run:
        ax.axvspan(r - 0.4, r + 0.4, color=MUTED, alpha=0.18, lw=0)
        ax.text(r, 3, "no sensor\ndata", fontsize=6, color=INK2, ha="center")
    for y in L.STAGE_CUTS:
        ax.axhline(100 * y, color=MUTED, lw=0.7, ls=":")
    ax.set_title(f"Exp-{e}", loc="left"); ax.set_xlabel("run"); ax.set_xticks(g.run)
    ax.set_ylim(0, 55)
axes[0].set_ylabel("pit-area ratio (%)"); axes[0].legend(loc="upper left", fontsize=7)
axes[0].text(0.6, 100 * L.STAGE_CUTS[0] + 0.8, "pit 17 %", fontsize=6.5, color=INK2)
axes[0].text(0.6, 100 * L.STAGE_CUTS[1] + 0.8, "spall 33 %", fontsize=6.5, color=INK2)
fig.suptitle("Figure 5. Label per run = worst tooth after the run, made non-decreasing (T = tooth number)",
             x=0.01, ha="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig05_run_labels.png"); plt.close(fig)

# ----------------------------------------------------------------------------- Figure 6: labelled minutes
fig, axes = plt.subplots(2, 4, figsize=(12, 4.8), sharex="col", gridspec_kw=dict(height_ratios=[1, 1.2]))
ci = "FLEET_WTMADE"
for j, e in enumerate(EXPERIMENTS):
    g = lm[lm.exp == e].sort_values("op_hours_nominal"); s = g[g.steady]
    a0, a1 = axes[0, j], axes[1, j]
    a0.step(g.op_hours_nominal, 100 * g.label_end, where="post", color=EXP_COLORS[e], lw=1.2, label="label_end (per run)")
    a0.plot(g.op_hours_nominal, 100 * g.label_interp, color=INK, lw=0.8, ls="--", label="label_interp")
    a0.set_title(f"Exp-{e}", loc="left"); a0.set_ylim(10, 52)
    a1.plot(s.op_hours_nominal, s[ci], ".", color=EXP_COLORS[e], ms=1.2, alpha=0.5)
    rr = lr[lr.exp == e]; a1.plot(rr.hours, rr[ci], "o", color=INK, ms=3, label="run median")
    a1.set_xlabel("operating hours"); a1.set_yscale("log")
axes[0, 0].set_ylabel("label (%)"); axes[1, 0].set_ylabel(f"{ci} (steady minutes)")
axes[0, 0].legend(loc="upper left", fontsize=7); axes[1, 0].legend(loc="upper left", fontsize=7)
fig.suptitle(f"Figure 6. Labelled condition-indicator data: every minute of run N carries the run-N label (top); example CI {ci} (bottom)",
             x=0.01, ha="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig06_labelled_minutes.png"); plt.close(fig)
print("written to", OUT)
