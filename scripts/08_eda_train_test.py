"""EDA of the training and test gears: dataset table, data quality, label trajectory, feature relevance and the
train-vs-test comparison. Writes tables (csv) and figures (png) to reports/figures/baseline/.

Usage: python scripts/08_eda_train_test.py
Needs: processed/minute_features.parquet (train), training_table_runs.parquet (label),
       minute_features_test.parquet (built here from the Test zip if missing).
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr

from gearphm.config import PATHS, EXPERIMENTS, TEST_EXPERIMENTS, CI_CHANNELS, save_csv
from gearphm.features import load_minute_table, minute_table
from gearphm.io_hdf5 import extract_test_archive, load_sensor_table
from gearphm import models as M
from gearphm.plotting import apply_style, EXP_COLORS, INK, MUTED, INK2

apply_style()
OUT = PATHS["figures"] / "baseline"; OUT.mkdir(parents=True, exist_ok=True)
TEST_STYLE = {"D": dict(color=INK, marker="s", ls="--"), "E": dict(color=MUTED, marker="^", ls="--")}


def load_test_minutes():
    p = PATHS["processed"] / "minute_features_test.parquet"
    if p.exists():
        return pd.read_parquet(p)
    extract_test_archive()
    m = pd.concat([minute_table(load_sensor_table(e)) for e in TEST_EXPERIMENTS], ignore_index=True)
    m.to_parquet(p, index=False)
    return m


lab = pd.read_parquet(PATHS["processed"] / "training_table_runs.parquet")
m_tr, m_te = load_minute_table(), load_test_minutes()
train = M.build_dataset(m_tr, lab)
test = M.build_dataset(m_te)
area = pd.read_csv(PATHS["processed"] / "image_area_ratio_classical.csv")

# ----------------------------------------------------------------------------- Table 1: dataset
rows = []
for e in EXPERIMENTS + TEST_EXPERIMENTS:
    mm = pd.concat([m_tr, m_te])
    mm = mm[mm.exp == e]
    tr = train[train.exp == e]
    rows.append({"experiment": e, "role": "train" if e in EXPERIMENTS else "test",
                 "gear": mm.stem.str.extract(r"Gear(\d+)")[0].mode()[0],
                 "runs with data": mm.run.nunique(), "hours": round(mm.op_hours_nominal.max(), 1),
                 "torque (ft-lbf)": round(mm["PAU Torque"].median()),
                 "photo inspections": area[area.exp == e].order.nunique() if e in EXPERIMENTS else 0,
                 "final label (%)": round(tr.label_pct.iloc[-1], 1) if len(tr) else np.nan})
tab1 = pd.DataFrame(rows); save_csv(tab1, OUT / "tab1_dataset.csv", index=False); print(tab1)

# ----------------------------------------------------------------------------- Table 2: data quality
rows = []
for e in EXPERIMENTS + TEST_EXPERIMENTS:
    d = load_sensor_table(e)
    rows.append({"experiment": e, "seconds": len(d),
                 "missing raw-signal CIs (%)": round(100 * d["rms"].isna().mean(), 2),
                 "missing TSA-based CIs (%)": round(100 * d["FM4"].isna().mean(), 2),
                 "missing FLEET_WTMADE (%)": round(100 * d["FLEET_WTMADE"].isna().mean(), 2),
                 "missing context (%)": round(100 * d["PAU Torque"].isna().mean(), 2)})
tab2 = pd.DataFrame(rows); save_csv(tab2, OUT / "tab2_quality.csv", index=False); print(tab2)
star = M.run_features(m_tr)
print("FM4star run medians, Exp-A:", star[star.exp == "A"][["run", "FM4star"]].round(1).values.tolist())

# ----------------------------------------------------------------------------- Figure 1: label
fig, ax = plt.subplots(figsize=(6.4, 3.3))
raw = lab.assign(raw=100 * lab.area_max)
for e in EXPERIMENTS:
    g = train[train.exp == e]; r = raw[raw.exp == e]
    ax.plot(g.hours, g.label_pct, "-o", color=EXP_COLORS[e], ms=4, label=f"Exp-{e}")
    ax.plot(r.op_hours_nominal_end, r.raw, "o", mfc="none", mec=EXP_COLORS[e], ms=5, mew=0.8, alpha=0.7)
for y, t in zip(M.STAGE_CUTS, ("pit threshold 17 %", "spall threshold 33 %")):
    ax.axhline(y, color=MUTED, lw=0.8, ls=":"); ax.text(1, y + 0.6, t, color=INK2, fontsize=7.5)
ax.set_xlabel("operating hours"); ax.set_ylabel("max pit-area ratio over 28 teeth (%)")
ax.set_xlim(0, 78); ax.legend(loc="upper left", ncol=4)
ax.text(77, 12.5, "filled: running max (label)   hollow: raw max", ha="right", fontsize=7, color=INK2)
fig.tight_layout(); fig.savefig(OUT / "fig1_label.png"); plt.close(fig)

# ----------------------------------------------------------------------------- Figure 2: relevance heatmap
redundant = {"rms-TSA", "M6A", "M8A", "ALR", "M6Astar", "M8Astar", "5-e_op"}       # |rho| > 0.9 clusters (Meet 1)
cands = [c for c in CI_CHANNELS if c not in redundant] + ["Accel1 RMS"]
tr_all = M.normalise_to_first_run(M.clean_star(M.run_features(m_tr)), cands).merge(
    lab.assign(label_pct=100 * lab.label_area_max)[["exp", "run", "label_pct"]], on=["exp", "run"])
rel = {}
for c in ["hours"] + cands:
    col = c if c == "hours" else c + "__ref"
    rel[c] = {e: spearmanr(g[col], g.label_pct).statistic for e, g in tr_all.groupby("exp")}
rel = pd.DataFrame(rel).T[EXPERIMENTS]
rel["same sign"] = rel.apply(lambda r: max((r > 0).sum(), (r < 0).sum()), axis=1)
rel["mean"] = rel[EXPERIMENTS].mean(axis=1)
order = ["hours"] + rel.drop("hours").assign(a=lambda d: d["mean"].abs()).sort_values("a", ascending=False).index.tolist()
rel = rel.loc[order]; save_csv(rel.round(2), OUT / "tab3_relevance.csv")

div = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#e34948"])
fig, ax = plt.subplots(figsize=(6.4, 4.4))
V = rel[EXPERIMENTS + ["mean"]].values.astype(float)
ax.imshow(V, cmap=div, vmin=-1, vmax=1, aspect="auto")
ax.grid(False)
ax.set_xticks(range(5), [f"Exp-{e}" for e in EXPERIMENTS] + ["mean"])
ax.set_yticks(range(len(rel)), [f"{c}  ({int(s)}/4)" if c != "hours" else "operating hours (reference)"
                                for c, s in zip(rel.index, rel["same sign"])])
for i in range(V.shape[0]):
    for j in range(V.shape[1]):
        if np.isfinite(V[i, j]):
            ax.text(j, i, f"{V[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="#ffffff" if abs(V[i, j]) > 0.65 else INK)
for t in ax.get_yticklabels():
    if t.get_text().split("  ")[0] in M.VIB_FEATURES:
        t.set_fontweight("bold")
ax.axhline(0.5, color=INK, lw=0.8)
ax.tick_params(length=0, labelsize=7); ax.xaxis.tick_top()
for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "fig2_relevance.png"); plt.close(fig)

# ----------------------------------------------------------------------------- Figure 3: train vs test
panels = [f + "__ref" for f in M.VIB_FEATURES] + ["Temperature"]
titles = [f"{f} / run 1" for f in M.VIB_FEATURES] + ["Temperature (°F)"]
fig, axes = plt.subplots(2, 3, figsize=(9.6, 4.5), sharex=True)
for ax, c, t in zip(axes.flat, panels, titles):
    for e in EXPERIMENTS:
        g = train[train.exp == e]; ax.plot(g.hours, g[c], "-o", color=EXP_COLORS[e], ms=3, lw=1.2)
    for e in TEST_EXPERIMENTS:
        g = test[test.exp == e]; s = TEST_STYLE[e]
        ax.plot(g.hours, g[c], ls=s["ls"], marker=s["marker"], color=s["color"], ms=3.5, lw=1.2)
    ax.set_title(t, loc="left")
for ax in axes[-1]: ax.set_xlabel("operating hours")
from matplotlib.lines import Line2D
h = [Line2D([0], [0], color=EXP_COLORS[e], marker="o", ms=3, label=f"Exp-{e} (train)") for e in EXPERIMENTS] + \
    [Line2D([0], [0], color=TEST_STYLE[e]["color"], ls="--", marker=TEST_STYLE[e]["marker"], ms=3.5, label=f"Exp-{e} (test)")
     for e in TEST_EXPERIMENTS]
fig.legend(handles=h, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(OUT / "fig3_train_test.png"); plt.close(fig)

# ----------------------------------------------------------------------------- Table 4: shift
rows = []
for c in panels:
    lo, hi = train[c].min(), train[c].max()
    r = {"feature": c, "train min": lo, "train max": hi}
    for e in TEST_EXPERIMENTS:
        v = test.loc[test.exp == e, c]
        r[f"{e} min"], r[f"{e} max"] = v.min(), v.max()
        r[f"{e} runs outside train range"] = int(((v < lo) | (v > hi)).sum())
    rows.append(r)
tab4 = pd.DataFrame(rows).round(2); save_csv(tab4, OUT / "tab4_shift.csv", index=False); print(tab4.to_string())
print(rel.round(2).to_string())
print("test windows:", test.groupby("window").size().to_dict())
