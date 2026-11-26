"""Modelling step 3: condition-indicator selection.

Candidates: 26 organiser CIs + Accel1/2 RMS + ICM2 particle count, each as a run median divided by
the same gear's first run (__ref). Selection is shown on all four gears (descriptive) and repeated
on the training part of every CV fold (what the models actually use; step 4 never lets the
held-out gear influence the selection).

Outputs (reports/figures/modeling/)
  t06_candidate_relevance.csv   quality + within-gear Spearman + filter decision per candidate
  t07_selection_per_fold.csv    features chosen by the filter and forward rules in every fold
  fig07_relevance.png           relevance heatmap with the filter decision
  fig08_redundancy.png          |Spearman| between candidates (clustered)
  fig09_selection_stability.png how often each candidate is chosen across folds

Usage: python scripts/12_feature_selection.py   (needs step 2)
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

from gearphm.config import PATHS, EXPERIMENTS, save_csv
from gearphm.plotting import apply_style, INK2, MUTED, INK
from gearphm import models as M, selection as S

apply_style()
OUT = PATHS["figures"] / "modeling"; OUT.mkdir(parents=True, exist_ok=True)
DIV = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#e34948"])

runs = pd.read_parquet(PATHS["processed"] / "labelled_runs.parquet")
df = S.prepare(runs)
cands = S.ref(S.CANDIDATES)
name = lambda c: c.replace("__ref", "")

# ----------------------------------------------------------------------------- relevance + decision (all gears)
q = S.quality(runs, S.CANDIDATES); q.index = S.ref(q.index)
rel = S.relevance(df, cands)
sel_filter = S.filter_select(df, cands)
sel_forward = S.forward_select(df, cands)
passed_sign = (rel.agree == rel.n_gears) & (rel["mean"].abs() >= 0.3)
t06 = pd.concat([q, rel], axis=1)
t06["passes relevance"] = passed_sign
t06["filter set (all gears)"] = t06.index.isin(sel_filter)
t06["forward set (all gears)"] = t06.index.isin(sel_forward)
t06 = t06.assign(abs_mean=t06["mean"].abs()).sort_values("abs_mean", ascending=False).drop(columns="abs_mean")
t06.index = [name(c) for c in t06.index]; t06.index.name = "candidate"
save_csv(t06.round(3), OUT / "t06_candidate_relevance.csv")
print(t06.round(2).to_string())
print("filter set:", sel_filter, "\nforward set:", sel_forward)

# ----------------------------------------------------------------------------- Figure 7: relevance heatmap
order = t06.index.tolist()
V = t06.loc[order, EXPERIMENTS + ["mean"]].values.astype(float)
fig, ax = plt.subplots(figsize=(6.6, 7.4))
ax.imshow(V, cmap=DIV, vmin=-1, vmax=1, aspect="auto")
for i in range(V.shape[0]):
    for j in range(V.shape[1]):
        if np.isfinite(V[i, j]):
            ax.text(j, i, f"{V[i, j]:+.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(V[i, j]) > 0.65 else INK)
ax.set_xticks(range(5), [f"Exp-{e}" for e in EXPERIMENTS] + ["mean"], fontsize=8); ax.xaxis.tick_top()
labels = []
for c in order:
    tag = " [filter]" if t06.loc[c, "filter set (all gears)"] else ""
    tag += " [forward]" if t06.loc[c, "forward set (all gears)"] else ""
    labels.append(c + tag)
ax.set_yticks(range(len(order)), labels, fontsize=7)
for t, c in zip(ax.get_yticklabels(), order):
    t.set_color(INK if t06.loc[c, "passes relevance"] else MUTED)
    if t06.loc[c, "filter set (all gears)"] or t06.loc[c, "forward set (all gears)"]:
        t.set_fontweight("bold")
ax.axvline(3.5, color="white", lw=3); ax.grid(False); ax.tick_params(length=0)
ax.set_title("Figure 7. Within-gear Spearman of each candidate (ratio to run 1) with the label\n"
             "black = same sign in all 4 gears and |mean| >= 0.3; grey = rejected", loc="left", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "fig07_relevance.png"); plt.close(fig)

# ----------------------------------------------------------------------------- Figure 8: redundancy
C = S.redundancy(df, cands).fillna(0)
Z = linkage(squareform(1 - C.values, checks=False), "average")
o = leaves_list(Z); Co = C.iloc[o, o]
fig, ax = plt.subplots(figsize=(7.4, 6.4))
im = ax.imshow(Co.values, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(o)), [name(c) for c in Co.columns], rotation=90, fontsize=6.5)
ax.set_yticks(range(len(o)), [name(c) for c in Co.index], fontsize=6.5)
for k, c in enumerate(Co.index):
    if c in sel_filter:
        ax.add_patch(plt.Rectangle((k - 0.5, k - 0.5), 1, 1, fill=False, ec="#e34948", lw=1.5))
ax.grid(False); fig.colorbar(im, ax=ax, shrink=0.8, label="|Spearman| over all 31 runs")
ax.set_title("Figure 8. Redundancy between candidates (clustered); red = filter set. Pairs above 0.85 are not kept together",
             loc="left", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "fig08_redundancy.png"); plt.close(fig)

# ----------------------------------------------------------------------------- per-fold selection (stability)
rows = []
for scheme in ["gear_pair", "loeo"]:
    for fold, te in M.fold_masks(df, scheme):
        tr = df[~te]
        for rule, fn in [("filter", S.filter_select), ("forward", S.forward_select)]:
            rows.append(dict(scheme=scheme, held_out=fold, rule=rule, features=",".join(name(c) for c in fn(tr, cands))))
for rule, s in [("filter", sel_filter), ("forward", sel_forward)]:
    rows.append(dict(scheme="all gears", held_out="-", rule=rule, features=",".join(name(c) for c in s)))
t07 = pd.DataFrame(rows); save_csv(t07, OUT / "t07_selection_per_fold.csv", index=False); print(t07.to_string(index=False))

# ----------------------------------------------------------------------------- Figure 9: stability
folds = t07[t07.scheme != "all gears"]
chosen = sorted({f for s in t07.features for f in s.split(",")},
                key=lambda f: -sum(f in s.split(",") for s in folds.features))
fig, axes = plt.subplots(1, 2, figsize=(10, 0.32 * len(chosen) + 1.6), sharey=True)
for ax, rule in zip(axes, ["filter", "forward"]):
    g = folds[folds.rule == rule]
    M_ = np.array([[f in s.split(",") for s in g.features] for f in chosen], float)
    ax.imshow(M_, cmap="Blues", vmin=0, vmax=1.4, aspect="auto")
    ax.set_xticks(range(len(g)), [f"{'GP' if s == 'gear_pair' else 'LO'}: -{h}" for s, h in zip(g.scheme, g.held_out)],
                  rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(chosen)), chosen, fontsize=7.5)
    for i in range(len(chosen)):
        ax.text(len(g) + 0.1, i, f"{int(M_[i].sum())}/{len(g)}", va="center", fontsize=7, color=INK2)
    ax.set_title(f"{rule} rule", loc="left"); ax.grid(False); ax.tick_params(length=0)
    ax.set_xlim(-0.5, len(g) + 0.9)
fig.suptitle("Figure 9. Selection stability: features chosen on the training gears of each fold "
             "(GP = gear-pair folds, LO = leave-one-experiment-out; -X = X held out)", x=0.01, ha="left", fontsize=9.5)
fig.tight_layout(); fig.savefig(OUT / "fig09_selection_stability.png"); plt.close(fig)
print("written to", OUT)
