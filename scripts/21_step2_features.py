"""Step 2: feature engineering, statistical relevance and feature selection.

  1. Feature engineering: 27 channels (26 CIs + Accel1 RMS) x 8 run statistics = 216 features,
     all measured as change from the gear's first run (gearphm.engineering).
  2. Statistical relevance: within-gear Spearman with the label, permutation p-value and
     false-discovery rate, with and without operating hours partialled out.
  3. Feature selection: eight methods, each run inside every cross-validation fold (the held-out
     gear never takes part), scored by the challenge metric (MSE, label on the 0-1 scale) with four algorithms.
     The method with the lowest held-out MSE, averaged over the four algorithms and both
     cross-validation designs, is carried to step 3.

Outputs
  processed/analysis_runs.parquet, analysis_runs_test.parquet      feature tables (train with label, test D/E)
  reports/figures/analysis/s2_t1_relevance.csv        all 216 features with test results
                           s2_t2_method_scores.csv    held-out MSE per selection method and algorithm
                           s2_t3_selected.csv         the selected features (chosen method, all four gears)
                           s2_t4_selection_per_fold.csv, s2_cv_grid.csv (held-out predictions), s2_choice.json
                           s2_fig1_relevance_grid.png, s2_fig2_funnel_rfe.png, s2_fig3_methods.png,
                           s2_fig4_selected_features.png, s2_fig5_stability.png

Usage: python scripts/21_step2_features.py [--force]   (needs step 1; about 2 minutes; without --force
       the saved held-out predictions s2_cv_grid.csv are reused and only tables and figures are redone)
"""
import json, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from gearphm.config import PATHS, EXPERIMENTS, TEST_EXPERIMENTS, save_csv
from gearphm.features import load_minute_table, minute_table
from gearphm.io_hdf5 import extract_test_archive, load_sensor_table
from gearphm.plotting import apply_style, EXP_COLORS, INK, INK2, MUTED
from gearphm import engineering as E, labels as L, models as M, selection as S

apply_style()
OUT = PATHS["figures"] / "analysis"; OUT.mkdir(parents=True, exist_ok=True)
DIV = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#e34948"])
ALGOS = ["ridge", "rf", "gbm", "gpr"]
SCHEMES = ["gear_pair", "loeo"]
LABEL = L.LABEL                      # worst-tooth pit-area ratio on the 0-1 scale
SHORT = {"ridge": "Ridge", "rf": "Random\nforest", "gbm": "Gradient\nboosting", "gpr": "Gaussian\nprocess"}

# ----------------------------------------------------------------------------- 1. feature engineering
minutes = load_minute_table()
minutes = minutes[~((minutes.exp == "A") & (minutes.run == 2))]            # copy of run 1 (sensor data lost)
lab = pd.read_csv(PATHS["processed"] / "run_labels.csv")
df = E.engineer(minutes).merge(lab[["exp", "run", LABEL, "stage", "worst_tooth"]], on=["exp", "run"], how="inner")
df.to_parquet(PATHS["processed"] / "analysis_runs.parquet", index=False)
p_test = PATHS["processed"] / "minute_features_test.parquet"
if p_test.exists():
    mt = pd.read_parquet(p_test)
else:
    extract_test_archive()
    mt = pd.concat([minute_table(load_sensor_table(e)) for e in TEST_EXPERIMENTS], ignore_index=True); mt.to_parquet(p_test, index=False)
E.engineer(mt).to_parquet(PATHS["processed"] / "analysis_runs_test.parquet", index=False)
FEATS = E.feature_names()
print(f"{len(df)} labelled runs, {len(FEATS)} features = {len(E.CHANNELS)} channels x {len(E.STATS)} statistics")

# ----------------------------------------------------------------------------- 2. statistical relevance (all four gears)
rt = S.relevance_test(df, FEATS, LABEL, n_perm=5000)
t1 = rt.copy()
t1.insert(0, "statistic", [E.split(f)[1] for f in t1.index]); t1.insert(0, "channel", [E.split(f)[0] for f in t1.index])
t1 = t1.assign(a=t1.rho.abs()).sort_values("a", ascending=False).drop(columns="a")
t1.index.name = "feature"; save_csv(t1.round(4), OUT / "s2_t1_relevance.csv")
sig = (rt.q <= 0.10) & (rt.agree == rt.n_gears)
sig_p = rt.p_partial <= 0.05
print(f"plain: p<=0.05 {int((rt.p <= .05).sum())}, FDR q<=0.10 {int((rt.q <= .10).sum())}, q<=0.10 and same sign in all gears {int(sig.sum())}")
print(f"hours removed: p<=0.05 {int(sig_p.sum())}, FDR q<=0.10 {int((rt.q_partial <= .10).sum())}")
print(t1.head(15)[["A", "B", "C", "F", "rho", "agree", "p", "q", "rho_partial", "p_partial"]].round(3).to_string())

# Figure 1: relevance grid, channel x statistic
stats = list(E.STATS)
fig, axes = plt.subplots(1, 2, figsize=(11.5, 8), sharey=True)
for ax, col, mark, ttl in [(axes[0], "rho", sig, "within-gear Spearman with the label\ndot: FDR q <= 0.10 and same sign in all 4 gears"),
                           (axes[1], "rho_partial", sig_p, f"the same with operating hours removed\ndot: p <= 0.05 ({int((rt.q_partial <= .10).sum())} of 216 pass FDR 0.10)")]:
    G = np.array([[rt.loc[f"{c}__{s}", col] for s in stats] for c in E.CHANNELS])
    Mk = np.array([[mark[f"{c}__{s}"] for s in stats] for c in E.CHANNELS])
    ax.imshow(G, cmap=DIV, vmin=-0.9, vmax=0.9, aspect="auto")
    for i in range(G.shape[0]):
        for j in range(G.shape[1]):
            ax.text(j, i, f"{G[i, j]:+.2f}" + ("•" if Mk[i, j] else ""), ha="center", va="center", fontsize=6,
                    color="white" if abs(G[i, j]) > 0.6 else INK, fontweight="bold" if Mk[i, j] else None)
    ax.set_xticks(range(len(stats)), [E.STATS[s] for s in stats], rotation=40, ha="left", fontsize=7.5); ax.xaxis.tick_top()
    ax.set_yticks(range(len(E.CHANNELS)), E.CHANNELS, fontsize=7.5); ax.grid(False); ax.tick_params(length=0)
    ax.set_xlabel(ttl, fontsize=8.5, labelpad=8)
fig.suptitle("Figure 5. Statistical relevance of the 216 engineered features (27 channels x 8 run statistics)",
             x=0.01, ha="left", fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(OUT / "s2_fig1_relevance_grid.png"); plt.close(fig)

# ----------------------------------------------------------------------------- 3. selection methods, evaluated in-fold
P_GRID = OUT / "s2_cv_grid.csv"
if P_GRID.exists() and "--force" not in sys.argv:
    grid = pd.read_csv(P_GRID)
else:
    methods = {m: S.method(m, FEATS, LABEL) for m in S.METHODS}
    preds = []
    for scheme in SCHEMES:
        for base in ["constant", "hours"]:
            preds.append(M.cv_predict(df, base, ["hours"], scheme, label=LABEL).assign(method="baseline"))
        for m, fn in methods.items():
            for a in ALGOS:
                preds.append(M.cv_predict(df, a, fn, scheme, label=LABEL).assign(method=m))
            print("done", scheme, m, flush=True)
    grid = pd.concat(preds, ignore_index=True)
    save_csv(grid, P_GRID, index=False)

rows = []
for (scheme, m, a), g in grid.groupby(["scheme", "method", "model"]):
    rows.append({"scheme": scheme, "method": m, "model": a, **M.challenge_metrics(g, label=LABEL).to_dict()})
sc = pd.DataFrame(rows)
piv = {s_: sc[(sc.scheme == s_) & (sc.method != "baseline")].pivot(index="method", columns="model", values="MSE")[ALGOS] for s_ in SCHEMES}
both = (piv["gear_pair"] + piv["loeo"]) / 2
nfeat = grid[(grid.method != "baseline") & (grid.scheme == "gear_pair")].groupby("method").features.apply(
    lambda v: np.mean([len(x.split(",")) for x in v]))
KIND = {"all": "embedded (in the model)", "lasso": "embedded", "statistical": "filter", "median_rule": "filter", "mi": "filter",
        "mrmr": "filter", "rfe": "filter + wrapper", "physics": "from the literature"}
t2 = pd.DataFrame({"method name": [S.METHODS[m][0] for m in both.index], "type": [KIND[m] for m in both.index],
                   "features per fold": nfeat.reindex(both.index).round(1).values}, index=both.index)
for a in ALGOS:
    t2[f"{M.MODEL_LABELS[a]}, gear-pair"] = piv["gear_pair"][a]
    t2[f"{M.MODEL_LABELS[a]}, one-exp-out"] = piv["loeo"][a]
t2["mean, gear-pair"] = piv["gear_pair"].mean(axis=1); t2["mean, one-exp-out"] = piv["loeo"].mean(axis=1)
t2["mean of both designs"] = both.mean(axis=1)
t2 = t2.sort_values("mean of both designs")
save_csv(t2.round(6), OUT / "s2_t2_method_scores.csv")
print(t2[["type", "features per fold", "mean, gear-pair", "mean, one-exp-out", "mean of both designs"]].round(5).to_string())
base = sc[sc.method == "baseline"].pivot(index="model", columns="scheme", values="MSE"); print(base.round(5))
chosen = t2.index[0]
compact = chosen if chosen != "all" else [m for m in t2.index if m != "all"][0]     # explicit list to show
print("chosen:", chosen, "-", S.METHODS[chosen][0], "| compact explicit set from:", compact)

# the features each method picks on all four gears, and on every training set
final = {m: S.METHODS[m][1](df, FEATS, LABEL) for m in S.METHODS if m != "all"}
sel = final[compact]
t3 = rt.loc[sel, ["A", "B", "C", "F", "rho", "p", "q", "rho_partial", "p_partial"]].round(3)
t3.insert(0, "statistic", [E.STATS[E.split(f)[1]] for f in sel]); t3.insert(0, "channel", [E.split(f)[0] for f in sel])
t3.index.name = "feature"; save_csv(t3, OUT / "s2_t3_selected.csv"); print(t3.to_string())
rows = [dict(method=m, scheme="-", held_out="none (all four gears)", features=", ".join(E.pretty(f) for f in v)) for m, v in final.items()]
g_ = grid[(grid.method != "baseline") & (grid.method != "all")].drop_duplicates(["method", "scheme", "fold"])
for r in g_.itertuples():
    rows.append(dict(method=r.method, scheme=r.scheme, held_out=r.fold, features=", ".join(E.pretty(f) for f in r.features.split(","))))
t4 = pd.DataFrame(rows).sort_values(["method", "scheme", "held_out"]); save_csv(t4, OUT / "s2_t4_selection_per_fold.csv", index=False)
json.dump({"method": chosen, "method_name": S.METHODS[chosen][0], "compact_method": compact,
           "compact_method_name": S.METHODS[compact][0], "compact_features": sel, "algos": ALGOS},
          open(OUT / "s2_choice.json", "w"), indent=1)

# ----------------------------------------------------------------------------- Figure 2: funnel + RFE curve (all gears)
usable = S._usable(df, FEATS)
relevant = rt[(rt.p <= 0.05) & (rt.agree == rt.n_gears)].rho.abs().sort_values(ascending=False).index.tolist()
nonred = S.prune_redundant(df, relevant, 0.9)
pool = nonred[:12]
cur = S.rfe_curve(df, pool, LABEL)
best_n = len(final["rfe"])
fig, (a0, a1) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[1, 1.25]))
steps = [("engineered features", len(FEATS)), ("relevant: p <= 0.05, same\nsign in all gears", len(relevant)),
         ("not redundant: |rho| <= 0.9\nwith a kept feature", len(nonred)), ("pool for elimination (top 12)", len(pool)),
         ("after recursive feature\nelimination", best_n)]
a0.barh(range(len(steps)), [n for _, n in steps], color="#2a78d6", height=0.6)
for k, (_, n) in enumerate(steps):
    a0.text(n + 3, k, str(n), va="center", fontsize=9, color=INK)
a0.set_yticks(range(len(steps)), [s for s, _ in steps], fontsize=8); a0.invert_yaxis(); a0.set_xlim(0, len(FEATS) * 1.15)
a0.set_xlabel("number of features"); a0.grid(axis="y", visible=False)
a0.set_title("three-stage selection (after Sendlbeck et al. 2021)", loc="left", fontsize=9)
a1.plot(cur.n, cur.mse, "-o", color=INK, ms=4)
a1.axvline(best_n, color="#e34948", lw=1, ls="--"); a1.text(best_n + 0.15, cur.mse.max(), f"kept: {best_n}", color="#e34948", fontsize=8, va="top")
a1.set_xlabel("number of features left"); a1.set_ylabel("inner cross-validated MSE (label 0-1)"); a1.set_xticks(cur.n)
a1.set_title("recursive feature elimination with a random forest", loc="left", fontsize=9)
fig.suptitle("Figure 6. Statistical filter, redundancy removal and recursive feature elimination, on all four gears",
             x=0.01, ha="left", fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / "s2_fig2_funnel_rfe.png"); plt.close(fig)

# ----------------------------------------------------------------------------- Figure 3: methods x algorithms
order = t2.index.tolist()
vmax = base.loc["constant", "gear_pair"] * 1.3
fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.1), sharey=True)
for ax, s_, ttl in zip(axes, SCHEMES, ["leave one gear pair out (A | B+C | F)", "leave one experiment out (A | B | C | F)"]):
    P = piv[s_].loc[order].assign(mean=lambda d: d.mean(axis=1))
    ax.imshow(P.values, cmap="Blues_r", vmin=0.0012, vmax=vmax, aspect="auto")
    for i_ in range(P.shape[0]):
        for j_ in range(P.shape[1]):
            v = P.values[i_, j_]
            ax.text(j_, i_, f"{v:.5f}", ha="center", va="center", fontsize=8, color="white" if v < 0.62 * vmax else INK,
                    fontweight="bold" if v == np.nanmin(P.values[:, j_]) else None)
    ax.set_xticks(range(5), [SHORT[a] for a in ALGOS] + ["mean"], fontsize=8.5); ax.xaxis.tick_top()
    ax.axvline(3.5, color="white", lw=3); ax.grid(False); ax.tick_params(length=0)
    ax.set_xlabel(f"{ttl}\nbaselines: constant {base.loc['constant', s_]:.5f}, hours only {base.loc['hours', s_]:.5f}", fontsize=8.5)
axes[0].set_yticks(range(len(order)), [f"{S.METHODS[m][0]}  [{nfeat[m]:.0f}]" for m in order], fontsize=8.5)
fig.suptitle("Figure 7. Feature-selection methods compared by the challenge metric: held-out MSE (label on the 0-1 scale), lower is better; "
             "[n] = features per fold, bold = best in the column", x=0.01, ha="left", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / "s2_fig3_methods.png"); plt.close(fig)

# ----------------------------------------------------------------------------- Figure 4: the selected features
n = len(sel); ncol = min(4, n); nrow = int(np.ceil(n / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 2.7 * nrow), squeeze=False)
for ax, f in zip(axes.ravel(), sel):
    for e in EXPERIMENTS:
        g = df[df.exp == e]
        ax.plot(g.hours, g[f], "-o", color=EXP_COLORS[e], ms=3, lw=1, label=f"Exp-{e}")
        ax.plot(g.hours.iloc[-1], g[f].iloc[-1], "*", color=EXP_COLORS[e], ms=11)
    ax.axhline(0, color=MUTED, lw=0.7)
    ax.set_title(f"{E.split(f)[0]}\n{E.STATS[E.split(f)[1]]}   rho {rt.loc[f, 'rho']:+.2f}", loc="left", fontsize=8.5)
    ax.set_xlabel("operating hours", fontsize=8)
for ax in axes.ravel()[n:]:
    ax.set_visible(False)
axes[0, 0].legend(fontsize=7, loc="best"); axes[0, 0].set_ylabel("change from run 1 (log-ratio)", fontsize=8)
fig.suptitle(f"Figure 8. The compact feature set ({S.METHODS[compact][0]}, all four gears); star = last run (spall)",
             x=0.01, ha="left", fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / "s2_fig4_selected_features.png"); plt.close(fig)

# ----------------------------------------------------------------------------- Figure 5: stability of the selection
show = [m for m in ["lasso", "statistical", "rfe"] if m in t4.method.unique()]
fig, axes = plt.subplots(1, len(show), figsize=(4.6 * len(show), 6.2))
for ax, m in zip(np.atleast_1d(axes), show):
    f_ = t4[(t4.method == m) & (t4.scheme != "loeo")].copy()
    f_["col"] = np.where(f_.scheme == "-", "all four gears", "without " + f_.held_out)
    f_ = f_.sort_values("col")
    names = sorted({x for v in f_.features for x in v.split(", ")}, key=lambda x: -sum(x in v.split(", ") for v in f_.features))[:22]
    Mx = np.array([[x in v.split(", ") for v in f_.features] for x in names], float)
    ax.imshow(Mx, cmap="Blues", vmin=0, vmax=1.4, aspect="auto")
    ax.set_xticks(range(len(f_)), f_.col, rotation=35, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(names)), names, fontsize=7); ax.grid(False); ax.tick_params(length=0)
    for i_ in range(len(names)):
        ax.text(len(f_) - 0.42, i_, f"{int(Mx[i_].sum())}/{len(f_)}", va="center", fontsize=6.5, color=INK2)
    ax.set_xlim(-0.5, len(f_) + 0.25); ax.set_title(S.METHODS[m][0], loc="left", fontsize=9)
fig.suptitle("Figure 9. Selection stability: features chosen on each training set (gear-pair folds). "
             "Few features are chosen every time.", x=0.01, ha="left", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(OUT / "s2_fig5_stability.png"); plt.close(fig)
print("written to", OUT)
