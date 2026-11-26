"""All 216 features against selected feature sets, with the spall stage, on held-out gears.

Question: is the model with all 216 features over-fitted to the four training gears, and does a small
selected set do as well or better on gears the model has not seen?

  feature sets   all 216 | Lasso | statistical filter | mRMR | literature (ALR + accumulated rms-e_op)
                 | spall separation, top 6 (the features that separate the spall runs best)
                 every selection is made on the training gears of the fold only
  algorithms     gradient boosting, Gaussian process, Ridge; each with the spall stage (3 detector features
                 taken from the selected set); gradient boosting without it as reference
  designs        a gear pair held out (A | B+C | F) and one experiment held out
  targets        the label as it is (worst-tooth pit ratio, 0-1) and, for comparison, the same label counted
                 from the gear's own value after run 1 (increase since run 1). The pit ratio of the photos is
                 the same for both; only the zero point differs.

Scores: MSE on held-out runs and R2 = 1 - MSE / variance of the label (comparable between the two targets).

Outputs
  reports/figures/analysis/s5_cv_grid.csv          held-out predictions (cache, reused unless --force)
                           s5_t1_feature_sets.csv  one row per target, feature set and algorithm
                           s5_t2_selected.csv      how often each feature is selected over the folds
                           s5_fig1_feature_sets.png   Figure 20

Usage: python scripts/25_feature_sets.py [--force]
"""
import sys, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gearphm.config import PATHS, save_csv
from gearphm.plotting import apply_style, INK, INK2, MUTED
from gearphm import engineering as E, labels as L, models as M, selection as S, spall as SP

warnings.filterwarnings("ignore")
apply_style()
OUT = PATHS["figures"] / "analysis"
FEATS = E.feature_names()
SCHEMES = ["gear_pair", "loeo"]
ALGOS = [("gbm", 0), ("gbm", 3), ("gpr", 3), ("ridge", 3)]              # (algorithm, detector features; 0 = no spall stage)
NAME = {"gbm": "Gradient boosting", "gpr": "Gaussian process", "ridge": "Ridge regression"}
SETS = {"all": "All 216 features", "lasso": "Lasso", "statistical": "Statistical filter", "mrmr": "mRMR",
        "physics": "Literature: ALR + accumulated rms-e_op", "spall6": "Spall separation, top 6"}

df = pd.read_parquet(PATHS["processed"] / "analysis_runs.parquet").sort_values(["exp", "run"]).reset_index(drop=True)
df["label_rel"] = df[L.LABEL] - df.groupby("exp")[L.LABEL].transform("first")          # increase since run 1 of the same gear
last = (df.groupby("exp").run.transform("max") == df.run).values                       # the last run of every gear is the spall run
TARGETS = {}
for key, col, name in [("abs", L.LABEL, "Label as it is"), ("rel", "label_rel", "Increase since run 1")]:
    lo, hi = df.loc[last, col].min(), df.loc[~last, col].max()
    assert lo > hi, "the last runs must be the highest values for the spall threshold"
    TARGETS[key] = (col, name, (lo + hi) / 2)
print({k: (v[0], round(v[2], 3)) for k, v in TARGETS.items()})


def selector(name, col, cut):
    if name == "spall6":
        f = lambda tr: list(SP.separation(tr, FEATS, col, cut).head(6).feature)
        f.__name__ = name
        return f
    return S.method(name, FEATS, col)


# ----------------------------------------------------------------------------- held-out predictions
P_GRID = OUT / "s5_cv_grid.csv"
if P_GRID.exists() and "--force" not in sys.argv:
    grid = pd.read_csv(P_GRID)
else:
    parts = []
    for tk, (col, _, cut) in TARGETS.items():
        for sk in SETS:
            sel = selector(sk, col, cut)
            for scheme in SCHEMES:
                for algo, k in ALGOS:
                    p = M.cv_predict(df, algo, sel, scheme, label=col, fit_predict=SP.variant(detector_k=k, cut=cut))
                    parts.append(p.rename(columns={col: "y"}).assign(target=tk, feature_set=sk, spall_stage=k > 0))
            print("done", tk, sk, flush=True)
    grid = pd.concat(parts, ignore_index=True)
    keep = ["target", "feature_set", "scheme", "model", "spall_stage", "fold", "exp", "run", "hours", "y", "pred_raw", "pred", "features"]
    grid = grid[[c for c in keep if c in grid.columns]]
    save_csv(grid, P_GRID, index=False)

# ----------------------------------------------------------------------------- Table 1: scores
rows = []
for (tk, sk, model, st), g in grid.groupby(["target", "feature_set", "model", "spall_stage"]):
    r = {"target": TARGETS[tk][1], "feature set": SETS[sk], "algorithm": NAME[model] + (" + spall stage" if st else ""),
         "_t": tk, "_s": sk, "_m": model, "_st": st}
    f = g[g.scheme == "gear_pair"].drop_duplicates("fold").features.fillna("").map(lambda x: len([v for v in str(x).split(",") if v]))
    r["features per fold"] = f.mean()
    for scheme, tag in [("gear_pair", "gear pair held out"), ("loeo", "one experiment held out")]:
        d = g[g.scheme == scheme]; e = d.pred - d.y; lastd = (d.groupby("exp").run.transform("max") == d.run).values
        r[f"MSE, {tag}"] = np.mean(e ** 2); r[f"R2, {tag}"] = 1 - np.mean(e ** 2) / np.var(d.y)
        if scheme == "gear_pair":
            r["RMSE last runs"] = np.sqrt(np.mean(e[lastd] ** 2)); r["RMSE earlier runs"] = np.sqrt(np.mean(e[~lastd] ** 2))
    r["R2, mean of both designs"] = (r["R2, gear pair held out"] + r["R2, one experiment held out"]) / 2
    rows.append(r)
t1 = pd.DataFrame(rows).sort_values(["_t", "_st", "R2, mean of both designs"], ascending=[True, False, False]).reset_index(drop=True)
save_csv(t1.drop(columns=[c for c in t1.columns if c.startswith("_")]).round(5), OUT / "s5_t1_feature_sets.csv", index=False)
pd.set_option("display.width", 250)
show = ["target", "feature set", "algorithm", "features per fold", "R2, gear pair held out", "R2, one experiment held out", "R2, mean of both designs",
        "RMSE last runs", "RMSE earlier runs"]
print(t1[show].round(3).to_string(index=False))

# ----------------------------------------------------------------------------- Table 2: what is selected
g = grid[(grid.scheme == "gear_pair") & (grid.model == "gbm") & grid.spall_stage & (grid.feature_set != "all")].drop_duplicates(["target", "feature_set", "fold"])
rows = []
for (tk, sk), d in g.groupby(["target", "feature_set"]):
    c = pd.Series([f for x in d.features.fillna("") for f in str(x).split(",") if f]).value_counts()
    for f, n in c.items():
        rows.append({"target": TARGETS[tk][1], "feature set": SETS[sk], "feature": f, "folds selected (of 3)": n})
t2 = pd.DataFrame(rows)
save_csv(t2, OUT / "s5_t2_selected.csv", index=False)
for (a, b), d in t2.groupby(["target", "feature set"]):
    print(f"{a} | {b}: " + ", ".join(f"{r.feature} ({r._4})" for r in d.head(8).itertuples()))

# ----------------------------------------------------------------------------- Figure 20
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
COL = {"gbm": "#2a78d6", "gpr": "#1baf7a", "ridge": "#eb6834"}
order = list(SETS); XMIN = -1.0
for ax, tk in zip(axes, TARGETS):
    d = t1[(t1._t == tk) & t1._st]
    for j, m in enumerate(["gbm", "gpr", "ridge"]):
        k = d[d._m == m].set_index("_s").reindex(order)
        y = np.arange(len(order)) + (j - 1) * 0.27
        v = k["R2, mean of both designs"].values
        ax.barh(y, np.clip(v, XMIN, None), height=0.25, color=COL[m], label=NAME[m] + " + spall stage")
        for yy, vv in zip(y, v):
            ax.text(max(vv, 0) + 0.015, yy, f"{vv:.2f}" + (" (bar cut)" if vv < XMIN else ""), va="center", fontsize=7, color=INK2)
    ref = t1[(t1._t == tk) & ~t1._st & (t1._s == "all")]["R2, mean of both designs"].iloc[0]
    ax.axvline(ref, color=MUTED, ls=":", lw=1.2, label="all 216, gradient boosting, no spall stage")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(order)), [SETS[s_] for s_ in order])
    ax.set_title(TARGETS[tk][1], loc="left", fontsize=9); ax.set_xlim(XMIN, 1)
axes[0].invert_yaxis()
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.5, frameon=False)
fig.text(0.61, 0.105, "held-out R² (mean of the two designs); below 0 = worse than predicting the mean", ha="center", fontsize=8.5, color=INK2)
fig.suptitle("Figure 20. All 216 features against selected feature sets on held-out gears", x=0.01, ha="left", fontsize=10.5)
fig.subplots_adjust(left=0.24, right=0.98, top=0.86, bottom=0.2, wspace=0.08)
fig.savefig(OUT / "s5_fig1_feature_sets.png"); plt.close(fig)
print("saved", OUT / "s5_fig1_feature_sets.png")
