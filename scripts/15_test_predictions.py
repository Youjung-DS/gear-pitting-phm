"""Modelling step 7: final models trained on all four labelled gears, applied to test gears D and E.

The test labels are not released, so the performance estimate is the held-out-gear CV of steps
4-6. This step (1) refits the three best algorithms of step 4 on A, B, C, F with the filter set
chosen on all four gears, (2) predicts every test run (running max), (3) checks whether the test
inputs lie inside the training range, and (4) writes the submission in the organiser's format
with the best CV model (lowest leave-gear-pair-out MAE, rule fixed before looking at the test).

Outputs
  reports/figures/modeling/t12_test_input_range.csv, t13_test_predictions.csv, t14_importance.csv
  reports/figures/modeling/fig14_importance.png, fig15_test_inputs.png, fig16_test_predictions.png
  reports/modeling/submission_DE.csv     (metric = predicted worst-tooth pit-area ratio in %)

Usage: python scripts/15_test_predictions.py   (needs steps 2 and 4; builds the test minute table if missing)
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gearphm.config import PATHS, EXPERIMENTS, TEST_EXPERIMENTS, save_csv
from gearphm.features import minute_table
from gearphm.io_hdf5 import extract_test_archive, load_sensor_table
from gearphm.plotting import apply_style, EXP_COLORS, INK2, MUTED, INK
from gearphm import models as M, selection as S

apply_style()
OUT = PATHS["figures"] / "modeling"; OUT.mkdir(parents=True, exist_ok=True)
SUB = PATHS["figures"].parent / "modeling"; SUB.mkdir(parents=True, exist_ok=True)
TEST_STYLE = {"D": dict(color=INK, marker="s"), "E": dict(color=MUTED, marker="^")}
MCOL = {0: ("#6250d6", "o"), 1: ("#e87ba4", "s"), 2: ("#008300", "^")}

# ----------------------------------------------------------------------------- data
train = S.prepare(pd.read_parquet(PATHS["processed"] / "labelled_runs.parquet"))
p = PATHS["processed"] / "minute_features_test.parquet"
if p.exists():
    mt = pd.read_parquet(p)
else:
    extract_test_archive()
    mt = pd.concat([minute_table(load_sensor_table(e)) for e in TEST_EXPERIMENTS], ignore_index=True)
    mt.to_parquet(p, index=False)
test = S.prepare(M.clean_star(M.run_features(M.add_oil(mt))))

scores = pd.read_csv(OUT / "t08_algorithm_scores.csv")
gp = scores[(scores.scheme == "gear_pair") & ~scores.model.isin(["constant", "hours"])].sort_values("MAE_runmax")
top = gp.model.head(3).tolist(); best = top[0]
feats = S.filter_select(train)
print("features:", feats, "\nmodels:", top, "(submission:", best, ")")

# ----------------------------------------------------------------------------- input range check
rows = []
for f in feats:
    lo, hi = train[f].min(), train[f].max()
    for e in TEST_EXPERIMENTS:
        x = test[test.exp == e][f]
        rows.append(dict(feature=f.replace("__ref", ""), test_gear=e, train_min=lo, train_max=hi,
                         test_min=x.min(), test_max=x.max(), runs=len(x),
                         runs_outside=int(((x < lo) | (x > hi)).sum())))
t12 = pd.DataFrame(rows); save_csv(t12.round(3), OUT / "t12_test_input_range.csv", index=False)
print(t12.round(2).to_string(index=False))

# ----------------------------------------------------------------------------- fit + predict
out = test[["exp", "run", "hours", "window", "n_min"]].copy()
for m in top:
    mdl, p = M._fit_predict(m, train, test, feats)
    out[m] = p
    out[m + "_runmax"] = out.assign(v=p).groupby("exp").v.cummax()
out["stage"] = pd.Categorical.from_codes(M.stage(out[best + "_runmax"]), ["healthy", "pit", "spall"])
out["model_spread"] = out[[m + "_runmax" for m in top]].max(axis=1) - out[[m + "_runmax" for m in top]].min(axis=1)
save_csv(out.round(3), OUT / "t13_test_predictions.csv", index=False); print(out.round(2).to_string(index=False))

ex = pd.read_csv(PATHS["data_root"] / "Test" / "example_submission.csv")
ex["run"] = ex.groupby("run_id").cumcount() + 1
sub = ex.drop(columns="metric").merge(out[["exp", "run", best + "_runmax"]], left_on=["run_id", "run"],
                                      right_on=["exp", "run"], how="left")
sub["metric"] = sub[best + "_runmax"].round(3)
save_csv(sub[["run_id", "time", "metric"]], SUB / "submission_DE.csv", index=False)
print("hours vs submission time (max abs diff):",
      round(np.abs(sub.time - out.set_index(["exp", "run"]).loc[list(zip(sub.run_id, sub.run)), "hours"].values).max(), 2))

# ----------------------------------------------------------------------------- importance (held-out gears)
imp = pd.DataFrame({M.MODEL_LABELS[m]: M.held_out_importance(train, feats, m, "gear_pair", n_repeats=100) for m in top})
imp.index = [i.replace("__ref", "") for i in imp.index]
save_csv(imp.round(3), OUT / "t14_importance.csv"); print(imp.round(2))
fig, ax = plt.subplots(figsize=(6.4, 3.2))
y = np.arange(len(imp))
for j, m in enumerate(imp.columns):
    c, mk = MCOL[j]
    ax.barh(y + (j - 1) * 0.26, imp[m], height=0.24, color=c, label=m)
ax.set_yticks(y, imp.index); ax.invert_yaxis(); ax.axvline(0, color=INK, lw=0.8)
ax.set_xlabel("increase in held-out MAE when the feature is shuffled (pp)")
ax.legend(loc="lower right", fontsize=7.5)
ax.set_title("Figure 14. Permutation importance on held-out gears (leave-gear-pair-out)", loc="left", fontsize=9.5)
fig.tight_layout(); fig.savefig(OUT / "fig14_importance.png"); plt.close(fig)

# ----------------------------------------------------------------------------- Figure 15: test inputs vs training range
fig, axes = plt.subplots(1, len(feats), figsize=(3 * len(feats), 3.2), sharey=False)
for ax, f in zip(np.atleast_1d(axes), feats):
    for e in EXPERIMENTS:
        g = train[train.exp == e]; ax.plot(g.hours, g[f], "-o", color=EXP_COLORS[e], ms=3, lw=1, alpha=0.8, label=f"Exp-{e}")
    for e in TEST_EXPERIMENTS:
        g = test[test.exp == e]; ax.plot(g.hours, g[f], "--", lw=1.2, ms=4, label=f"Exp-{e} (test)", **TEST_STYLE[e])
    ax.axhspan(train[f].min(), train[f].max(), color="#f0efec", zorder=0, lw=0)
    ax.set_title(f.replace("__ref", "") + " / run 1", loc="left", fontsize=9); ax.set_xlabel("operating hours")
np.atleast_1d(axes)[0].legend(fontsize=6.5, loc="best")
fig.suptitle("Figure 15. Selected inputs of the test gears (black/grey, dashed) against the training gears; shaded = training range",
             x=0.01, ha="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig15_test_inputs.png"); plt.close(fig)

# ----------------------------------------------------------------------------- Figure 16: test predictions
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for ax, e in zip(axes, TEST_EXPERIMENTS):
    for tr in EXPERIMENTS:
        g = train[train.exp == tr]; ax.plot(g.hours, g.label_pct, "-", color=EXP_COLORS[tr], lw=2, alpha=0.25)
    g = out[out.exp == e]
    for j, m in enumerate(top):
        c, mk = MCOL[j]
        ax.plot(g.hours, g[m + "_runmax"], "-" + mk, color=c, ms=4, lw=1.6 if m == best else 1,
                label=M.MODEL_LABELS[m] + (" (submission)" if m == best else ""))
    for c in M.STAGE_CUTS:
        ax.axhline(c, color=MUTED, lw=0.7, ls=":")
    short = g[g.window != "steady"]
    for h in short.hours:
        ax.axvline(h, color=MUTED, lw=0.6, ls="--", alpha=0.6)
    ax.set_title(f"Exp-{e} (test, no labels)" + ("  dashed lines: runs < 10 steady min" if len(short) else ""), loc="left", fontsize=9)
    ax.set_xlabel("operating hours")
axes[0].set_ylabel("predicted worst-tooth pit ratio (%)"); axes[0].legend(loc="upper left", fontsize=7.5)
axes[1].text(0.99, 0.03, "faint lines: labels of training gears A, B, C, F", transform=axes[1].transAxes, ha="right",
             fontsize=7, color=INK2)
fig.suptitle("Figure 16. Test-gear predictions (running max) of the three best CV models", x=0.01, ha="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig16_test_predictions.png"); plt.close(fig)
print("written to", OUT, "and", SUB / "submission_DE.csv")
