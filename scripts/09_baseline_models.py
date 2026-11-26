"""First run-level models: baselines + three regressors, held-out-gear validation,
permutation importance, and predictions for the test experiments D and E.

Usage: python scripts/09_baseline_models.py
Writes reports/figures/baseline/tab5_scores.csv, tab6_per_gear.csv, tab7_sensitivity.csv,
       fig4_cv_trajectories.png, fig5_importance.png, fig6_test_predictions.png,
       reports/baseline/submission_DE.csv
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from gearphm.config import PATHS, EXPERIMENTS, TEST_EXPERIMENTS, save_csv
from gearphm.features import load_minute_table
from gearphm import models as M
from gearphm.plotting import apply_style, INK, MUTED, INK2

apply_style()
OUT = PATHS["figures"] / "baseline"; OUT.mkdir(parents=True, exist_ok=True)
SUB = PATHS["project"] / "reports" / "baseline"; SUB.mkdir(parents=True, exist_ok=True)
MODELS = ["constant", "hours", "ridge", "gbm", "gpr"]
NAMES = {"constant": "B0 constant (mean)", "hours": "B1 hours only (isotonic)", "ridge": "M1 Ridge",
         "gbm": "M2 monotone GBM", "gpr": "M3 GPR"}
# model series use categorical slots 7, 5, 6 (experiments own slots 1-4); marker + line style as 2nd cue
STYLE = {"ridge": dict(color="#6250d6", marker="o", ls="-"), "gbm": dict(color="#e87ba4", marker="s", ls="-"),
         "gpr": dict(color="#008300", marker="^", ls="-"), "hours": dict(color=MUTED, marker="", ls="--")}

lab = pd.read_parquet(PATHS["processed"] / "training_table_runs.parquet")
df = M.build_dataset(load_minute_table(), lab)
test = M.build_dataset(pd.read_parquet(PATHS["processed"] / "minute_features_test.parquet"))
F = M.FEATURES

# ----------------------------------------------------------------------------- cross-validation
preds = pd.concat([M.cross_validate(df, F, MODELS, s) for s in M.SCHEMES], ignore_index=True)
save_csv(preds, OUT / "cv_predictions.csv", index=False)
rows = []
for s, g in preds.groupby("scheme"):
    for col, post in (("pred_raw", "raw"), ("pred", "running max")):
        sc = M.score(g, col=col).xs("all", level="exp")
        for mname, r in sc.iterrows():
            rows.append({"scheme": s, "post": post, "model": NAMES[mname], **r.round(3).to_dict()})
tab5 = pd.DataFrame(rows); save_csv(tab5, OUT / "tab5_scores.csv", index=False)
print(tab5[tab5.post == "running max"].to_string())
print(tab5[(tab5.post == "raw") & (tab5.scheme == "gear_pair")].to_string())

per = M.score(preds[preds.scheme == "gear_pair"]).reset_index()
per = per[per.exp != "all"].pivot(index="model", columns="exp", values="MAE").round(2)
per.index = [NAMES[i] for i in per.index]; save_csv(per, OUT / "tab6_per_gear_mae.csv"); print(per)

# sensitivity: drop Exp-A (120 ft-lbf) from training, as the winning team did; folds B, C, F
rows = []
for excl in ((), ("A",)):
    p = M.cross_validate(df[df.exp != "A"] if excl else df, F, ["ridge", "gbm", "gpr"], "loeo", exclude_train=excl)
    p = p[p.exp != "A"]
    sc = M.score(p).xs("all", level="exp")
    for mname, r in sc.iterrows():
        rows.append({"training gears": "B, C, F" if excl else "A, B, C, F (minus held-out)",
                     "model": NAMES[mname], "MAE": round(r.MAE, 2), "MSE": round(r.MSE, 1)})
tab7 = pd.DataFrame(rows); save_csv(tab7, OUT / "tab7_sensitivity.csv", index=False); print(tab7)

# ----------------------------------------------------------------------------- Figure 4: held-out trajectories
p = preds[preds.scheme == "gear_pair"]
fig, axes = plt.subplots(1, 4, figsize=(11, 3.1), sharey=True)
for ax, e in zip(axes, EXPERIMENTS):
    g = df[df.exp == e]
    ax.plot(g.hours, g.label_pct, "-o", color=INK, lw=2, ms=4, zorder=5)
    for mname in ["hours", "ridge", "gbm", "gpr"]:
        q = p[(p.exp == e) & (p.model == mname)]; s = STYLE[mname]
        ax.plot(q.hours, q.pred, ls=s["ls"], marker=s["marker"], color=s["color"], ms=3.5, lw=1.3)
    for y in M.STAGE_CUTS: ax.axhline(y, color=MUTED, lw=0.7, ls=":")
    held = "B+C" if e in ("B", "C") else e
    ax.set_title(f"Exp-{e} (held out: {held})", loc="left"); ax.set_xlabel("operating hours")
axes[0].set_ylabel("max pit-area ratio (%)")
h = [Line2D([0], [0], color=INK, lw=2, marker="o", ms=4, label="label (image)")] + \
    [Line2D([0], [0], color=STYLE[m]["color"], ls=STYLE[m]["ls"], marker=STYLE[m]["marker"], ms=3.5, label=NAMES[m])
     for m in ["hours", "ridge", "gbm", "gpr"]]
fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(OUT / "fig4_cv_trajectories.png"); plt.close(fig)

# ----------------------------------------------------------------------------- Figure 5: importance
imp = pd.DataFrame({m: M.held_out_importance(df, F, m, "gear_pair") for m in ["ridge", "gbm", "gpr"]})
imp = imp.loc[imp.mean(axis=1).sort_values().index]; save_csv(imp.round(3), OUT / "tab8_importance.csv")
fig, ax = plt.subplots(figsize=(6.2, 3.4))
y = np.arange(len(imp)); hgt = 0.26
for k, m in enumerate(["ridge", "gbm", "gpr"]):
    ax.barh(y + (k - 1) * hgt, imp[m], height=hgt - 0.03, color=STYLE[m]["color"], label=NAMES[m])
ax.axvline(0, color=INK2, lw=0.8)
ax.set_yticks(y, [c.replace("__ref", " / run 1") for c in imp.index]); ax.grid(axis="y", visible=False)
ax.set_xlabel("increase in held-out MAE when shuffled (percentage points)")
ax.legend(loc="upper left")
fig.tight_layout(); fig.savefig(OUT / "fig5_importance.png"); plt.close(fig)
print(imp.round(3))

# ----------------------------------------------------------------------------- test predictions D, E
final = {}
for mname in ["ridge", "gbm", "gpr"]:
    signs = M.feature_signs(df, F) if mname == "gbm" else None
    final[mname] = M.make_model(mname, signs, F).fit(df[F].values, df[M.LABEL].values)
hours_model = M.make_model("hours").fit(None, df[M.LABEL].values, hours=df.hours.values)
tp = test[["exp", "run", "hours", "window"]].copy()
for mname, mdl in final.items():
    tp[mname] = mdl.predict(test[F].values)
tp["hours_bl"] = hours_model.predict(None, hours=test.hours.values)
gpr = final["gpr"]; Xt = gpr[:-1].transform(test[F].values)
_, tp["gpr_std"] = gpr[-1].predict(Xt, return_std=True)
for c in ["ridge", "gbm", "gpr", "hours_bl"]:
    tp[c + "_post"] = tp.groupby("exp")[c].cummax()
save_csv(tp.round(3), OUT / "test_predictions.csv", index=False); print(tp.round(2).to_string())

fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.1), sharey=True)
for ax, e in zip(axes, TEST_EXPERIMENTS):
    g = tp[tp.exp == e]
    ax.fill_between(g.hours, g.gpr_post - 2 * g.gpr_std, g.gpr_post + 2 * g.gpr_std, color=STYLE["gpr"]["color"],
                    alpha=0.12, lw=0)
    for mname, col in (("hours", "hours_bl_post"), ("ridge", "ridge_post"), ("gbm", "gbm_post"), ("gpr", "gpr_post")):
        s = STYLE[mname]; ax.plot(g.hours, g[col], ls=s["ls"], marker=s["marker"], color=s["color"], ms=3.5, lw=1.3)
    for yv in M.STAGE_CUTS: ax.axhline(yv, color=MUTED, lw=0.7, ls=":")
    ax.set_title(f"Exp-{e} (test, no labels)", loc="left"); ax.set_xlabel("operating hours")
axes[0].set_ylabel("predicted max pit-area ratio (%)")
h = [Line2D([0], [0], color=STYLE[m]["color"], ls=STYLE[m]["ls"], marker=STYLE[m]["marker"], ms=3.5, label=NAMES[m])
     for m in ["hours", "ridge", "gbm", "gpr"]] + \
    [plt.Rectangle((0, 0), 1, 1, color=STYLE["gpr"]["color"], alpha=0.12, label="M3 GPR ± 2 std")]
fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(OUT / "fig6_test_predictions.png"); plt.close(fig)

# submission in the organiser's format (rows matched by run order); chosen model = best pooled MAE
best = (tab5[(tab5.scheme == "gear_pair") & (tab5.post == "running max") & tab5.model.str.startswith("M")]
        .sort_values("MAE").iloc[0].model)
key = {v: k for k, v in NAMES.items()}[best]
ex = pd.read_csv(PATHS["data_root"] / "Test" / "example_submission.csv")
ex["run"] = ex.groupby("run_id").cumcount() + 1
sub = ex.merge(tp[["exp", "run", key + "_post"]], left_on=["run_id", "run"], right_on=["exp", "run"], how="left")
sub["metric"] = sub[key + "_post"].round(3)
save_csv(sub[["run_id", "time", "metric"]], SUB / "submission_DE.csv", index=False)
print("submission model:", best); print(sub[["run_id", "time", "metric"]].to_string())
