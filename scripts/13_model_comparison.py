"""Modelling steps 4 + 6: regression algorithms compared under three cross-validation designs.

Inputs per run: condition indicators chosen by the filter rule of step 3 *inside each training
fold* (ratio to run 1). Target: label in percent. Predictions are made monotone with a causal
running max (damage does not heal); scores are given before and after it.

Algorithms: baselines (constant mean, isotonic on operating hours) + Ridge, Lasso, PLS, SVR (RBF),
kNN, random forest, monotone gradient boosting, Gaussian process.
CV designs: gear_pair  hold out A | B+C | F (main; B and C are the same gear pair)
            loeo       hold out A | B | C | F
            random5    5-fold over runs, 10 repeats (ignores the gear: tests whether that is optimistic)

Outputs (reports/figures/modeling/)
  cv_predictions.csv, t08_algorithm_scores.csv, t09_per_gear_mae.csv
  fig10_algorithm_comparison.png, fig11_cv_trajectories.png, fig12_parity.png

Usage: python scripts/13_model_comparison.py   (needs step 2)
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from gearphm.config import PATHS, EXPERIMENTS, save_csv
from gearphm.plotting import apply_style, EXP_COLORS, INK2, MUTED, INK
from gearphm import models as M, selection as S

apply_style()
OUT = PATHS["figures"] / "modeling"; OUT.mkdir(parents=True, exist_ok=True)
df = S.prepare(pd.read_parquet(PATHS["processed"] / "labelled_runs.parquet"))
SEL = S.selector("filter")
MODELS = ["constant", "hours"] + M.MODEL_NAMES
N_REP = 10

# ----------------------------------------------------------------------------- predictions
preds = []
for scheme in ["gear_pair", "loeo"]:
    for m in MODELS:
        preds.append(M.cv_predict(df, m, SEL, scheme))
for rep in range(N_REP):
    for m in MODELS:
        preds.append(M.cv_predict(df, m, SEL, "random5", seed=rep).assign(rep=rep))
pred = pd.concat(preds, ignore_index=True)
save_csv(pred, OUT / "cv_predictions.csv", index=False)

# ----------------------------------------------------------------------------- scores
rows = []
for (scheme, m), g in pred.groupby(["scheme", "model"]):
    reps = [g] if scheme != "random5" else [x for _, x in g.groupby("rep")]
    r = {"scheme": scheme, "model": m}
    for col, tag in [("pred_raw", "raw"), ("pred", "runmax")]:
        s = pd.DataFrame([M.metrics(x, col) for x in reps]).mean()
        r.update({f"MAE_{tag}": s.MAE, f"MSE_{tag}": s.MSE, f"Spearman_{tag}": s.Spearman, f"stage_acc_{tag}": s.stage_acc})
    if scheme != "random5":
        _, lo, hi = M.bootstrap_mae(g)
    else:                                   # per-run error averaged over repeats, then bootstrap
        e = g.groupby(["exp", "run"]).apply(lambda x: np.abs(x.pred - x.label_pct).mean(), include_groups=False)
        b = np.random.default_rng(0).choice(e.values, (5000, len(e))).mean(axis=1); lo, hi = np.percentile(b, [2.5, 97.5])
    r.update(MAE_ci_low=lo, MAE_ci_high=hi, n_runs=g[["exp", "run"]].drop_duplicates().shape[0])
    rows.append(r)
t08 = pd.DataFrame(rows)
t08["model_name"] = t08.model.map(M.MODEL_LABELS)
t08 = t08.sort_values(["scheme", "MAE_runmax"])
save_csv(t08.round(3), OUT / "t08_algorithm_scores.csv", index=False)
print(t08[["scheme", "model", "MAE_raw", "MAE_runmax", "MAE_ci_low", "MAE_ci_high", "MSE_runmax",
           "Spearman_runmax", "stage_acc_runmax"]].round(2).to_string(index=False))

gp = pred[pred.scheme == "gear_pair"]
t09 = gp.assign(ae=lambda d: np.abs(d.pred - d.label_pct)).pivot_table(index="model", columns="exp", values="ae", aggfunc="mean")
t09["all"] = gp.assign(ae=lambda d: np.abs(d.pred - d.label_pct)).groupby("model").ae.mean()
t09 = t09.sort_values("all"); t09.index = t09.index.map(M.MODEL_LABELS)
save_csv(t09.round(2), OUT / "t09_per_gear_mae.csv"); print(t09.round(2).to_string())

# ----------------------------------------------------------------------------- Figure 10: algorithm comparison
order = t08[t08.scheme == "gear_pair"].sort_values("MAE_runmax", ascending=False).model.tolist()
st = {"gear_pair": dict(color=INK, marker="o", dy=0.18, label="leave gear pair out (main)"),
      "loeo": dict(color="#2a78d6", marker="s", dy=0.0, label="leave one experiment out"),
      "random5": dict(color=MUTED, marker="D", dy=-0.18, label="random 5-fold over runs (ignores the gear)")}
fig, ax = plt.subplots(figsize=(7.2, 4.6))
for scheme, s in st.items():
    t = t08[t08.scheme == scheme].set_index("model").loc[order]
    y = np.arange(len(order)) + s["dy"]
    ax.errorbar(t.MAE_runmax, y, xerr=[t.MAE_runmax - t.MAE_ci_low, t.MAE_ci_high - t.MAE_runmax], fmt=s["marker"],
                color=s["color"], ms=5, lw=1, capsize=0, mfc="white" if scheme == "random5" else s["color"], label=s["label"])
const = t08[(t08.scheme == "gear_pair") & (t08.model == "constant")].MAE_runmax.iloc[0]
ax.axvline(const, color=MUTED, ls=":", lw=1); ax.text(const + 0.05, -0.6, "constant baseline (gear pair)", fontsize=7, color=INK2)
ax.set_ylim(-0.9, len(order) - 0.5)
ax.set_yticks(range(len(order)), [M.MODEL_LABELS[m] for m in order])
ax.set_xlabel("MAE on held-out runs (percentage points of pit-area ratio), 95 % bootstrap interval")
ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.12), ncol=3, fontsize=7)
ax.set_title("Figure 10. Regression algorithms under three CV designs (in-fold filter selection, running max)",
             loc="left", fontsize=9.5)
fig.tight_layout(); fig.savefig(OUT / "fig10_algorithm_comparison.png"); plt.close(fig)

# ----------------------------------------------------------------------------- Figure 11: held-out trajectories
best = t08[(t08.scheme == "gear_pair") & ~t08.model.isin(["constant", "hours"])].nsmallest(3, "MAE_runmax").model.tolist()
cols = ["#6250d6", "#e87ba4", "#008300"]; mk = ["o", "s", "^"]
fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), sharey=True)
for ax, e in zip(axes, EXPERIMENTS):
    g = gp[gp.exp == e]
    lab = g[g.model == "constant"]
    ax.plot(lab.hours, lab.label_pct, "-", color=INK, lw=3.5, alpha=0.22, label="label (measured)")
    h = g[g.model == "hours"]; ax.plot(h.hours, h.pred, "--", color=MUTED, lw=1, label="hours only")
    for m, c, k in zip(best, cols, mk):
        x = g[g.model == m]; ax.plot(x.hours, x.pred, "-" + k, color=c, ms=3.5, lw=1, label=M.MODEL_LABELS[m])
    ax.set_title(f"held-out Exp-{e}", loc="left"); ax.set_xlabel("operating hours")
axes[0].set_ylabel("pit-area ratio (%)"); axes[0].legend(loc="upper left", fontsize=7)
fig.suptitle("Figure 11. Held-out predictions (gear-pair CV, running max) of the three best algorithms vs the label",
             x=0.01, ha="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig11_cv_trajectories.png"); plt.close(fig)

# ----------------------------------------------------------------------------- Figure 12: parity
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharex=True, sharey=True)
for ax, m in zip(axes, best):
    g = gp[gp.model == m]
    for e in EXPERIMENTS:
        x = g[g.exp == e]; ax.plot(x.label_pct, x.pred, "o", color=EXP_COLORS[e], ms=5, label=f"Exp-{e}")
    ax.plot([10, 52], [10, 52], color=MUTED, lw=0.8)
    for c in M.STAGE_CUTS:
        ax.axvline(c, color=MUTED, lw=0.6, ls=":"); ax.axhline(c, color=MUTED, lw=0.6, ls=":")
    s = M.metrics(g)
    ax.set_title(f"{M.MODEL_LABELS[m]}: MAE {s.MAE:.2f}, rho {s.Spearman:.2f}", loc="left", fontsize=9)
    ax.set_xlabel("label (%)")
axes[0].set_ylabel("held-out prediction (%)"); axes[0].legend(loc="upper left", fontsize=7)
fig.suptitle("Figure 12. Predicted vs measured worst-tooth pit ratio on held-out gears (dotted = stage thresholds)",
             x=0.01, ha="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig12_parity.png"); plt.close(fig)
print("best:", best, "\nwritten to", OUT)
