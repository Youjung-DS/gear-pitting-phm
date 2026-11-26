"""Step 3: four machine-learning algorithms on the features of step 2, compared by the challenge metric.

Algorithms (one per model family, each with a reason, see ALGO_REASON):
  Ridge regression, random forest, gradient boosting with monotone constraints, Gaussian process.
Baselines: constant (training mean) and operating hours only.
Metric: MSE between predicted and image-derived worst-tooth pit ratio per run, the PHM 2026 Data
  Challenge leaderboard metric; here against our own label, which is on the 0-1 scale.
Validation: leave one gear pair out (A | B+C | F) as the main design, leave one experiment out as
  the second; every learned step is fitted on the training gears only; predictions are made
  non-decreasing within a gear (running maximum).
Test: the best algorithm (lowest leave-gear-pair-out MSE) is refitted on all four gears and applied
  to test gears D and E, whose labels are not released.

Outputs (reports/figures/analysis/)
  s3_t1_scores.csv, s3_t2_per_gear.csv, s3_t3_vs_baseline.csv, s3_t4_importance.csv, s3_t5_test_predictions.csv
  s3_fig1_algorithms.png, s3_fig2_trajectories.png, s3_fig3_parity.png, s3_fig4_importance.png, s3_fig5_test.png
  reports/analysis/submission_DE.csv, reports/analysis/submission.csv (same content, the name the scorer requires)

Usage: python scripts/22_step3_models.py     (needs steps 1-2; about 1 minute)
"""
import json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gearphm.config import PATHS, EXPERIMENTS, TEST_EXPERIMENTS, save_csv
from gearphm.plotting import apply_style, EXP_COLORS, INK, INK2, MUTED
from gearphm import engineering as E, labels as L, models as M

apply_style()
OUT = PATHS["figures"] / "analysis"
SUB = PATHS["figures"].parent / "analysis"; SUB.mkdir(parents=True, exist_ok=True)
LABEL = L.LABEL                      # worst-tooth pit-area ratio on the 0-1 scale
ALGOS = ["ridge", "rf", "gbm", "gpr"]
NAME = {"constant": "Constant (mean)", "hours": "Hours only", "ridge": "Ridge regression", "rf": "Random forest",
        "gbm": "Gradient boosting", "gpr": "Gaussian process"}
STYLE = {"ridge": ("#6250d6", "o"), "rf": ("#008300", "^"), "gbm": ("#e34948", "s"), "gpr": ("#eb6834", "D")}
ALGO_REASON = {
    "ridge": "Simplest model: a weighted sum of the features with a penalty on large weights. Few parameters, "
             "so it can be fitted on 20 runs; readable; can predict beyond the training range.",
    "rf": "Average of many decision trees: handles threshold-like behaviour (flat for many runs, then a jump), "
          "ignores uninformative features, needs almost no tuning. Used for gear pitting by Kundu et al. (2020).",
    "gbm": "Trees built one after another, each correcting the last; constrained so that every feature can only "
           "push the prediction in its physically observed direction. Usually the strongest family on tabular data.",
    "gpr": "Similarity-based regression that returns an uncertainty with each prediction. Used by a challenge "
           "winner (Vaerenberg & Vieira de Sousa, 2026).",
}

df = pd.read_parquet(PATHS["processed"] / "analysis_runs.parquet")
test = pd.read_parquet(PATHS["processed"] / "analysis_runs_test.parquet")
choice = json.load(open(OUT / "s2_choice.json"))
grid = pd.read_csv(OUT / "s2_cv_grid.csv")
FEATS = E.feature_names()
method = choice["method"]
feats_of = lambda tr=None: FEATS if method == "all" else choice["compact_features"]
print("feature set:", choice["method_name"], "| compact alternative:", choice["compact_method_name"])

# ----------------------------------------------------------------------------- scores
def block(meth):
    g = grid[grid.method.isin([meth, "baseline"])]
    rows = []
    for (scheme, a), x in g.groupby(["scheme", "model"]):
        m = M.challenge_metrics(x, label=LABEL); _, lo, hi = M.bootstrap_mse(x, label=LABEL)
        rows.append({"scheme": scheme, "model": a, **m.to_dict(), "MSE_lo": lo, "MSE_hi": hi,
                     "MSE_no_running_max": M.challenge_metrics(x, "pred_raw", LABEL).MSE})
    return pd.DataFrame(rows)


sc = block(method)
gp = sc[sc.scheme == "gear_pair"].set_index("model"); lo = sc[sc.scheme == "loeo"].set_index("model")
order = gp.MSE.sort_values().index.tolist()
t1 = pd.DataFrame({"algorithm": [NAME[a] for a in order], "MSE": gp.loc[order, "MSE"].values,
                   "95% interval": [f"{gp.loc[a, 'MSE_lo']:.5f}-{gp.loc[a, 'MSE_hi']:.5f}" for a in order],
                   "RMSE": gp.loc[order, "RMSE"].values, "MAE": gp.loc[order, "MAE"].values,
                   "Spearman": gp.loc[order, "Spearman"].values,
                   "MSE, last run of each gear": gp.loc[order, "MSE_last_run"].values,
                   "MSE, earlier runs": gp.loc[order, "MSE_earlier_runs"].values,
                   "MSE, leave one experiment out": lo.loc[order, "MSE"].values}, index=order)
sc2 = block(choice["compact_method"]); gp2 = sc2[sc2.scheme == "gear_pair"].set_index("model")
t1[f"MSE with the compact set ({choice['compact_method_name']})"] = [gp2.loc[a, "MSE"] if a in ALGOS else np.nan for a in order]
save_csv(t1.round(6), OUT / "s3_t1_scores.csv", index=False); print(t1.round(5).to_string(index=False))
best = [a for a in order if a in ALGOS][0]
print("best algorithm:", NAME[best])

P = grid[(grid.scheme == "gear_pair") & grid.method.isin([method, "baseline"])].copy()
P["se"] = (P.pred - P[LABEL]) ** 2
t2 = P.pivot_table(index="model", columns="exp", values="se", aggfunc="mean").loc[order]
t2["all runs"] = gp.loc[order, "MSE"]; t2.index = [NAME[a] for a in order]; t2.index.name = "algorithm"
save_csv(t2.round(6), OUT / "s3_t2_per_gear.csv"); print(t2.round(5).to_string())

# paired comparison with the baselines: difference in squared error on the same held-out runs
rows = []
rng = np.random.default_rng(0)
for a in ALGOS:
    for b in ["constant", "hours"]:
        x = P[P.model == a].set_index(["exp", "run"]).se; y = P[P.model == b].set_index(["exp", "run"]).se.reindex(x.index)
        d = (x - y).values; idx = rng.integers(0, len(d), (5000, len(d))); bs = d[idx].mean(axis=1)
        rows.append({"algorithm": NAME[a], "baseline": NAME[b], "MSE algorithm": x.mean(), "MSE baseline": y.mean(),
                     "difference": d.mean(), "95% low": np.percentile(bs, 2.5), "95% high": np.percentile(bs, 97.5),
                     "change (%)": 100 * (x.mean() / y.mean() - 1), "runs better": f"{int((d < 0).sum())}/{len(d)}"})
t3 = pd.DataFrame(rows); save_csv(t3.round(6), OUT / "s3_t3_vs_baseline.csv", index=False); print(t3.round(5).to_string(index=False))

# ----------------------------------------------------------------------------- Figure 1: algorithms
fig, ax = plt.subplots(figsize=(7.6, 3.9))
rev = order[::-1]
for scheme, t, dy, c, mk, lbl in [("gear_pair", gp, 0.14, INK, "o", "leave one gear pair out (main)"),
                                  ("loeo", lo, -0.14, "#2a78d6", "s", "leave one experiment out")]:
    y = np.arange(len(rev)) + dy
    ax.errorbar(t.loc[rev, "MSE"], y, xerr=[t.loc[rev, "MSE"] - t.loc[rev, "MSE_lo"], t.loc[rev, "MSE_hi"] - t.loc[rev, "MSE"]],
                fmt=mk, color=c, ms=5.5, lw=1, label=lbl)
    for yy, a in zip(y, rev):
        ax.text(t.loc[a, "MSE_hi"] + 0.02 * gp.MSE_hi.max(), yy, f"{t.loc[a, 'MSE']:.5f}", va="center", fontsize=7.5, color=c)
ax.axvline(gp.loc["constant", "MSE"], color=MUTED, ls=":", lw=1, label="constant baseline (gear pair held out)")
ax.set_yticks(range(len(rev)), [NAME[a] for a in rev]); ax.set_xlim(0, None)
ax.set_xlabel("held-out MSE (label on the 0-1 scale), 95 % bootstrap interval over runs; lower is better")
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=3, fontsize=7.5)
ax.set_title("Figure 10. Four algorithms and two baselines by the challenge metric (all 216 engineered features)"
             if method == "all" else f"Figure 10. Four algorithms and two baselines by the challenge metric ({choice['method_name']})",
             loc="left", fontsize=9.5)
fig.tight_layout(); fig.savefig(OUT / "s3_fig1_algorithms.png"); plt.close(fig)

# ----------------------------------------------------------------------------- Figure 2: held-out trajectories
fig, axes = plt.subplots(1, 4, figsize=(12.4, 3.6), sharey=True)
for ax, e in zip(axes, EXPERIMENTS):
    g = P[P.exp == e]
    l_ = g[g.model == "constant"].sort_values("run")
    ax.plot(l_.hours, l_[LABEL], "-", color=INK, lw=3.5, alpha=0.22, label="label (measured)")
    ax.plot(l_.hours, l_.pred, ":", color=MUTED, lw=1.2, label="constant baseline")
    for a in ALGOS:
        x = g[g.model == a].sort_values("run"); c, mk = STYLE[a]
        ax.plot(x.hours, x.pred, "-" + mk, color=c, ms=3.5, lw=1.8 if a == best else 0.9, alpha=1 if a == best else 0.75,
                label=NAME[a] + (" (best)" if a == best else ""))
    ax.set_title(f"held-out Exp-{e}", loc="left"); ax.set_xlabel("operating hours")
axes[0].set_ylabel("worst-tooth pit ratio (0-1)"); axes[0].legend(loc="upper left", fontsize=6.8)
fig.suptitle("Figure 11. Predictions for each gear when it is held out of training (leave-gear-pair-out, running maximum)",
             x=0.01, ha="left", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / "s3_fig2_trajectories.png"); plt.close(fig)

# ----------------------------------------------------------------------------- Figure 3: parity for the four algorithms
fig, axes = plt.subplots(1, 4, figsize=(12.4, 3.5), sharex=True, sharey=True)
for ax, a in zip(axes, [x for x in order if x in ALGOS]):
    g = P[P.model == a]
    for e in EXPERIMENTS:
        x = g[g.exp == e].sort_values("run")
        ax.plot(x[LABEL].iloc[:-1], x.pred.iloc[:-1], "o", color=EXP_COLORS[e], ms=4.5, label=f"Exp-{e}")
        ax.plot(x[LABEL].iloc[-1], x.pred.iloc[-1], "*", color=EXP_COLORS[e], ms=12)
    ax.plot([0.12, 0.52], [0.12, 0.52], color=MUTED, lw=0.8)
    ax.set_title(f"{NAME[a]}: MSE {gp.loc[a, 'MSE']:.5f}", loc="left", fontsize=9); ax.set_xlabel("label (0-1)")
axes[0].set_ylabel("held-out prediction (0-1)"); axes[0].legend(loc="upper left", fontsize=7)
fig.suptitle("Figure 12. Predicted against measured pit ratio on held-out gears; star = last run (spall). "
             "Points below the line are under-predictions.", x=0.01, ha="left", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / "s3_fig3_parity.png"); plt.close(fig)

# ----------------------------------------------------------------------------- importance of the best model (held-out gears)
def group_importance(model, feats, groups, n_rep=30, seed=0):
    """Increase of held-out MSE when all features of a group are shuffled together (gear-pair folds)."""
    rng_ = np.random.default_rng(seed); out = {g: 0.0 for g in groups}; n = 0
    for fold in M.SCHEMES["gear_pair"]:
        te = df[df.exp.isin(fold)]; tr = df[~df.exp.isin(fold)]
        mdl, p0 = M._fit_predict(model, tr, te, feats, LABEL)
        y = te[LABEL].values; base = np.mean((p0 - y) ** 2); X = te[feats].values; n += len(te)
        for g, cols in groups.items():
            j = [feats.index(c) for c in cols if c in feats]
            inc = []
            for _ in range(n_rep):
                Xp = X.copy(); Xp[:, j] = Xp[rng_.permutation(len(Xp))][:, j]
                inc.append(np.mean((np.ravel(mdl.predict(Xp)) - y) ** 2) - base)
            out[g] += np.mean(inc) * len(te)
    return pd.Series(out) / n


F_ = feats_of()
by_channel = group_importance(best, F_, {c: [f for f in F_ if E.split(f)[0] == c] for c in E.CHANNELS if any(E.split(f)[0] == c for f in F_)})
by_stat = group_importance(best, F_, {E.STATS[s]: [f for f in F_ if E.split(f)[1] == s] for s in E.STATS if any(E.split(f)[1] == s for f in F_)})
t4 = pd.concat([by_channel.rename("increase in held-out MSE").to_frame().assign(group="channel"),
                by_stat.rename("increase in held-out MSE").to_frame().assign(group="statistic")]).sort_values(
    ["group", "increase in held-out MSE"], ascending=[True, False])
t4.index.name = "name"; save_csv(t4.round(6), OUT / "s3_t4_importance.csv")
fig, (a0, a1) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
c_ = by_channel.sort_values(ascending=False).head(12)[::-1]
a0.barh(range(len(c_)), c_.values, color="#2a78d6", height=0.65); a0.set_yticks(range(len(c_)), c_.index, fontsize=8)
a0.set_title("by channel (all 8 statistics of a channel shuffled together), top 12", loc="left", fontsize=9)
s_ = by_stat.sort_values()[::1]
a1.barh(range(len(s_)), s_.values, color="#2a78d6", height=0.65); a1.set_yticks(range(len(s_)), s_.index, fontsize=8)
a1.set_title("by run statistic (all channels shuffled together)", loc="left", fontsize=9)
for a in (a0, a1):
    a.axvline(0, color=INK, lw=0.8); a.set_xlabel("increase in held-out MSE (label 0-1)"); a.grid(axis="y", visible=False)
fig.suptitle(f"Figure 13. What the best model ({NAME[best].lower()}) relies on: permutation importance on held-out gears",
             x=0.01, ha="left", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / "s3_fig4_importance.png"); plt.close(fig)
print(by_channel.sort_values(ascending=False).head(8).round(5).to_string()); print(by_stat.sort_values(ascending=False).round(5).to_string())

# ----------------------------------------------------------------------------- test gears D and E
out = test[["exp", "run", "hours", "window", "n_min"]].copy()
for a in ALGOS:
    _, p = M._fit_predict(a, df, test, F_, LABEL)
    out[a] = p; out[a + "_runmax"] = out.assign(v=p).groupby("exp").v.cummax()
lo_, hi_ = df[F_].min(), df[F_].max()
outside = ((test[F_] < lo_) | (test[F_] > hi_))
out["features outside training range (%)"] = (100 * outside.mean(axis=1)).round(1).values
out["predicted stage"] = np.array(["healthy", "pit", "spall"])[M.stage(out[best + "_runmax"], L.STAGE_CUTS)]
t5 = out.rename(columns={a + "_runmax": NAME[a] for a in ALGOS}).drop(columns=ALGOS)
save_csv(t5.round(4), OUT / "s3_t5_test_predictions.csv", index=False); print(t5.round(3).to_string(index=False))

ex = pd.read_csv(PATHS["data_root"] / "Test" / "example_submission.csv")
ex["run"] = ex.groupby("run_id").cumcount() + 1
sub = ex.drop(columns="metric").merge(out[["exp", "run", best + "_runmax"]], left_on=["run_id", "run"], right_on=["exp", "run"], how="left")
sub["metric"] = sub[best + "_runmax"].round(5)                # 0-1 scale
assert sub.metric.notna().all() and len(sub) == len(ex) and (sub.run_id == ex.run_id).all() and (sub.time == ex.time).all()
save_csv(sub[["run_id", "time", "metric"]], SUB / "submission_DE.csv", index=False)
save_csv(sub[["run_id", "time", "metric"]], SUB / "submission.csv", index=False)      # the file name the challenge scorer requires

fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.7), sharey=True)
for ax, e in zip(axes, TEST_EXPERIMENTS):
    for tr in EXPERIMENTS:
        g = df[df.exp == tr]; ax.plot(g.hours, g[LABEL], "-", color=EXP_COLORS[tr], lw=2, alpha=0.22)
    g = out[out.exp == e]
    for a in ALGOS:
        c, mk = STYLE[a]
        ax.plot(g.hours, g[a + "_runmax"], "-" + mk, color=c, ms=4, lw=1.9 if a == best else 0.9, alpha=1 if a == best else 0.7,
                label=NAME[a] + (" (submitted)" if a == best else ""))
    for c in L.STAGE_CUTS:
        ax.axhline(c, color=MUTED, lw=0.7, ls=":")
    ax.set_title(f"Exp-{e} (test gear, label not released)", loc="left", fontsize=9); ax.set_xlabel("operating hours")
axes[0].set_ylabel("predicted worst-tooth pit ratio (0-1)"); axes[0].legend(loc="upper left", fontsize=7.5)
axes[0].text(1, 0.336, "spall 0.33", fontsize=6.5, color=INK2); axes[0].text(1, 0.176, "pit 0.17", fontsize=6.5, color=INK2)
axes[1].text(0.99, 0.03, "faint lines: labels of the training gears A, B, C, F", transform=axes[1].transAxes, ha="right", fontsize=7, color=INK2)
fig.suptitle("Figure 14. Predictions for the test gears D and E (models fitted on all four labelled gears, running maximum)",
             x=0.01, ha="left", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / "s3_fig5_test.png"); plt.close(fig)

pd.DataFrame([{"algorithm": NAME[a], "why it was chosen": ALGO_REASON[a]} for a in ALGOS]).to_csv(OUT / "s3_t0_algorithms.csv", index=False)
json.dump({"best": best, "best_name": NAME[best], "feature_set": choice["method_name"]}, open(OUT / "s3_choice.json", "w"), indent=1)
print("written to", OUT, "and", SUB / "submission_DE.csv")
