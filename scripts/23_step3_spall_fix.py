"""Step 3, model update: fix the under-predicted last (spall) run.

In step 3 the best model (gradient boosting) was within about 0.03 on the earlier runs but about
0.13 too low on the last run of each gear (pit ratio on the 0-1 scale), and those four runs made up three quarters of the MSE.
Three fixes are tested on the best algorithm of step 3, each fitted on the training gears only:

  spall stage   a detector (the k features that separate spall from non-spall runs best in the
                training gears, each with a threshold) switches the prediction to a separate spall
                level (mean label of the training spall runs)
  weighting     spall runs count 2-8 times in the training loss, or the label is log-transformed
  blending      mean of the tree model and a model that can extrapolate (Ridge or Gaussian process)

Main candidates: unchanged, weight x 3, log label, the two blends, spall stage with 3 features, and
spall stage + weight x 3. The other weights and 1 / 5 detector features are shown as sensitivity.
Choice: held-out MSE averaged over both cross-validation designs; among the candidates within 5 % of
the lowest value, the one with the fewest added parts is used. (Differences of a few percent are not
meaningful here: the tree models change by that much when only the unit of the label changes.)

Outputs (reports/figures/analysis/)
  s3b_cv_grid.csv                held-out predictions of every variant (reused unless --force)
  s3b_t1_variants.csv            the fixes compared
  s3b_t2_algorithms.csv          the chosen fix on each of the four algorithms
  s3b_t3_detector.csv            detector features, thresholds and spall level per training set
  s3b_t4_paired.csv              paired bootstrap: updated model against the step-3 model and the baselines
  s3b_t5_per_gear.csv            MSE per held-out gear, before and after
  s3b_t6_test_predictions.csv    test gears D and E, before and after
  s3b_fig1_variants.png, s3b_fig2_trajectories.png, s3b_fig3_detector.png, s3b_fig4_test.png   (Figures 15-18)
  reports/analysis/v2_spall_stage/submission.csv     (step-3 submission stays in reports/analysis/submission.csv)

Usage: python scripts/23_step3_spall_fix.py [--force]     (needs steps 1-3; about 2 minutes)
"""
import json, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gearphm.config import PATHS, EXPERIMENTS, TEST_EXPERIMENTS, save_csv
from gearphm.plotting import apply_style, EXP_COLORS, INK, INK2, MUTED
from gearphm import engineering as E, labels as L, models as M, selection as S, spall as SP

apply_style()
OUT = PATHS["figures"] / "analysis"
SUB = PATHS["figures"].parent / "analysis" / "v2_spall_stage"; SUB.mkdir(parents=True, exist_ok=True)
LABEL = L.LABEL                      # worst-tooth pit-area ratio on the 0-1 scale
SCHEMES = ["gear_pair", "loeo"]
ALGOS = ["ridge", "rf", "gbm", "gpr"]
NAME = {"constant": "Constant (mean)", "hours": "Hours only", "ridge": "Ridge regression", "rf": "Random forest",
        "gbm": "Gradient boosting", "gpr": "Gaussian process"}
CANDIDATES = ["plain", "w3", "log", "blend_ridge", "blend_gpr", "det3", "det3_w3"]      # the rest is sensitivity
PARTS = {"plain": 0, "w3": 1, "log": 1, "blend_ridge": 1, "blend_gpr": 1, "det3": 1, "det3_w3": 2}     # parts added to the step-3 model
TOL = 0.05
OLD, NEW = "#898781", "#e34948"

df = pd.read_parquet(PATHS["processed"] / "analysis_runs.parquet").sort_values(["exp", "run"]).reset_index(drop=True)
test = pd.read_parquet(PATHS["processed"] / "analysis_runs_test.parquet").sort_values(["exp", "run"]).reset_index(drop=True)
choice2 = json.load(open(OUT / "s2_choice.json")); choice3 = json.load(open(OUT / "s3_choice.json"))
FEATS = E.feature_names()
best = choice3["best"]
select = S.method("all", FEATS, LABEL) if choice2["method"] == "all" else (lambda tr: choice2["compact_features"])
F_ = list(select(df))
base = pd.read_csv(OUT / "s2_cv_grid.csv"); base = base[base.method == "baseline"]

# ----------------------------------------------------------------------------- held-out predictions
P_GRID = OUT / "s3b_cv_grid.csv"
if P_GRID.exists() and "--force" not in sys.argv:
    grid = pd.read_csv(P_GRID)
else:
    preds = []
    for scheme in SCHEMES:
        for v, (_, _, kw) in SP.VARIANTS.items():
            preds.append(M.cv_predict(df, best, select, scheme, label=LABEL, fit_predict=SP.variant(**kw)).assign(variant=v))
        for a in ALGOS:
            if a != best:
                for v in ["plain", "det3"]:
                    preds.append(M.cv_predict(df, a, select, scheme, label=LABEL, fit_predict=SP.variant(**SP.VARIANTS[v][2])).assign(variant=v))
        print("done", scheme, flush=True)
    grid = pd.concat(preds, ignore_index=True).drop(columns="features")
    save_csv(grid, P_GRID, index=False)
grid["se"] = (grid.pred - grid[LABEL]) ** 2
grid["last"] = grid.groupby("exp").run.transform("max") == grid.run


def scores(g):
    return M.challenge_metrics(g, label=LABEL)[["MSE", "MSE_last_run", "MSE_earlier_runs", "MAE"]]


# ----------------------------------------------------------------------------- Table 1: variants on the best algorithm
gb = grid[grid.model == best]
rows = []
for v, (name, idea, _) in SP.VARIANTS.items():
    r = {"variant": v, "fix": name, "idea": idea, "role": "candidate" if v in CANDIDATES else "sensitivity"}
    for s in SCHEMES:
        m = scores(gb[(gb.variant == v) & (gb.scheme == s)]); tag = "gear-pair" if s == "gear_pair" else "one-exp-out"
        r.update({f"MSE, {tag}": m.MSE, f"MSE last run, {tag}": m.MSE_last_run, f"MSE earlier runs, {tag}": m.MSE_earlier_runs})
    r["mean of both designs"] = (r["MSE, gear-pair"] + r["MSE, one-exp-out"]) / 2
    rows.append(r)
t1 = pd.DataFrame(rows).set_index("variant")
save_csv(t1.round(6), OUT / "s3b_t1_variants.csv"); print(t1.drop(columns=["idea", "role"]).round(5).to_string())
cand = t1.loc[CANDIDATES, "mean of both designs"]
close = cand[cand <= cand.min() * (1 + TOL)]
chosen = min(close.index, key=lambda v: (PARTS[v], close[v]))            # fewest added parts among the near-ties
print("within 5 % of the lowest mean:", close.round(6).to_dict())
kw = SP.VARIANTS[chosen][2]
print("chosen:", chosen, "-", SP.VARIANTS[chosen][0])

# ----------------------------------------------------------------------------- Table 2: the spall stage on each algorithm
rows = []
for a in ALGOS:
    for v in ["plain", "det3"]:
        for s in SCHEMES:
            g = grid[(grid.model == a) & (grid.variant == v) & (grid.scheme == s)]
            rows.append({"algorithm": NAME[a], "model": a, "variant": v, "scheme": s, **scores(g).to_dict()})
x = pd.DataFrame(rows)
t2 = x.pivot(index="model", columns=["scheme", "variant"], values="MSE").loc[ALGOS]
last2 = x.pivot(index="model", columns=["scheme", "variant"], values="MSE_last_run").loc[ALGOS]
early2 = x.pivot(index="model", columns=["scheme", "variant"], values="MSE_earlier_runs").loc[ALGOS]
t2o = pd.DataFrame({"algorithm": [NAME[a] for a in ALGOS],
                    "MSE before, gear-pair": t2[("gear_pair", "plain")].values, "MSE with spall stage, gear-pair": t2[("gear_pair", "det3")].values,
                    "last run before": last2[("gear_pair", "plain")].values, "last run with spall stage": last2[("gear_pair", "det3")].values,
                    "earlier runs before": early2[("gear_pair", "plain")].values, "earlier runs with spall stage": early2[("gear_pair", "det3")].values,
                    "MSE before, one-exp-out": t2[("loeo", "plain")].values, "MSE with spall stage, one-exp-out": t2[("loeo", "det3")].values},
                   index=ALGOS).sort_values("MSE with spall stage, gear-pair")
save_csv(t2o.round(6), OUT / "s3b_t2_algorithms.csv", index=False); print(t2o.round(5).to_string(index=False))

# ----------------------------------------------------------------------------- Table 3: the detector on every training set
rows = []
sets = [("all four gears (used for the test gears)", "-", df, None)]
for s in SCHEMES:
    for fold, te in M.fold_masks(df, s):
        sets.append((f"without {fold}", s, df[~te], df[te]))
for nm, s, tr, te in sets:
    det = SP.SpallDetector(kw.get("detector_k", 3)).fit(tr, list(select(tr)))
    flagged = "-"
    if te is not None:
        p = det.proba(te)
        flagged = ", ".join(f"{r.exp}{r.run} ({pp:.2f})" for r, pp in zip(te.itertuples(), p) if pp > 0) or "none"
    rows.append({"training set": nm, "design": s, "spall runs in training": int(SP.is_spall(tr[LABEL]).sum()),
                 "detector features (separation score)": "; ".join(f"{E.pretty(r.feature)} ({r.score:.1f})" for r in det.table.itertuples()),
                 "spall level": round(det.level, 3), "held-out runs flagged (share of votes)": flagged})
t3 = pd.DataFrame(rows); save_csv(t3, OUT / "s3b_t3_detector.csv", index=False); print(t3.to_string(index=False))
ho = gb[(gb.variant == chosen) & (gb.scheme == "gear_pair")]
if "p_spall" in ho:
    sp_true = SP.is_spall(ho[LABEL]); hit = ho.p_spall >= 0.5
    print(f"detector, gear-pair folds: {int((hit & sp_true).sum())}/{int(sp_true.sum())} spall runs flagged by a majority, "
          f"{int((hit & ~sp_true).sum())}/{int((~sp_true).sum())} other runs flagged by a majority, "
          f"{int(((ho.p_spall > 0) & ~sp_true).sum())} other runs with at least one vote")

# ----------------------------------------------------------------------------- Table 4: paired bootstrap
rows = []; rng = np.random.default_rng(0)
for s in SCHEMES:
    new = gb[(gb.variant == chosen) & (gb.scheme == s)].set_index(["exp", "run"]).se
    refs = {"Step-3 model (" + NAME[best].lower() + ")": gb[(gb.variant == "plain") & (gb.scheme == s)].set_index(["exp", "run"]).se}
    for b in ["constant", "hours"]:
        g = base[(base.scheme == s) & (base.model == b)]
        refs[NAME[b]] = ((g.pred - g[LABEL]) ** 2).set_axis(pd.MultiIndex.from_frame(g[["exp", "run"]]))
    for nm, ref in refs.items():
        d = (new - ref.reindex(new.index)).values; bs = d[rng.integers(0, len(d), (5000, len(d)))].mean(axis=1)
        rows.append({"design": "gear pair held out" if s == "gear_pair" else "one experiment held out", "compared with": nm,
                     "MSE updated model": new.mean(), "MSE reference": ref.mean(), "difference": d.mean(),
                     "95% low": np.percentile(bs, 2.5), "95% high": np.percentile(bs, 97.5),
                     "change (%)": 100 * (new.mean() / ref.mean() - 1), "runs better": f"{int((d < -1e-9).sum())}/{len(d)}",
                     "runs worse": f"{int((d > 1e-9).sum())}/{len(d)}"})
t4 = pd.DataFrame(rows); save_csv(t4.round(6), OUT / "s3b_t4_paired.csv", index=False); print(t4.round(5).to_string(index=False))

G = gb[gb.scheme == "gear_pair"]
t5 = G[G.variant.isin(["plain", chosen])].pivot_table(index="variant", columns="exp", values="se", aggfunc="mean").loc[["plain", chosen]]
t5["all runs"] = [G[G.variant == v].se.mean() for v in t5.index]
t5.index = ["Step-3 model", "Updated model"]; t5.index.name = "model"
save_csv(t5.round(6), OUT / "s3b_t5_per_gear.csv"); print(t5.round(5).to_string())

# ----------------------------------------------------------------------------- Figure 15: the fixes compared
n = len(G[G.variant == "plain"])
order = t1.sort_values("mean of both designs", ascending=False).index.tolist()
fig, ax = plt.subplots(figsize=(9.6, 4.9))
for i, v in enumerate(order):
    g = G[G.variant == v]; a_ = g[~g["last"]].se.sum() / n; b_ = g[g["last"]].se.sum() / n
    ax.barh(i, a_, color="#9ec5f4", height=0.6, label="from the 27 earlier runs" if i == 0 else None)
    ax.barh(i, b_, left=a_, color="#184f95", height=0.6, label="from the 4 last (spall) runs" if i == 0 else None)
    ax.plot(t1.loc[v, "MSE, one-exp-out"], i, "D", color="#eb6834", ms=5, label="MSE, one experiment held out" if i == 0 else None)
    ax.text((a_ + b_) + 0.012 * t1["MSE, gear-pair"].max(), i, f"{a_ + b_:.5f}", va="center", fontsize=8, color=INK,
            fontweight="bold" if v == chosen else None)
ax.set_yticks(range(len(order)), [SP.VARIANTS[v][0] + ("  (used)" if v == chosen else "") + ("" if v in CANDIDATES else " *") for v in order], fontsize=8.5)
ax.axvline(base[(base.scheme == "gear_pair") & (base.model == "constant")].pipe(lambda g: ((g.pred - g[LABEL]) ** 2).mean()),
           color=MUTED, ls=":", lw=1)
ax.set_xlabel("held-out MSE (label on the 0-1 scale), gear pair held out; bar = what the earlier and the last runs add to it; lower is better")
ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.13), ncol=3, fontsize=7.5); ax.grid(axis="y", visible=False)
ax.set_title(f"Figure 15. Fixes for the last-run under-prediction, on {NAME[best].lower()} (* = sensitivity setting; dotted = constant baseline)",
             loc="left", fontsize=9.5)
fig.tight_layout(); fig.savefig(OUT / "s3b_fig1_variants.png"); plt.close(fig)

# ----------------------------------------------------------------------------- Figure 16: held-out trajectories, before and after
fig, axes = plt.subplots(1, 4, figsize=(12.4, 3.6), sharey=True)
for ax, e in zip(axes, EXPERIMENTS):
    o = G[(G.variant == "plain") & (G.exp == e)].sort_values("run"); u = G[(G.variant == chosen) & (G.exp == e)].sort_values("run")
    ax.plot(o.hours, o[LABEL], "-", color=INK, lw=3.5, alpha=0.22, label="label (measured)")
    ax.plot(o.hours, o.pred, "-o", color=OLD, ms=3.5, lw=1.1, label="step-3 model")
    ax.plot(u.hours, u.pred, "-s", color=NEW, ms=3.8, lw=1.8, label="updated model")
    if "p_spall" in u:
        f = u[u.p_spall > 0]
        ax.plot(f.hours, f.pred, "o", mfc="none", mec=INK, ms=10, mew=1, label="detector votes for spall")
        for r in f.itertuples():
            ax.annotate(f"{r.p_spall:.0%}", (r.hours, r.pred), textcoords="offset points", xytext=(-4, 9), ha="right", fontsize=7, color=INK2)
    eo, eu = o.se.mean(), u.se.mean()
    ax.set_title(f"held-out Exp-{e}: MSE {eo:.5f} → {eu:.5f}", loc="left", fontsize=8.5); ax.set_xlabel("operating hours")
axes[0].set_ylabel("worst-tooth pit ratio (0-1)"); axes[0].legend(loc="upper left", fontsize=6.8)
fig.suptitle("Figure 16. Held-out predictions before and after the update (leave-gear-pair-out, running maximum); "
             "circled runs: share of detector features voting for a spall", x=0.01, ha="left", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / "s3b_fig2_trajectories.png"); plt.close(fig)

# ----------------------------------------------------------------------------- final model on all four gears, test gears
info, p_new = SP.fit_predict(best, df, test, F_, LABEL, **kw)
_, p_old = M._fit_predict(best, df, test, F_, LABEL)
out = test[["exp", "run", "hours", "window", "n_min"]].copy()
out["step-3 model"] = out.assign(v=p_old).groupby("exp").v.cummax()
out["regular part"] = info["regular"]
if "p_spall" in info:
    out["detector votes (share)"] = info["p_spall"]; out["spall level"] = info["detector"].level
out["updated model"] = out.assign(v=p_new).groupby("exp").v.cummax()
out["predicted stage"] = np.array(["healthy", "pit", "spall"])[M.stage(out["updated model"], L.STAGE_CUTS)]
save_csv(out.round(4), OUT / "s3b_t6_test_predictions.csv", index=False); print(out.round(4).to_string(index=False))

ex = pd.read_csv(PATHS["data_root"] / "Test" / "example_submission.csv"); ex["run"] = ex.groupby("run_id").cumcount() + 1
sub = ex.drop(columns="metric").merge(out[["exp", "run", "updated model"]], left_on=["run_id", "run"], right_on=["exp", "run"], how="left")
sub["metric"] = sub["updated model"].round(5)                # 0-1 scale
assert sub.metric.notna().all() and len(sub) == len(ex) and (sub.run_id == ex.run_id).all() and (sub.time == ex.time).all()
save_csv(sub[["run_id", "time", "metric"]], SUB / "submission.csv", index=False)

# ----------------------------------------------------------------------------- Figure 17: the detector (fitted on all four gears)
if "detector" in info:
    det = info["detector"]; tb = det.table
    fig, axes = plt.subplots(1, len(tb), figsize=(4.15 * len(tb), 3.7))
    for ax, r in zip(np.atleast_1d(axes), tb.itertuples()):
        for e in EXPERIMENTS:
            g = df[df.exp == e]; sp_ = SP.is_spall(g[LABEL])
            ax.plot(g.hours, g[r.feature], "-o", color=EXP_COLORS[e], ms=3.5, lw=1, label=f"Exp-{e}")
            ax.plot(g.hours[sp_], g[r.feature][sp_], "*", color=EXP_COLORS[e], ms=13, mec=INK, mew=0.6)
        for e, ls in zip(TEST_EXPERIMENTS, ["--", ":"]):
            g = test[test.exp == e]; ax.plot(g.hours, g[r.feature], ls, color=INK, lw=1.3, marker="x", ms=4, label=f"Exp-{e} (test)")
        ax.axhline(r.sign * r.threshold, color=NEW, lw=1); ax.set_xlabel("operating hours")
        ax.text(0.99, r.sign * r.threshold, "threshold ", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=7, color=NEW)
        ax.set_title(f"{E.pretty(r.feature)}  (separation {r.score:.1f} SD)", loc="left", fontsize=8.5)
    np.atleast_1d(axes)[0].set_ylabel("change from the gear's first run (log ratio)"); np.atleast_1d(axes)[0].legend(loc="upper left", fontsize=6.8)
    fig.suptitle("Figure 17. The spall detector fitted on all four gears: its features, thresholds and the test gears; star = spall run",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / "s3b_fig3_detector.png"); plt.close(fig)

# ----------------------------------------------------------------------------- Figure 18: test gears before and after
fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.7), sharey=True)
for ax, e in zip(axes, TEST_EXPERIMENTS):
    for tr in EXPERIMENTS:
        g = df[df.exp == tr]; ax.plot(g.hours, g[LABEL], "-", color=EXP_COLORS[tr], lw=2, alpha=0.22)
    g = out[out.exp == e]
    ax.plot(g.hours, g["step-3 model"], "-o", color=OLD, ms=3.5, lw=1.1, label="step-3 model (first submission)")
    ax.plot(g.hours, g["updated model"], "-s", color=NEW, ms=4, lw=1.9, label="updated model (second submission)")
    if "detector votes (share)" in g:
        f = g[g["detector votes (share)"] > 0]
        ax.plot(f.hours, f["updated model"], "o", mfc="none", mec=INK, ms=10, mew=1, label="detector votes for spall")
        if len(f):                                                   # label the first flagged run only
            ax.annotate(f"{f['detector votes (share)'].iloc[0]:.0%} of votes, from run {int(f.run.iloc[0])}",
                        (f.hours.iloc[-1], f["updated model"].iloc[-1]), textcoords="offset points", xytext=(10, -2),
                        ha="left", fontsize=7, color=INK2)
    for c in L.STAGE_CUTS:
        ax.axhline(c, color=MUTED, lw=0.7, ls=":")
    ax.set_title(f"Exp-{e} (test gear, label not released)", loc="left", fontsize=9); ax.set_xlabel("operating hours")
axes[0].set_ylabel("predicted worst-tooth pit ratio (0-1)"); axes[0].legend(loc="upper left", fontsize=7.5)
axes[0].text(1, 0.336, "spall 0.33", fontsize=6.5, color=INK2); axes[0].text(1, 0.176, "pit 0.17", fontsize=6.5, color=INK2)
axes[1].text(0.99, 0.09, "faint lines: labels of the training gears A, B, C, F", transform=axes[1].transAxes, ha="right", fontsize=7, color=INK2)
fig.suptitle("Figure 18. Predictions for the test gears D and E before and after the update (running maximum)",
             x=0.01, ha="left", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / "s3b_fig4_test.png"); plt.close(fig)

json.dump({"algorithm": best, "algorithm_name": NAME[best], "variant": chosen, "variant_name": SP.VARIANTS[chosen][0],
           "settings": kw, "candidates": CANDIDATES, "near_ties": close.round(6).to_dict(), "tolerance": TOL},
          open(OUT / "s3b_choice.json", "w"), indent=1)
print("written to", OUT, "and", SUB / "submission.csv")
