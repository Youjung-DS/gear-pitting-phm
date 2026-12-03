"""Method 5: the last run of a gear gets at least a failure level.

Why. Method 4 (script 28) scored 1.495 on test and 0.3688 on validation. With these scores the
organisers' value of E's last run is between 6.9 and 8.5 (Method 4 says 5.1) and D's last run between
5.6 and 8.3. Setting Method 4's numbers again gains almost nothing: its second rule gives one level to
D's runs 7-8 (3 to 6) and to E's last run.

The rule. Every gear in this data was run until a tooth failed, so the last run of a gear is the
failure run. In the four training gears the last run is the spall run in all four. Method 5 gives the
last run of a gear at least the level F.

This rule uses how the tests were run, not a sensor signal. It cannot be used in live monitoring,
where nobody knows that a run is the last one.

    regular part   max(a + b x model output, 0)
    second rule    at least LA             (script 28; only in the versions that keep it)
    spall part     L0 + c x jump size      for runs the spall detector flags
    last run       at least F
    result         running maximum inside a gear

Versions, all calibrated as before on the ten scores (six test, four validation): lowest worst-case
score on test plus validation over all organiser curves that fit the scores.
    1. Method 4's five numbers kept, only F set
    2. no second rule; a, b, L0, c, F set again
    3. second rule kept; all six numbers set again
Method 5 is the version with the fewest parts among those within 5 % of the lowest worst case.

Outputs
  reports/figures/analysis/s9_t1_organiser_ranges.csv   lowest / highest possible organiser value per run
                           s9_t2_error_parts.csv        which runs carry Method 4's score
                           s9_t3_calibration.csv        numbers and score range per version
                           s9_t4_predictions.csv        predictions per version, D, E, G
                           s9_fig1_method5.png          Figure 24
  reports/analysis/v8_last_run_rule/submission.csv, validation_submission.csv    Method 5

Needs the files of scripts 22, 26, 27 and 28. Usage: python scripts/32_method5_last_run_rule.py
"""
import warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

from gearphm.config import PATHS, TEST_EXPERIMENTS, VALIDATION_EXPERIMENTS, save_csv
from gearphm.plotting import apply_style, INK2, MUTED
from gearphm import engineering as E, labels as L, spall as SP, leaderboard as LB

warnings.filterwarnings("ignore")
apply_style()
OUT = PATHS["figures"] / "analysis"
SUB = PATHS["figures"].parent / "analysis"
FEATS = E.feature_names()
rng = np.random.default_rng(0)
metric = lambda p: pd.read_csv(SUB / p).metric.values

# ----------------------------------------------------------------------------- scored uploads (scores reported from the leaderboard)
TEST_UPLOADS = [LB.Upload(metric("submission_DE.csv"), 7.54, 0.005),                       # step-3 model, 0-1 scale
                LB.Upload(np.full(len(metric("submission_DE.csv")), 2.2), 6.411, 0.0005),  # a file with 2.2 in every row
                LB.Upload(metric("v5_label_as_it_is/submission.csv"), 3.573, 0.0005),      # Method 1
                LB.Upload(metric("v5_increase_since_run_1/submission.csv"), 2.583, 0.0005),  # Method 2
                LB.Upload(metric("v6_jump_size_level/submission.csv"), 2.309, 0.0005),     # Method 3
                LB.Upload(metric("v7_second_spall_rule/submission.csv"), 1.495, 0.0005)]   # Method 4
VAL_UPLOADS = [LB.Upload(metric("v5_label_as_it_is/validation_submission.csv"), 7.393, 0.0005),
               LB.Upload(metric("v5_increase_since_run_1/validation_submission.csv"), 10.24, 0.005),
               LB.Upload(metric("v6_jump_size_level/validation_submission.csv"), 0.2742, 0.00005),
               LB.Upload(metric("v7_second_spall_rule/validation_submission.csv"), 0.3688, 0.00005)]
M4_TEST, M4_VAL = 1.495, 0.3688

# ----------------------------------------------------------------------------- data and the model of Methods 2 to 4
P = PATHS["processed"]
df = pd.read_parquet(P / "analysis_runs.parquet").sort_values(["exp", "run"]).reset_index(drop=True)
new = pd.concat([pd.read_parquet(P / "analysis_runs_test.parquet"), pd.read_parquet(P / "analysis_runs_val.parquet")],
                ignore_index=True).sort_values(["exp", "run"]).reset_index(drop=True)
df["label_rel"] = df[L.LABEL] - df.groupby("exp")[L.LABEL].transform("first")
last = (df.groupby("exp").run.transform("max") == df.run).values
cut = (df.loc[last, "label_rel"].min() + df.loc[~last, "label_rel"].max()) / 2
info, _ = SP.fit_predict("gpr", df, new, FEATS, "label_rel", detector_k=3, cut=cut)
det = info["detector"]
reg, votes, jump = info["regular"], info["p_spall"], det.jump_size(new)
exp = new.exp.values
gear = pd.factorize(exp)[0]
is_test, is_val = new.exp.isin(TEST_EXPERIMENTS).values, new.exp.isin(VALIDATION_EXPERIMENTS).values
GT = [list(np.flatnonzero(exp[is_test] == e)) for e in TEST_EXPERIMENTS]
GV = [list(np.flatnonzero(exp[is_val] == e)) for e in VALIDATION_EXPERIMENTS]
s8 = pd.read_csv(OUT / "s8_t5_predictions.csv")                                           # the second rule of script 28
assert (s8.exp.values == exp).all() and (s8.run.values == new.run.values).all()
second = s8["second rule"].values.astype(float)
last_new = (new.groupby("exp").run.transform("max") == new.run).values.astype(float)
print(f"training gears: the last run is above the spall cut ({cut:.3f}) in {int((df.label_rel[last] > cut).sum())} of {int(last.sum())},",
      f"an earlier run in {int((df.label_rel[~last] > cut).sum())} of {int((~last).sum())}")

# ----------------------------------------------------------------------------- 1. what the ten scores say about the organisers' values
curT = LB.consistent_curves(TEST_UPLOADS, GT, seed=1); curV = LB.consistent_curves(VAL_UPLOADS, GV, seed=2)
t1 = new[["exp", "run", "hours"]].copy()
t1["lowest possible"] = np.r_[curT.min(0), curV.min(0)]; t1["highest possible"] = np.r_[curT.max(0), curV.max(0)]
t1["Method 4 (uploaded)"] = np.r_[TEST_UPLOADS[-1].values, VAL_UPLOADS[-1].values]
save_csv(t1.round(2), OUT / "s9_t1_organiser_ranges.csv", index=False)
print("\norganisers' values that fit the ten scores (not negative, not decreasing inside a gear)")
for e, g in t1.groupby("exp"):
    print(f"  {e} lowest  ", " ".join(f"{x:5.1f}" for x in g["lowest possible"])); print(f"  {e} highest ", " ".join(f"{x:5.1f}" for x in g["highest possible"]))

PARTS = [("test", "D, runs 1-8", GT[0][:-1]), ("test", "D, last run", GT[0][-1:]), ("test", "E, runs 1-8", GT[1][:8]),
         ("test", "E, runs 9-11", GT[1][8:11]), ("test", "E, last run", GT[1][11:]),
         ("validation", "G, runs 1-15", GV[0][:-1]), ("validation", "G, last run", GV[0][-1:])]
rows = []
for which, name, idx in PARTS:
    z, up, grp, cur, s = (TEST_UPLOADS[-1].values, TEST_UPLOADS, GT, curT, M4_TEST) if which == "test" else (VAL_UPLOADS[-1].values, VAL_UPLOADS, GV, curV, M4_VAL)
    lo, hi = LB.part_range(z, idx, up, grp, cur, starts=20)
    rows.append({"method": "Method 4", "data": which, "score": s, "runs": name, "part of the score, lowest": lo, "part of the score, highest": hi})
t2 = pd.DataFrame(rows); save_csv(t2.round(2), OUT / "s9_t2_error_parts.csv", index=False)
print("\nwhich runs carry Method 4's score\n" + t2.round(2).to_string(index=False))

# ----------------------------------------------------------------------------- 2. Method 5 and its calibration
def build(a, b, L0, c, LA, F):
    z = np.maximum(a + b * reg, 0)
    z = np.maximum(z, second * LA)
    z = z + votes * (np.maximum(z, L0 + c * jump) - z)
    z = np.maximum(z, last_new * F)
    for g in np.unique(gear): z[gear == g] = np.maximum.accumulate(z[gear == g])
    return z

def worst(par):
    z = build(*par)
    return ((z[is_test] - curT) ** 2).mean(1).max() + ((z[is_val] - curV) ** 2).mean(1).max()

LOW, HIGH = np.array([-8, 20, 0, 0, 1.0, 5.0]), np.array([0, 110, 9, 6, 9.0, 9.0])      # search limits for a, b, L0, c, LA, F

def calibrate(free, base, starts=40):
    """Set the numbers with index in `free` (a, b, L0, c, LA, F = 0..5); the others stay at `base`."""
    free = np.array(free)
    def f(x):
        p = np.array(base, float); p[free] = x
        return worst(p) + 100 * (np.maximum(LOW[free] - x, 0).sum() + np.maximum(x - HIGH[free], 0).sum())
    best = None
    for t in range(starts):
        x0 = np.array(base, float)[free] if t == 0 else rng.uniform(LOW[free], HIGH[free])
        r = minimize(f, x0, method="Nelder-Mead", options={"maxiter": 6000, "xatol": 1e-3, "fatol": 1e-4})
        if best is None or r.fun < best.fun: best = r
    p = np.array(base, float); p[free] = best.x
    return list(p)

s8c = pd.read_csv(OUT / "s8_t4_calibration.csv")
M4 = list(s8c.loc[s8c.variant.str.startswith("Method 4"), ["a", "b", "L0", "c", "LA"]].iloc[0].astype(float))
no_second = list(M4[:4]) + [0.0, 7.0]
VARIANTS = {"Method 4 (uploaded)": (M4 + [0.0], 5),                                       # name: (numbers, number of parts)
            "Method 4 + last-run rule, only its level set": (calibrate([5], M4 + [7.0], starts=10), 6),
            "last-run rule, no second rule, five numbers set again": (calibrate([0, 1, 2, 3, 5], no_second), 5),
            "last-run rule and second rule, six numbers set again": (calibrate([0, 1, 2, 3, 4, 5], M4 + [7.0]), 6)}
rows = []; pred = new[["exp", "run", "hours"]].copy()
pred["detector votes"] = votes; pred["jump size"] = jump.round(3); pred["second rule"] = second.astype(bool); pred["last run"] = last_new.astype(bool)
for name, (par, n_parts) in VARIANTS.items():
    z = build(*par); pred[name] = z
    tl, th = LB.score_range(z[is_test], TEST_UPLOADS, GT, curT); vl, vh = LB.score_range(z[is_val], VAL_UPLOADS, GV, curV)
    rows.append({"variant": name, "a": par[0], "b": par[1], "L0": par[2], "c": par[3], "LA": par[4], "F": par[5], "parts": n_parts,
                 "test score, lowest": tl, "test score, highest": th, "validation score, lowest": vl, "validation score, highest": vh})
t3 = pd.DataFrame(rows)
t3["worst case, test + validation"] = t3["test score, highest"] + t3["validation score, highest"]
cand = t3.iloc[1:]
near = cand[cand["worst case, test + validation"] <= 1.05 * cand["worst case, test + validation"].min()]
METHOD5 = near.sort_values(["parts", "worst case, test + validation"]).variant.iloc[0]
t3["Method 5"] = t3.variant == METHOD5
save_csv(t3.round(3), OUT / "s9_t3_calibration.csv", index=False); save_csv(pred.round(4), OUT / "s9_t4_predictions.csv", index=False)
pd.set_option("display.width", 280)
print("\n" + t3.round(2).to_string(index=False))
assert abs(t3.loc[0, "test score, highest"] - M4_TEST) < 0.01 and abs(t3.loc[0, "validation score, highest"] - M4_VAL) < 0.01   # the rebuilt Method 4 is the uploaded one

# ----------------------------------------------------------------------------- submission files
ex = pd.read_csv(PATHS["data_root"] / "Test" / "example_submission.csv")
exv = pd.read_csv(PATHS["data_root"] / "Validation" / "example_validation_submission.csv")
d = SUB / "v8_last_run_rule"; d.mkdir(parents=True, exist_ok=True)
t, v = pred[is_test], pred[is_val]
assert len(t) == len(ex) and (t.exp.values == ex.run_id.values).all()
assert len(v) == len(exv) and (v.exp.values == exv.run_id.values).all() and np.abs(v.hours.values - exv.time.values).max() < 1.5
ex.assign(metric=t[METHOD5].round(4).values).to_csv(d / "submission.csv", index=False)
exv.assign(metric=v[METHOD5].round(4).values).to_csv(d / "validation_submission.csv", index=False)
print("\nv8_last_run_rule = Method 5 =", METHOD5)
for e, g in pred.groupby("exp"): print("  ", e, " ".join(f"{x:.2f}" for x in g[METHOD5]))

# ----------------------------------------------------------------------------- Figure 24
NAMES = list(VARIANTS)
COL = {NAMES[0]: MUTED, METHOD5: "#2a78d6"}
LAB = {NAMES[0]: "Method 4 (uploaded)", METHOD5: "Method 5: " + METHOD5}
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9))
for ax, e in zip(axes, TEST_EXPERIMENTS + VALIDATION_EXPERIMENTS):
    g, r = pred[pred.exp == e], t1[t1.exp == e]
    ax.fill_between(r.hours, r["lowest possible"], r["highest possible"], color="#d9d8d0", lw=0, label="organisers' values that fit the ten scores")
    for name, c in COL.items():
        ax.plot(g.hours, g[name], color=c, lw=1.2 if name == NAMES[0] else 1.7, marker="o", ms=3.2, ls="--" if name == NAMES[0] else "-", label=LAB[name])
    ax.set_title(f"Exp-{e} ({'validation' if e in VALIDATION_EXPERIMENTS else 'test'}), {len(g)} runs", loc="left", fontsize=9)
    ax.set_xlabel("operating hours"); ax.set_ylim(bottom=-0.3)
axes[0].set_ylabel("damage, organisers' scale", color=INK2)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, frameon=False)
fig.suptitle("Figure 24. Method 5 against the organisers' values that fit the ten scores", x=0.01, ha="left", fontsize=10.5)
fig.subplots_adjust(left=0.06, right=0.99, top=0.85, bottom=0.22, wspace=0.16)
fig.savefig(OUT / "s9_fig1_method5.png"); plt.close(fig)
print("saved", OUT / "s9_fig1_method5.png")
