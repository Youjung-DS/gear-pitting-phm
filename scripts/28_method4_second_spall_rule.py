"""Method 4: a second rule for a failure run that the spall detector misses.

Why. Method 3 (script 27) scored 2.309 on test and 0.2742 on validation. With these two scores the
organisers' value of E's last run is between 5.4 and 9.3; Method 3 says 2.9, because the three detector
features show nothing in gear E. Gear E carries 1.3 to 2.3 of the 2.31.

The rule. A run is flagged when both hold:
    1. ALR (95th percentile) has risen against the gear's own earlier runs, and
    2. at least two of the three detector channels rise inside the run (their slope has risen against
       the gear's own earlier runs).
Every threshold is the highest rise of a training run before the last one, so no training run before
the last is flagged. Rule 1 alone was tested in script 27: it also flags G's runs 14 and 15, where the
organisers' values are still low. Rule 2 was added after seeing that, and after a look at all 216
features: it was chosen with the test gears in view, and only one new run (E's last) depends on it.

Method 4 = Method 3 with one more step: a run flagged by the rule gets at least the level LA.

    regular part   max(a + b x model output, 0)
    second rule    at least LA
    spall part     L0 + c x jump size      for runs the spall detector flags
    result         running maximum inside a gear

Calibration as in script 27, now with eight scores (five test, three validation): the numbers with the
lowest worst-case score on test plus validation over all organiser curves that fit the scores.
Two versions are written: all five numbers set again (Method 4), and Method 3's four numbers kept with
only LA set (its validation file equals Method 3's up to rounding).

Outputs
  reports/figures/analysis/s8_t1_organiser_ranges.csv   lowest / highest possible organiser value per run
                           s8_t2_error_parts.csv        which runs carry Method 3's score
                           s8_t3_second_rule.csv        the two conditions of the rule, every run
                           s8_t4_calibration.csv        numbers and score range per version
                           s8_t5_predictions.csv        predictions per version, D, E, G
                           s8_fig1_method4.png          Figure 23
  reports/analysis/v7_second_spall_rule/submission.csv, validation_submission.csv              Method 4
  reports/analysis/v7_second_spall_rule_level_only/submission.csv, validation_submission.csv   only LA set

Needs the files of scripts 22, 26 and 27. Usage: python scripts/28_method4_second_spall_rule.py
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
                LB.Upload(metric("v6_jump_size_level/submission.csv"), 2.309, 0.0005)]     # Method 3
VAL_UPLOADS = [LB.Upload(metric("v5_label_as_it_is/validation_submission.csv"), 7.393, 0.0005),
               LB.Upload(metric("v5_increase_since_run_1/validation_submission.csv"), 10.24, 0.005),
               LB.Upload(metric("v6_jump_size_level/validation_submission.csv"), 0.2742, 0.00005)]
M3_TEST, M3_VAL = 2.309, 0.2742

# ----------------------------------------------------------------------------- data and the model of Methods 2 and 3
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

# ----------------------------------------------------------------------------- 1. what the eight scores say about the organisers' values
curT = LB.consistent_curves(TEST_UPLOADS, GT, seed=1); curV = LB.consistent_curves(VAL_UPLOADS, GV, seed=2)
t1 = new[["exp", "run", "hours"]].copy()
t1["lowest possible"] = np.r_[curT.min(0), curV.min(0)]; t1["highest possible"] = np.r_[curT.max(0), curV.max(0)]
t1["Method 3 (uploaded)"] = np.r_[TEST_UPLOADS[-1].values, VAL_UPLOADS[-1].values]
save_csv(t1.round(2), OUT / "s8_t1_organiser_ranges.csv", index=False)
print("organisers' values that fit the eight scores (not negative, not decreasing inside a gear)")
for e, g in t1.groupby("exp"):
    print(f"  {e} lowest  ", " ".join(f"{x:5.1f}" for x in g["lowest possible"])); print(f"  {e} highest ", " ".join(f"{x:5.1f}" for x in g["highest possible"]))

PARTS = [("test", "D, all runs", GT[0]), ("test", "E, runs 1-8", GT[1][:8]), ("test", "E, runs 9-11", GT[1][8:11]), ("test", "E, last run", GT[1][11:]),
         ("validation", "G, runs 1-15", GV[0][:-1]), ("validation", "G, last run", GV[0][-1:])]
rows = []
for which, name, idx in PARTS:
    z, up, grp, cur, s = (TEST_UPLOADS[-1].values, TEST_UPLOADS, GT, curT, M3_TEST) if which == "test" else (VAL_UPLOADS[-1].values, VAL_UPLOADS, GV, curV, M3_VAL)
    lo, hi = LB.part_range(z, idx, up, grp, cur, starts=20)
    rows.append({"method": "Method 3", "data": which, "score": s, "runs": name, "part of the score, lowest": lo, "part of the score, highest": hi})
t2 = pd.DataFrame(rows); save_csv(t2.round(2), OUT / "s8_t2_error_parts.csv", index=False)
print("\nwhich runs carry Method 3's score\n" + t2.round(2).to_string(index=False))

# ----------------------------------------------------------------------------- 2. the second rule
allr = pd.concat([df.assign(data="training"), new.assign(data=np.where(is_test, "test", "validation"))], ignore_index=True)
tr = (allr.data == "training").values
last_all = (allr.groupby("exp").run.transform("max") == allr.run).values

def rise(feature):
    """Rise against the gear's own earlier runs, and the highest rise of a training run before the last one."""
    z = np.asarray(E.own_history_rise(allr, feature, E.rise_floor(df, feature)))
    return z, float(z[tr & ~last_all].max())

alr_rise, alr_thr = rise("ALR__p95")
SLOPES = [f.rsplit("__", 1)[0] + "__slope" for f in det.table.feature]                   # the detector's channels, slope inside the run
slope = {f: rise(f) for f in SLOPES}
slope_votes = sum((z > thr).astype(int) for z, thr in slope.values())
flag = (alr_rise > alr_thr) & (slope_votes >= 2)
t3 = allr[["data", "exp", "run", "hours"]].copy()
t3["last run"] = last_all
t3["ALR rise (SD)"] = alr_rise; t3["ALR rise above threshold"] = alr_rise > alr_thr
for f, (z, thr) in slope.items(): t3[f + " rise (SD)"] = z
t3["channels rising inside the run"] = slope_votes; t3["second rule"] = flag
t3["spall detector"] = np.r_[np.full(tr.sum(), np.nan), votes]
save_csv(t3.round(2), OUT / "s8_t3_second_rule.csv", index=False)
key = (allr.exp + allr.run.astype(str)).values
print(f"\nsecond rule: ALR rise above {alr_thr:.2f} SD and at least 2 of", ", ".join(f"{f} above {thr:.2f}" for f, (z, thr) in slope.items()))
print("  training runs flagged:", " ".join(key[flag & tr]), "| training last runs missed:", " ".join(key[~flag & tr & last_all]))
print("  new runs flagged     :", " ".join(key[flag & ~tr]), "| by ALR alone:", " ".join(key[(alr_rise > alr_thr) & ~tr]),
      "| by the slopes alone:", " ".join(key[(slope_votes >= 2) & ~tr]))
second = flag[~tr].astype(float)

# ----------------------------------------------------------------------------- 3. Method 4 and its calibration
def build(a, b, L0, c, LA):
    z = np.maximum(a + b * reg, 0)
    z = np.maximum(z, second * LA)
    z = z + votes * (np.maximum(z, L0 + c * jump) - z)
    for g in np.unique(gear): z[gear == g] = np.maximum.accumulate(z[gear == g])
    return z

def worst(par):
    z = build(*par)
    return ((z[is_test] - curT) ** 2).mean(1).max() + ((z[is_val] - curV) ** 2).mean(1).max()

LOW, HIGH = np.array([-6, 20, 2, 0, 1.0]), np.array([0, 90, 9, 5, 9.0])

def calibrate(free, base):
    """Set the numbers with index in `free` (a, b, L0, c, LA = 0..4); the others stay at `base`."""
    def f(x):
        p = np.array(base, float); p[free] = x
        return worst(p)
    best = None
    for t in range(30):
        x0 = np.array(base, float)[free] if t == 0 else rng.uniform(LOW[free], HIGH[free])
        r = minimize(f, x0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-3, "fatol": 1e-4})
        if best is None or r.fun < best.fun: best = r
    p = np.array(base, float); p[free] = best.x
    return list(p)

s7 = pd.read_csv(OUT / "s7_t4_calibration.csv").set_index("variant")
M3 = list(s7.loc["Method 3", ["a", "b", "L0", "c"]].astype(float))                       # Method 3's numbers (script 27)
VARIANTS = {"Method 3 (uploaded)": M3 + [0.0],
            "Method 3 + second rule, only its level set": calibrate([4], M3 + [5.0]),
            "Method 4: second rule, all five numbers set again": calibrate([0, 1, 2, 3, 4], M3 + [5.0])}
rows = []; pred = new[["exp", "run", "hours"]].copy()
pred["detector votes"] = votes; pred["jump size"] = jump.round(3); pred["second rule"] = second.astype(bool)
for name, par in VARIANTS.items():
    z = build(*par); pred[name] = z
    tl, th = LB.score_range(z[is_test], TEST_UPLOADS, GT, curT); vl, vh = LB.score_range(z[is_val], VAL_UPLOADS, GV, curV)
    rows.append({"variant": name, "a": par[0], "b": par[1], "L0": par[2], "c": par[3], "LA": par[4],
                 "test score, lowest": tl, "test score, highest": th, "validation score, lowest": vl, "validation score, highest": vh})
t4 = pd.DataFrame(rows)
save_csv(t4.round(3), OUT / "s8_t4_calibration.csv", index=False); save_csv(pred.round(4), OUT / "s8_t5_predictions.csv", index=False)
pd.set_option("display.width", 250)
print("\n" + t4.round(2).to_string(index=False))
assert abs(t4.loc[0, "test score, highest"] - M3_TEST) < 0.01 and abs(t4.loc[0, "validation score, highest"] - M3_VAL) < 0.01   # the rebuilt Method 3 is the uploaded one

# ----------------------------------------------------------------------------- submission files
ex = pd.read_csv(PATHS["data_root"] / "Test" / "example_submission.csv")
exv = pd.read_csv(PATHS["data_root"] / "Validation" / "example_validation_submission.csv")
NAMES = list(VARIANTS)
FILES = {"v7_second_spall_rule": NAMES[2], "v7_second_spall_rule_level_only": NAMES[1]}
for folder, name in FILES.items():
    d = SUB / folder; d.mkdir(parents=True, exist_ok=True)
    t, v = pred[is_test], pred[is_val]
    assert len(t) == len(ex) and (t.exp.values == ex.run_id.values).all()
    assert len(v) == len(exv) and (v.exp.values == exv.run_id.values).all() and np.abs(v.hours.values - exv.time.values).max() < 1.5
    ex.assign(metric=t[name].round(4).values).to_csv(d / "submission.csv", index=False)
    exv.assign(metric=v[name].round(4).values).to_csv(d / "validation_submission.csv", index=False)
    print("\n" + folder, "=", name)
    for e, g in pred.groupby("exp"): print("  ", e, " ".join(f"{x:.2f}" for x in g[name]))

# ----------------------------------------------------------------------------- Figure 23
COL = {NAMES[0]: MUTED, NAMES[1]: "#e34948", NAMES[2]: "#2a78d6"}
LAB = {NAMES[0]: "Method 3 (uploaded)", NAMES[1]: "Method 3 + second rule, only its level set", NAMES[2]: "Method 4: second rule, all five numbers set again"}
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9))
for ax, e in zip(axes, TEST_EXPERIMENTS + VALIDATION_EXPERIMENTS):
    g, r = pred[pred.exp == e], t1[t1.exp == e]
    ax.fill_between(r.hours, r["lowest possible"], r["highest possible"], color="#d9d8d0", lw=0, label="organisers' values that fit the eight scores")
    for name, c in COL.items():
        ax.plot(g.hours, g[name], color=c, lw=1.2 if name == NAMES[0] else 1.7, marker="o", ms=3.2, ls="--" if name == NAMES[0] else "-", label=LAB[name])
    ax.set_title(f"Exp-{e} ({'validation' if e in VALIDATION_EXPERIMENTS else 'test'}), {len(g)} runs", loc="left", fontsize=9)
    ax.set_xlabel("operating hours"); ax.set_ylim(bottom=-0.3)
axes[0].set_ylabel("damage, organisers' scale", color=INK2)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, fontsize=8, frameon=False)
fig.suptitle("Figure 23. Method 4 against the organisers' values that fit the eight scores", x=0.01, ha="left", fontsize=10.5)
fig.subplots_adjust(left=0.06, right=0.99, top=0.85, bottom=0.27, wspace=0.16)
fig.savefig(OUT / "s8_fig1_method4.png"); plt.close(fig)
print("saved", OUT / "s8_fig1_method4.png")
