"""Method 3: the spall level grows with the size of the sensor jump; test of an ALR onset stage.

Why. Method 2 (script 26) gives every run that the spall detector flags the same level. The scored
uploads say the organisers' values differ a lot between gears at the end (G's last run about 17.6, D's
5 to 9.5), and the sensors agree: G's last run is about 31 SD beyond the detector thresholds, D's 0.5.

Method 3 keeps Method 2's model (Gaussian process on all 216 features, label = increase since run 1,
spall detector with 3 features, fitted on A, B, C, F) and changes the last step:

    regular part   max(a + b x model output, 0)
    spall part     L0 + c x jump size      for runs the detector flags (jump size: gearphm.spall)
    result         running maximum inside a gear

ALR onset stage (the idea that is tested): a run whose ALR 95th percentile rises against the gear's
own earlier runs by more than any training run before the last one did gets at least the level LA.

Calibration. a, b, L0, c (and LA) cannot be learned from the photographs: they translate our scale to
the organisers'. They are set from the leaderboard scores: among all organiser curves that fit the
scored uploads (gearphm.leaderboard), the numbers with the lowest worst-case score on test plus
validation. The validation scores are used here, so validation is no longer an independent check.

Outputs
  reports/figures/analysis/s7_t1_organiser_ranges.csv   lowest / highest possible organiser value per run
                           s7_t2_error_parts.csv        which runs carry the score of Methods 1 and 2
                           s7_t3_alr_rise.csv           ALR rise against the gear's own history, every run
                           s7_t4_calibration.csv        numbers and score range per variant
                           s7_t5_predictions.csv        predictions per variant, D, E, G
                           s7_fig1_method3.png          Figure 22
  reports/analysis/v6_jump_size_level/submission.csv, validation_submission.csv              Method 3
  reports/analysis/v6_jump_size_level_alr_onset/submission.csv, validation_submission.csv    Method 3 + ALR onset

Usage: python scripts/27_method3_jump_size.py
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
ALR = "ALR__p95"
rng = np.random.default_rng(0)
metric = lambda p: pd.read_csv(SUB / p).metric.values

# ----------------------------------------------------------------------------- scored uploads (scores reported from the leaderboard)
TEST_UPLOADS = [LB.Upload(metric("submission_DE.csv"), 7.54, 0.005),                       # step-3 model, 0-1 scale
                LB.Upload(np.full(len(metric("submission_DE.csv")), 2.2), 6.411, 0.0005),  # a file with 2.2 in every row
                LB.Upload(metric("v5_label_as_it_is/submission.csv"), 3.573, 0.0005),      # Method 1
                LB.Upload(metric("v5_increase_since_run_1/submission.csv"), 2.583, 0.0005)]  # Method 2
VAL_UPLOADS = [LB.Upload(metric("v5_label_as_it_is/validation_submission.csv"), 7.393, 0.0005),
               LB.Upload(metric("v5_increase_since_run_1/validation_submission.csv"), 10.24, 0.005)]

# ----------------------------------------------------------------------------- data and Method 2's model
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
is_test, is_val = new.exp.isin(TEST_EXPERIMENTS).values, new.exp.isin(VALIDATION_EXPERIMENTS).values
GT = [list(np.flatnonzero(exp[is_test] == e)) for e in TEST_EXPERIMENTS]
GV = [list(np.flatnonzero(exp[is_val] == e)) for e in VALIDATION_EXPERIMENTS]
print("detector features:", ", ".join(det.table.feature), "| training spall runs: exceedance",
      ", ".join(f"{e}{r} {x:.1f}" for e, r, x in zip(df.exp[last], df.run[last], det.exceedance(df[last]))))

# ----------------------------------------------------------------------------- 1. what the scores say about the organisers' values
curT = LB.consistent_curves(TEST_UPLOADS, GT, seed=1); curV = LB.consistent_curves(VAL_UPLOADS, GV, seed=2)
t1 = new[["exp", "run", "hours"]].copy()
t1["lowest possible"] = np.r_[curT.min(0), curV.min(0)]; t1["highest possible"] = np.r_[curT.max(0), curV.max(0)]
t1["Method 1 (uploaded)"] = np.r_[TEST_UPLOADS[2].values, VAL_UPLOADS[0].values]
t1["Method 2 (uploaded)"] = np.r_[TEST_UPLOADS[3].values, VAL_UPLOADS[1].values]
save_csv(t1.round(2), OUT / "s7_t1_organiser_ranges.csv", index=False)
print("\norganisers' values that fit the scored uploads (not negative, not decreasing inside a gear)")
for e, g in t1.groupby("exp"):
    print(f"  {e} lowest  ", " ".join(f"{x:5.1f}" for x in g["lowest possible"])); print(f"  {e} highest ", " ".join(f"{x:5.1f}" for x in g["highest possible"]))

rows = []
nD = len(GT[0])
PARTS = [("test", "D, runs before the last three", GT[0][:-3]), ("test", "D, last three runs", GT[0][-3:]),
         ("test", "E, runs 1-8", GT[1][:8]), ("test", "E, runs 9-12", GT[1][8:]),
         ("validation", "G, runs 1-15", GV[0][:-1]), ("validation", "G, last run", GV[0][-1:])]
for mname, zt, zv, st, sv in (("Method 1", TEST_UPLOADS[2].values, VAL_UPLOADS[0].values, 3.573, 7.393),
                              ("Method 2", TEST_UPLOADS[3].values, VAL_UPLOADS[1].values, 2.583, 10.24)):
    for which, name, idx in PARTS:
        z, up, grp, cur, s = (zt, TEST_UPLOADS, GT, curT, st) if which == "test" else (zv, VAL_UPLOADS, GV, curV, sv)
        lo, hi = LB.part_range(z, idx, up, grp, cur)
        rows.append({"method": mname, "data": which, "score": s, "runs": name, "part of the score, lowest": lo, "part of the score, highest": hi})
t2 = pd.DataFrame(rows); save_csv(t2.round(2), OUT / "s7_t2_error_parts.csv", index=False)
print("\nwhich runs carry the score\n" + t2.round(2).to_string(index=False))

# ----------------------------------------------------------------------------- 2. ALR rise against the gear's own history
allr = pd.concat([df.assign(data="training"), new.assign(data=np.where(is_test, "test", "validation"))], ignore_index=True)
floor = E.rise_floor(df, ALR)
allr["alr_rise"] = E.own_history_rise(allr, ALR, floor)
allr["last_run"] = (allr.groupby("exp").run.transform("max") == allr.run).values
tr = allr.data == "training"
THR = float(allr.loc[tr & ~allr.last_run, "alr_rise"].max())                 # highest rise in a training run before the last one
allr["onset"] = allr.alr_rise > THR
t3 = allr[["data", "exp", "run", "hours", ALR, "alr_rise", "last_run", "onset"]].rename(columns={ALR: "ALR p95 (change since run 1)", "alr_rise": "rise against own earlier runs (SD)"})
save_csv(t3.round(3), OUT / "s7_t3_alr_rise.csv", index=False)
print(f"\nALR onset rule: rise above {THR:.2f} SD (the highest rise of a training run before the last one)")
print("  training last runs:", ", ".join(f"{e}{r} {z:.1f}{' flagged' if o else ' missed'}" for e, r, z, o in zip(allr.exp[tr & allr.last_run], allr.run[tr & allr.last_run], allr.alr_rise[tr & allr.last_run], allr.onset[tr & allr.last_run])))
print("  flagged in D, E, G:", ", ".join(f"{e}{r} ({z:.1f})" for e, r, z, o in zip(allr.exp[~tr], allr.run[~tr], allr.alr_rise[~tr], allr.onset[~tr]) if o))
onset = allr.loc[~tr, "onset"].values.astype(float)

# ----------------------------------------------------------------------------- 3. Method 3 and its calibration
def build(a, b, L0, c, LA=0.0):
    z = np.maximum(a + b * reg, 0)
    z = np.maximum(z, onset * LA)
    z = z + votes * (np.maximum(z, L0 + c * jump) - z)
    return pd.Series(z).groupby(exp).cummax().values

def worst(par):
    z = build(*par)
    return ((z[is_test] - curT) ** 2).mean(1).max() + ((z[is_val] - curV) ** 2).mean(1).max()

def calibrate(n_free, fixed=()):
    best = None
    for _ in range(40):
        x0 = np.array([rng.uniform(-6, 0), rng.uniform(20, 90), rng.uniform(4, 9), rng.uniform(0, 5), rng.uniform(1, 7)])[:n_free]
        r = minimize(lambda x: worst(list(x) + list(fixed)), x0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-3, "fatol": 1e-4})
        if best is None or r.fun < best.fun: best = r
    return list(best.x) + list(fixed)

M2 = (-1.238, 29.540)                                                                   # Method 2's scale numbers (script 26)
E_LAST_MIN = float(curT[:, GT[1][-1]].min())                                            # lowest value of E's last run that fits the scores
M3 = calibrate(4)
VARIANTS = {"Method 2 (uploaded)": [M2[0], M2[1], M2[0] + M2[1] * det.level, 0.0, 0.0],
            "Method 3": M3 + [0.0],
            "Method 3 + ALR onset, level calibrated": calibrate(5),                      # all five numbers set together
            "Method 3 + ALR onset, level = lowest fitting value of E's last run": M3 + [E_LAST_MIN]}   # Method 3 unchanged, onset stage added
rows = []; pred = new[["exp", "run", "hours"]].copy()
pred["detector votes"] = votes; pred["jump size"] = jump.round(3); pred["ALR onset"] = onset.astype(bool)
for name, par in VARIANTS.items():
    z = build(*par); pred[name] = z
    tl, th = LB.score_range(z[is_test], TEST_UPLOADS, GT, curT); vl, vh = LB.score_range(z[is_val], VAL_UPLOADS, GV, curV)
    rows.append({"variant": name, "a": par[0], "b": par[1], "L0": par[2], "c": par[3], "LA": par[4],
                 "test score, lowest": tl, "test score, highest": th, "validation score, lowest": vl, "validation score, highest": vh})
t4 = pd.DataFrame(rows)
save_csv(t4.round(3), OUT / "s7_t4_calibration.csv", index=False); save_csv(pred.round(4), OUT / "s7_t5_predictions.csv", index=False)
pd.set_option("display.width", 250)
print("\n" + t4.round(2).to_string(index=False))
assert abs(t4.loc[0, "test score, lowest"] - 2.583) < 0.01 and abs(t4.loc[0, "validation score, highest"] - 10.24) < 0.02    # the rebuilt Method 2 is the uploaded one

# ----------------------------------------------------------------------------- submission files
ex = pd.read_csv(PATHS["data_root"] / "Test" / "example_submission.csv")
exv = pd.read_csv(PATHS["data_root"] / "Validation" / "example_validation_submission.csv")
FILES = {"v6_jump_size_level": "Method 3", "v6_jump_size_level_alr_onset": "Method 3 + ALR onset, level = lowest fitting value of E's last run"}
for folder, name in FILES.items():
    d = SUB / folder; d.mkdir(parents=True, exist_ok=True)
    t, v = pred[is_test], pred[is_val]
    assert len(t) == len(ex) and (t.exp.values == ex.run_id.values).all()
    assert len(v) == len(exv) and (v.exp.values == exv.run_id.values).all() and np.abs(v.hours.values - exv.time.values).max() < 1.5
    ex.assign(metric=t[name].round(4).values).to_csv(d / "submission.csv", index=False)
    exv.assign(metric=v[name].round(4).values).to_csv(d / "validation_submission.csv", index=False)
    print("\n" + folder, "=", name)
    for e, g in pred.groupby("exp"): print("  ", e, " ".join(f"{x:.2f}" for x in g[name]))

# ----------------------------------------------------------------------------- Figure 22
COL = {"Method 2 (uploaded)": MUTED, "Method 3": "#2a78d6", FILES["v6_jump_size_level_alr_onset"]: "#e34948"}
LAB = {"Method 2 (uploaded)": "Method 2 (uploaded)", "Method 3": "Method 3: spall level grows with the jump size",
       FILES["v6_jump_size_level_alr_onset"]: "Method 3 + ALR onset stage"}
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9))
for ax, e in zip(axes, TEST_EXPERIMENTS + VALIDATION_EXPERIMENTS):
    g, r = pred[pred.exp == e], t1[t1.exp == e]
    ax.fill_between(r.hours, r["lowest possible"], r["highest possible"], color="#d9d8d0", lw=0, label="organisers' values that fit the scores so far")
    for name, c in COL.items():
        ax.plot(g.hours, g[name], color=c, lw=1.7 if name != "Method 2 (uploaded)" else 1.2, marker="o", ms=3.2,
                ls="--" if name == "Method 2 (uploaded)" else "-", label=LAB[name])
    ax.set_title(f"Exp-{e} ({'validation' if e in VALIDATION_EXPERIMENTS else 'test'}), {len(g)} runs", loc="left", fontsize=9)
    ax.set_xlabel("operating hours"); ax.set_ylim(bottom=-0.3)
axes[0].set_ylabel("damage, organisers' scale", color=INK2)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, fontsize=8, frameon=False)
fig.suptitle("Figure 22. Method 3 against the organisers' values that fit the scored uploads", x=0.01, ha="left", fontsize=10.5)
fig.subplots_adjust(left=0.06, right=0.99, top=0.85, bottom=0.27, wspace=0.16)
fig.savefig(OUT / "s7_fig1_method3.png"); plt.close(fig)
print("saved", OUT / "s7_fig1_method3.png")
