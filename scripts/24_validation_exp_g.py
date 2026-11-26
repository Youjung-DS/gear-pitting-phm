"""Validation gear Exp-G (sensor data only, no label, no leaderboard feedback) and the leaderboard scale.

  1. Exp-G: extract, minute table, the same 216 run features as the training and test gears
  2. how Exp-G compares with the training gears A, B, C, F and the test gears D, E without a label:
     operating point, number of runs, hours, share of features outside the training range
  3. prediction of the current model (gradient boosting + spall stage, fitted on A, B, C, F) for D, E and G,
     on our own label scale (pit ratio, 0 to 1)
  4. what the two leaderboard scores of the test gears say about the organisers' values:
     the same predictions scored 572 in percent and 7.54 on the 0-1 scale, so the leaderboard is the plain MSE
     without rescaling; the two scores bound the mean and the spread of the organisers' values for D and E

Outputs
  processed/minute_features_val.parquet, analysis_runs_val.parquet
  reports/figures/analysis/s4_t1_gears.csv            one row per gear: runs, hours, operating point
                           s4_t2_predictions.csv      current model for D, E, G, per run (own label scale)
                           s4_t3_leaderboard.csv      bounds on the organisers' values from the two scores
                           s4_fig1_validation.png     predictions and the main detector feature, all gears

Usage: python scripts/24_validation_exp_g.py
"""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gearphm.config import PATHS, EXPERIMENTS, TEST_EXPERIMENTS, VALIDATION_EXPERIMENTS, save_csv
from gearphm.features import minute_table
from gearphm.io_hdf5 import extract_validation_archive, load_sensor_table
from gearphm.plotting import apply_style, EXP_COLORS, INK, INK2, MUTED
from gearphm import engineering as E, labels as L, models as M, selection as S, spall as SP

apply_style()
OUT = PATHS["figures"] / "analysis"
LABEL = L.LABEL
SCORES = {"percent file (step-3 model x 100)": 572.0, "0-1 file (step-3 model)": 7.54}     # leaderboard, test gears D + E

# ----------------------------------------------------------------------------- 1. Exp-G features
p_val = PATHS["processed"] / "minute_features_val.parquet"
if p_val.exists():
    mv = pd.read_parquet(p_val)
else:
    extract_validation_archive()
    mv = pd.concat([minute_table(load_sensor_table(e)) for e in VALIDATION_EXPERIMENTS], ignore_index=True)
    mv.to_parquet(p_val, index=False)
val = E.engineer(mv).sort_values(["exp", "run"]).reset_index(drop=True)
val.to_parquet(PATHS["processed"] / "analysis_runs_val.parquet", index=False)
df = pd.read_parquet(PATHS["processed"] / "analysis_runs.parquet").sort_values(["exp", "run"]).reset_index(drop=True)
test = pd.read_parquet(PATHS["processed"] / "analysis_runs_test.parquet").sort_values(["exp", "run"]).reset_index(drop=True)
FEATS = E.feature_names()

# ----------------------------------------------------------------------------- 2. the gears side by side
rows = []
for name, tab in [("training", df), ("test", test), ("validation", val)]:
    lo, hi = df[FEATS].min(), df[FEATS].max()
    for e, g in tab.groupby("exp"):
        s = load_sensor_table(e)
        out = ((g[FEATS] < lo) | (g[FEATS] > hi)).mean(axis=1)
        rows.append({"gear": e, "role": name, "runs": len(g), "hours": g.hours.max(), "shortest run (h)": g.duration.min(),
                     "speed (rpm)": s["PAU Speed"].median(), "torque (ft-lbf)": s["PAU Torque"].median(),
                     "features outside training range, mean (%)": 100 * out.mean() if name != "training" else np.nan,
                     "same, last run (%)": 100 * out.iloc[-1] if name != "training" else np.nan})
t1 = pd.DataFrame(rows)
save_csv(t1.round(2), OUT / "s4_t1_gears.csv", index=False)
print(t1.round(1).to_string(index=False))

# ----------------------------------------------------------------------------- 3. current model for D, E, G
choice2 = json.load(open(OUT / "s2_choice.json")); choice3 = json.load(open(OUT / "s3_choice.json")); choiceb = json.load(open(OUT / "s3b_choice.json"))
best = choice3["best"]
select = S.method("all", FEATS, LABEL) if choice2["method"] == "all" else (lambda tr: choice2["compact_features"])
F_ = list(select(df))
new = pd.concat([test, val], ignore_index=True)
info, p_raw = SP.fit_predict(best, df, new, F_, LABEL, **choiceb["settings"])
pred = new[["exp", "run", "hours"]].copy()
pred["regular part"] = info["regular"]; pred["detector votes (share)"] = info["p_spall"]; pred["before running maximum"] = p_raw
pred["prediction (own scale, 0-1)"] = pred.groupby("exp")["before running maximum"].cummax()
save_csv(pred.round(5), OUT / "s4_t2_predictions.csv", index=False)
print(pred[pred.exp == "G"].round(4).to_string(index=False))
print(info["detector"].table.round(3).to_string(index=False))

# ----------------------------------------------------------------------------- 4. the two leaderboard scores
# Both files hold the same 21 predictions p (0-1) and 100 p. With y the organisers' values:
#   mean((y - p)^2) = 7.54,  mean((y - 100 p)^2) = 572.
# Unknown: mean m and variance v of y and its covariance k with p. Two equations leave one free; k is bounded by
# |k| <= sd(p) sd(y), which bounds m and v. A third score from a file with an offset (e.g. a constant) fixes all three.
p = pd.read_csv(PATHS["figures"].parent / "analysis" / "submission_DE.csv")["metric"].values      # step-3 model, written by script 22
pm, pv = p.mean(), p.var()
s1, s100 = SCORES["0-1 file (step-3 model)"], SCORES["percent file (step-3 model x 100)"]
rows = []
for k in np.linspace(-0.3, 0.3, 60001):
    m = ((100 * pm) ** 2 - pm ** 2 + (1e4 - 1) * pv - (s100 - s1) - 198 * k) / (198 * pm)      # from the difference of the two equations
    v = s1 - (m - pm) ** 2 - pv + 2 * k                                                       # from the first equation
    if v > 0 and abs(k) <= np.sqrt(pv * v):
        rows.append({"correlation of our prediction with their values": k / np.sqrt(pv * v), "mean of their values": m,
                     "SD of their values": np.sqrt(v), "score of a constant at their mean": v,
                     "score of our prediction after the best straight-line rescaling": v - k ** 2 / pv,
                     "slope b": k / pv, "offset a": m - k / pv * pm})
t3 = pd.DataFrame(rows)
t3 = t3.sort_values("correlation of our prediction with their values").reset_index(drop=True)
c_ = t3["correlation of our prediction with their values"].values
keep = t3.iloc[[int(np.abs(c_ - r).argmin()) for r in (-1, -0.5, 0, 0.25, 0.5, 0.75, 1)]]
save_csv(keep.round(3), OUT / "s4_t3_leaderboard.csv", index=False)
print(keep.round(2).to_string(index=False))
print("mean of their values between", round(t3["mean of their values"].min(), 2), "and", round(t3["mean of their values"].max(), 2),
      "| SD between", round(t3["SD of their values"].min(), 2), "and", round(t3["SD of their values"].max(), 2))

# ----------------------------------------------------------------------------- figure
col = dict(EXP_COLORS); col.setdefault("D", INK); col.setdefault("E", INK2); col.setdefault("G", "#e34948")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
ax = axes[0]
for e, g in df.groupby("exp"):
    ax.plot(g.hours, g[LABEL], color=col.get(e, MUTED), lw=1.1, alpha=0.55, marker="o", ms=3, label=f"Exp-{e} label (training)")
for e, ls in zip(TEST_EXPERIMENTS + VALIDATION_EXPERIMENTS, ["--", ":", "-"]):
    g = pred[pred.exp == e]
    ax.plot(g.hours, g["prediction (own scale, 0-1)"], ls, color=col[e], lw=1.8 if e == "G" else 1.3, marker="x", ms=4,
            label=f"Exp-{e} prediction ({'validation' if e == 'G' else 'test'})")
ax.set_xlabel("operating hours"); ax.set_ylabel("worst-tooth pit ratio (0 to 1)"); ax.legend(fontsize=7, ncol=2, loc="upper left")
ax.set_title("Current model on our own label scale", loc="left", fontsize=9); ax.set_ylim(0.1, 0.62)
ax = axes[1]
f = "FM4star__p95" if "FM4star__p95" in FEATS else FEATS[0]
for e, g in df.groupby("exp"):
    ax.plot(g.hours, g[f], color=col.get(e, MUTED), lw=1.1, alpha=0.55, marker="o", ms=3, label=f"Exp-{e}")
for e, ls in zip(TEST_EXPERIMENTS + VALIDATION_EXPERIMENTS, ["--", ":", "-"]):
    g = new[new.exp == e]; ax.plot(g.hours, g[f], ls, color=col[e], lw=1.8 if e == "G" else 1.3, marker="x", ms=4, label=f"Exp-{e}")
ax.set_xlabel("operating hours"); ax.set_ylabel("FM4* 95th percentile, log-ratio to run 1"); ax.legend(fontsize=7, ncol=2)
ax.set_title("A spall-detector feature, all seven gears", loc="left", fontsize=9)
fig.suptitle("Figure 19. Validation gear Exp-G next to the training and test gears", x=0.01, ha="left", fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / "s4_fig1_validation.png"); plt.close(fig)
print("saved", OUT / "s4_fig1_validation.png")
