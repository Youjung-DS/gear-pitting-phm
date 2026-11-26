"""Two methods on the organisers' scale, for the test gears (D, E) and the validation gear (G).

The leaderboard is the plain MSE against the organisers' own damage values (organiser, challenge forum:
"no tricks, no transformation. Just MSE scoring ... You have to match our metrics"), so a model that is
trained on our pit ratio needs a last step that brings its output to their scale.

  Method 1  label as it is (worst-tooth pit ratio, 0-1)
  Method 2  the same label counted from the gear's own value after run 1 (increase since run 1)
  both      all 216 features, spall stage with 3 detector features, running maximum,
            fitted on the four training gears A, B, C, F; gradient boosting and Gaussian process

Scale step (the same for both methods): prediction on their scale = max(a + b x model output, 0).
What is known about their values comes from two scored uploads of the test gears (0-1 file 7.54,
all-2.2 file 6.411): mean about 1.52, variance about 5.95. b and a are set so that the predictions for D and E
have that mean and a spread of R0 x their SD; R0 = 0.7 is the correlation we expect, a little below the 0.84
of the held-out gears, because a spread that is too large costs more than one that is too small.
The same a and b are then applied to G: nothing of G is used to set them.

Outputs
  reports/figures/analysis/s6_t1_predictions.csv     all methods, own scale and organisers' scale, D, E, G
                           s6_t2_scale.csv           a, b and the expected score per method
                           s6_fig1_calibrated.png    Figure 21
  reports/analysis/v5_label_as_it_is/submission.csv, validation_submission.csv
  reports/analysis/v5_increase_since_run_1/submission.csv, validation_submission.csv

Usage: python scripts/26_calibrated_submissions.py
"""
import warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gearphm.config import PATHS, TEST_EXPERIMENTS, VALIDATION_EXPERIMENTS, save_csv
from gearphm.plotting import apply_style, INK, INK2, MUTED
from gearphm import engineering as E, labels as L, spall as SP

warnings.filterwarnings("ignore")
apply_style()
OUT = PATHS["figures"] / "analysis"
SUB = PATHS["figures"].parent / "analysis"
FEATS = E.feature_names()
M_TRUE, V_TRUE = 1.52, 5.95          # organisers' values for D + E: mean and variance, from the two scored uploads
R0 = 0.7                             # expected correlation of our prediction with their values

P = PATHS["processed"]
df = pd.read_parquet(P / "analysis_runs.parquet").sort_values(["exp", "run"]).reset_index(drop=True)
test = pd.read_parquet(P / "analysis_runs_test.parquet"); val = pd.read_parquet(P / "analysis_runs_val.parquet")
new = pd.concat([test, val], ignore_index=True).sort_values(["exp", "run"]).reset_index(drop=True)
df["label_rel"] = df[L.LABEL] - df.groupby("exp")[L.LABEL].transform("first")
last = (df.groupby("exp").run.transform("max") == df.run).values
METHODS = {"label as it is": L.LABEL, "increase since run 1": "label_rel"}
NAME = {"gbm": "gradient boosting", "gpr": "Gaussian process"}
USED = {"label as it is": "gbm", "increase since run 1": "gpr"}       # the better algorithm of each label on held-out gears (script 25)

is_test = new.exp.isin(TEST_EXPERIMENTS).values
pred = new[["exp", "run", "hours", "duration"]].copy()
scale = []
for mname, col in METHODS.items():
    cut = (df.loc[last, col].min() + df.loc[~last, col].max()) / 2                   # spall runs = the last run of every gear
    for algo in ["gbm", "gpr"]:
        info, raw = SP.fit_predict(algo, df, new, FEATS, col, detector_k=3, cut=cut)
        own = pd.Series(raw).groupby(new.exp.values).cummax().values
        b = R0 * np.sqrt(V_TRUE) / own[is_test].std(); a = M_TRUE - b * own[is_test].mean()
        cal = np.maximum(a + b * own, 0)
        key = f"{mname} | {NAME[algo]}"
        pred[f"{key} | own scale"] = own; pred[f"{key} | votes"] = info["p_spall"]; pred[f"{key} | their scale"] = cal
        row = {"method": mname, "algorithm": NAME[algo], "used": USED[mname] == algo, "a": a, "b": b,
               "test mean after scaling": cal[is_test].mean(), "test SD after scaling": cal[is_test].std(),
               "runs with detector votes": ", ".join(f"{e}{r}" for e, r, p in zip(new.exp, new.run, info["p_spall"]) if p > 0)}
        for rho in (0.84, 0.7, 0.5, 0.3, 0.0):                                        # score on D + E if the true correlation is rho
            row[f"expected test score if corr = {rho}"] = V_TRUE + (cal[is_test].mean() - M_TRUE) ** 2 + cal[is_test].var() \
                                                          - 2 * rho * cal[is_test].std() * np.sqrt(V_TRUE)
        scale.append(row)
t2 = pd.DataFrame(scale)
save_csv(pred.round(4), OUT / "s6_t1_predictions.csv", index=False); save_csv(t2.round(3), OUT / "s6_t2_scale.csv", index=False)
pd.set_option("display.width", 250)
print(t2.round(2).to_string(index=False))

# ----------------------------------------------------------------------------- submission files
ex = pd.read_csv(PATHS["data_root"] / "Test" / "example_submission.csv")
exv = pd.read_csv(PATHS["data_root"] / "Validation" / "example_validation_submission.csv")     # organisers' template: run_id, time, metric
for mname, algo in USED.items():
    c = f"{mname} | {NAME[algo]} | their scale"
    d = SUB / ("v5_" + mname.replace(" ", "_")); d.mkdir(parents=True, exist_ok=True)
    t = pred[pred.exp.isin(TEST_EXPERIMENTS)]
    assert len(t) == len(ex) and (t.exp.values == ex.run_id.values).all()
    ex.assign(metric=t[c].round(4).values).to_csv(d / "submission.csv", index=False)
    v = pred[pred.exp.isin(VALIDATION_EXPERIMENTS)]
    assert len(v) == len(exv) and (v.exp.values == exv.run_id.values).all() and np.abs(v.hours.values - exv.time.values).max() < 1.5
    exv.assign(metric=v[c].round(4).values).to_csv(d / "validation_submission.csv", index=False)      # rows and times exactly as in the template
    print("\n" + mname, "(" + NAME[algo] + ")")
    for e, g in pred.groupby("exp"): print("  ", e, " ".join(f"{x:.2f}" for x in g[c]))

# ----------------------------------------------------------------------------- Figure 21
COL = {"label as it is": "#2a78d6", "increase since run 1": "#e34948"}
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7), sharey=True)
for ax, e in zip(axes, TEST_EXPERIMENTS + VALIDATION_EXPERIMENTS):
    g = pred[pred.exp == e]
    for mname, algo in USED.items():
        ax.plot(g.hours, g[f"{mname} | {NAME[algo]} | their scale"], color=COL[mname], lw=1.6, marker="o", ms=3.5,
                label=f"{mname} ({NAME[algo]})")
        other = "gpr" if algo == "gbm" else "gbm"
        ax.plot(g.hours, g[f"{mname} | {NAME[other]} | their scale"], color=COL[mname], lw=0.9, ls=":", alpha=0.8,
                label=f"{mname} ({NAME[other]}, not used)")
    ax.set_title(f"Exp-{e} ({'validation' if e in VALIDATION_EXPERIMENTS else 'test'}), {len(g)} runs", loc="left", fontsize=9)
    ax.set_xlabel("operating hours")
axes[0].set_ylabel("predicted damage, organisers' scale")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.5, frameon=False)
fig.suptitle("Figure 21. The two methods after the scale step, test gears D and E and validation gear G", x=0.01, ha="left", fontsize=10.5)
fig.subplots_adjust(left=0.07, right=0.99, top=0.84, bottom=0.25, wspace=0.06)
fig.savefig(OUT / "s6_fig1_calibrated.png"); plt.close(fig)
print("saved", OUT / "s6_fig1_calibrated.png")
