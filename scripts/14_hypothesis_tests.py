"""Modelling step 5: hypotheses, each tested as a paired comparison on the same held-out runs.

Every hypothesis compares a reference configuration A with an alternative B, under the main CV
design (leave gear pair out), for four model families (Ridge = linear, SVR = kernel, kNN = local,
random forest = trees). Delta = MAE_B - MAE_A in percentage points; negative = B better. The
prediction written in the hypothesis is always "B is better", so a negative delta supports it.
Interval: 95 % bootstrap over held-out runs; p: Wilcoxon signed-rank on paired absolute errors.
Verdict: supported if >= 2 of the 4 models have an interval entirely below 0 and none entirely
above; tendency if >= 3 of 4 deltas are negative; not supported otherwise.

Outputs (reports/figures/modeling/)
  t10_hypotheses.csv (one row per hypothesis x model), t11_hypothesis_verdicts.csv
  fig13_hypotheses.png

Usage: python scripts/14_hypothesis_tests.py   (needs steps 2-3)
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gearphm.config import PATHS, save_csv
from gearphm.plotting import apply_style, INK2, MUTED, INK
from gearphm import models as M, selection as S

apply_style()
OUT = PATHS["figures"] / "modeling"; OUT.mkdir(parents=True, exist_ok=True)
FAMILIES = ["ridge", "svr", "knn", "rf"]
FAM_STYLE = {"ridge": ("#6250d6", "o"), "svr": ("#e87ba4", "s"), "knn": ("#008300", "^"), "rf": ("#eb6834", "D")}
SCHEME = "gear_pair"

runs = pd.read_parquet(PATHS["processed"] / "labelled_runs.parquet")
df = S.prepare(runs)
lab_cols = ["exp", "run", "label_pct", "label_mean_pct"]

# ----------------------------------------------------------------------------- alternative data views
lm = pd.read_parquet(PATHS["processed"] / "labelled_minutes.parquet")
# H7: run features from the last 60 steady minutes of each run
late = S.prepare(M.clean_star(M.run_features(lm, last_minutes=60)).merge(runs[lab_cols], on=["exp", "run"]))
# H8: minute table, normalised by the same first-run reference; *star minutes rescaled so their run
# median equals the cleaned run median (removes the Exp-A run-1 baseline artefact at minute level)
mw = M.minute_window(M.add_oil(lm))
raw_run = M.run_features(lm)
stars = [c for c in S.CANDIDATES if c.endswith("star")]
fac = (runs.set_index(["exp", "run"])[stars] / raw_run.set_index(["exp", "run"])[stars]).reset_index()
mw = mw.merge(fac.rename(columns={c: c + "_f" for c in stars}), on=["exp", "run"], how="left")
for c in stars:
    mw[c] = mw[c] * mw[c + "_f"]
mw = M.normalise_minutes(mw, runs, S.CANDIDATES)
mw["label_interp_pct"] = 100 * mw.label_interp                     # same unit as the run label
# raw (not normalised) candidate names for H2
RAW = [c for c in S.CANDIDATES if c in df.columns]

filt = S.selector("filter")
leaky_set = S.filter_select(df)                                     # chosen with all four gears
CONFIGS = {   # name -> (statement, A kwargs, B kwargs)
    "H1a": ("CI model beats the constant (mean) baseline",
            dict(model="constant", features=filt), dict(features=filt)),
    "H1b": ("CI model beats the operating-hours-only baseline",
            dict(model="hours", features=filt), dict(features=filt)),
    "H1c": ("CIs add information beyond operating time (hours + CIs vs hours alone, same model)",
            dict(features=["hours"]), dict(features=lambda tr: filt(tr) + ["hours"])),
    "H2": ("Ratio to the gear's first run beats raw CI values",
           dict(features=S.selector("filter", cands=RAW)), dict(features=filt)),
    "H3a": ("A small filtered CI set beats all 29 candidates",
            dict(features=S.selector("all")), dict(features=filt)),
    "H3b": ("Wrapper (forward) selection beats the filter rule",
            dict(features=filt), dict(features=S.selector("forward"))),
    "H4": ("Monotone post-processing (running max) lowers the error",
           dict(features=filt, col="pred_raw"), dict(features=filt, col="pred")),
    "H5": ("Operating context (torque, temperature) as extra inputs helps",
           dict(features=filt), dict(features=S.selector("filter", context=True))),
    "H6": ("End-of-run CIs (last 60 min) beat whole-run medians (photo is taken after the run)",
           dict(features=filt), dict(features=filt, data="late")),
    "H7": ("Training on minutes (x300 samples, interpolated label) beats training on run medians",
           dict(features=filt), dict(features=filt, minutes=True)),
    "H8": ("Exp-A (120 ft-lbf) is another domain: leaving it out of training helps the 100 ft-lbf gears",
           dict(features=filt, eval_without="A"), dict(features=filt, exclude_train=("A",), eval_without="A")),
    "H9": ("CIs predict the worst tooth (max label) better than the mean over teeth (scale-free)",
           dict(features=S.selector("filter", label="label_mean_pct"), label="label_mean_pct"), dict(features=filt)),
    "V1": ("[validation] Selecting features on all gears gives an optimistic CV score (selection bias)",
           dict(features=filt), dict(features=leaky_set)),
    "V2": ("[validation] Random 5-fold over runs gives an optimistic score vs leaving the gear out",
           dict(features=filt), dict(features=filt, scheme="random5")),
}


def run(model, cfg):
    data = late if cfg.get("data") == "late" else df
    label = cfg.get("label", M.LABEL)
    model = cfg.get("model", model)
    kw = dict(scheme=cfg.get("scheme", SCHEME), label=label, exclude_train=cfg.get("exclude_train", ()))
    if cfg.get("minutes"):
        kw.update(minutes=mw, minute_label="label_interp_pct")
    if kw["scheme"] == "random5":     # average the per-run prediction over 10 repeats
        ps = [M.cv_predict(data, model, cfg["features"], seed=s, **kw) for s in range(10)]
        p = pd.concat(ps).groupby(["exp", "run"], as_index=False).agg(
            {label: "first", "pred": "mean", "pred_raw": "mean", "hours": "first"})
    else:
        p = M.cv_predict(data, model, cfg["features"], **kw)
    if cfg.get("eval_without"):
        p = p[p.exp != cfg["eval_without"]]
    return p, label


rows = []
const_mae = {}
for lbl in ["label_pct", "label_mean_pct"]:
    c = M.cv_predict(df, "constant", ["hours"], SCHEME, label=lbl)
    const_mae[lbl] = np.abs(c.pred - c[lbl]).mean()
for h, (text, A, B) in CONFIGS.items():
    for fam in FAMILIES:
        pa, la = run(fam, A); pb, lb = run(fam, B)
        kw = dict(label=la, label_b=lb)
        if h == "H9":
            kw.update(scale_a=const_mae[la], scale_b=const_mae[lb])
        if h == "H4":
            r = M.paired_comparison(pa.assign(pred=pa.pred_raw), pb, **kw)
        else:
            r = M.paired_comparison(pa, pb, **kw)
        rows.append(dict(hypothesis=h, statement=text, model=fam, **r))
        print(h, fam, {k: round(v, 3) for k, v in r.items() if k in ("MAE_a", "MAE_b", "delta", "ci_low", "ci_high", "p_wilcoxon")})
t10 = pd.DataFrame(rows)
save_csv(t10.round(4), OUT / "t10_hypotheses.csv", index=False)


def verdict(g):
    below, above, neg = (g.ci_high < 0).sum(), (g.ci_low > 0).sum(), (g.delta < 0).sum()
    if below >= 2 and above == 0:
        v = "supported"
    elif above >= 2 and below == 0:
        v = "rejected (B worse)"
    elif neg >= 3:
        v = "tendency, not significant"
    else:
        v = "not supported"
    return pd.Series({"statement": g.statement.iloc[0], "median delta (pp)": g.delta.median(),
                      "median change (%)": g.pct.median(), "models with B better": f"{neg}/{len(g)}",
                      "significant (CI < 0)": f"{below}/{len(g)}", "min p": g.p_wilcoxon.min(), "verdict": v})


t11 = t10.groupby("hypothesis", sort=False).apply(verdict, include_groups=False).reset_index()
save_csv(t11.round(3), OUT / "t11_hypothesis_verdicts.csv", index=False)
print(t11.round(2).to_string(index=False))

# ----------------------------------------------------------------------------- Figure 13: forest plot
hyps = list(CONFIGS)
fig, ax = plt.subplots(figsize=(10, 0.48 * len(hyps) + 1.4))
for k, h in enumerate(hyps):
    g = t10[t10.hypothesis == h]
    for j, fam in enumerate(FAMILIES):
        r = g[g.model == fam].iloc[0]; c, mk = FAM_STYLE[fam]
        y = k + (j - 1.5) * 0.17
        ax.errorbar(r.pct, y, xerr=[[r.pct - r.pct_low], [r.pct_high - r.pct]], fmt=mk, color=c, ms=4.5, lw=1,
                    label=M.MODEL_LABELS[fam] if k == 0 else None)
    if k % 2 == 0:
        ax.axhspan(k - 0.5, k + 0.5, color="#f0efec", zorder=0, lw=0)
ax.axvline(0, color=INK, lw=0.8)
ylabels = [f"{h}  {CONFIGS[h][0]}" for h in hyps]
ax.set_yticks(range(len(hyps)), [y if len(y) < 92 else y[:89] + "..." for y in ylabels], fontsize=7.5)
v = t11.set_index("hypothesis").verdict
for k, h in enumerate(hyps):
    ax.text(1.01, k, v[h], transform=ax.get_yaxis_transform(), fontsize=7.5, va="center",
            color=INK if v[h] == "supported" else INK2, fontweight="bold" if v[h] == "supported" else None)
ax.set_ylim(len(hyps) - 0.5, -0.5)
ax.set_xlabel("change in held-out MAE, B vs A (%), 95 % bootstrap interval   (< 0: B better, hypothesis favoured)")
ax.legend(loc="lower left", ncol=4, fontsize=7.5, bbox_to_anchor=(0, 1.0))
ax.set_title("Figure 13. Hypothesis tests (leave-gear-pair-out CV); H9 uses errors divided by each label's constant-model MAE",
             loc="left", fontsize=9.5, pad=24)
ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(OUT / "fig13_hypotheses.png"); plt.close(fig)
print("written to", OUT)
