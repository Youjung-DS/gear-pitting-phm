"""Analysis functions. Every function takes DataFrames and returns DataFrames, so the
same code serves the notebooks, the scripts and (later) tests.

Sensor side
    ci_screening(minutes, runs)        monotonicity / run-separability / warm-up sensitivity per CI
    ci_correlation(minutes)            Spearman CI-CI correlation on steady-state minutes
Image side
    checkpoint_hours(run_summary)      nominal operating hours at every photo checkpoint
    damage_per_tooth(image_scores, run_summary)
    damage_trajectory(per_tooth)       per-checkpoint aggregates (mean / median / max / top-3)
    damage_monotonicity(trajectory)    Spearman(order, aggregate) per experiment
    burst_repeatability(image_scores, per_tooth)
Alignment
    align_runs_and_damage(run_features, trajectory)   run N  <->  photos "Run N"
    ci_vs_damage(aligned)              Spearman of each CI with each damage target
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau

from .config import CI_CHANNELS, EXPERIMENTS, MISSING_RUN_HOURS
from .damage_image import METRICS

DAMAGE_TARGETS = ["peak_ratio_mean", "band_excess_mean", "band_excess_top3", "band_excess_max"]


def _cis(df):
    return [c for c in CI_CHANNELS if c in df.columns]


# ----------------------------------------------------------------------------- sensor side
def ci_screening(minutes: pd.DataFrame, runs: pd.DataFrame):
    """Per (experiment, CI): Spearman with operating time (steady minutes), Kendall over runs,
    between-run variance fraction (eta^2), warm-up sensitivity, first->last relative change.
    Returns (per_experiment, summary) with summary sorted by weakest-experiment |Spearman|."""
    rows = []
    for e in EXPERIMENTS:
        m = minutes[(minutes.exp == e) & minutes.steady]
        r = runs[runs.exp == e]
        w = minutes[(minutes.exp == e) & (minutes.run_hours < 1.5)]
        for ch in _cis(minutes):
            x = m[ch].values; ok = np.isfinite(x)
            rho = spearmanr(m.op_hours[ok], x[ok]).statistic if ok.sum() > 10 else np.nan
            tau = kendalltau(r.run, r[ch]).statistic if len(r) > 2 else np.nan
            grand = np.nanmean(x); ss_tot = np.nansum((x - grand) ** 2)
            ss_b = sum(len(g) * (np.nanmean(g[ch]) - grand) ** 2 for _, g in m.groupby("run"))
            rt = np.nanmean([spearmanr(g["Temperature"], g[ch], nan_policy="omit").statistic
                             for _, g in w.groupby("run") if g[ch].notna().sum() > 10])
            first, last = r[ch].iloc[0], r[ch].iloc[-1]
            rows.append(dict(exp=e, ci=ch, spearman_time=rho, kendall_run=tau,
                             eta2_between_run=ss_b / ss_tot if ss_tot > 0 else np.nan,
                             warmup_rho_temp=rt,
                             rel_change_first_last=(last - first) / abs(first) if first else np.nan))
    scr = pd.DataFrame(rows)
    summary = (scr.groupby("ci")
               .agg(spearman_mean=("spearman_time", "mean"),
                    spearman_min_abs=("spearman_time", lambda s: s.abs().min()),
                    kendall_mean=("kendall_run", "mean"),
                    eta2_mean=("eta2_between_run", "mean"),
                    warmup_mean=("warmup_rho_temp", lambda s: s.abs().mean()),
                    rel_change_mean=("rel_change_first_last", "mean"))
               .sort_values("spearman_min_abs", ascending=False))
    return scr, summary


def ci_correlation(minutes: pd.DataFrame, order_by: str | None = None) -> pd.DataFrame:
    """Spearman CI-CI correlation on steady-state minutes after a robust z-score per experiment."""
    cis = _cis(minutes)
    z = minutes[minutes.steady].copy()
    for ch in cis:
        z[ch] = z.groupby("exp")[ch].transform(
            lambda s: (s - s.median()) / (s.quantile(.75) - s.quantile(.25) + 1e-9))
    corr = z[cis].corr(method="spearman")
    if order_by and order_by in corr:
        idx = corr.loc[order_by].sort_values(ascending=False).index
        corr = corr.loc[idx, idx]
    return corr


# ----------------------------------------------------------------------------- image side
def checkpoint_hours(run_summary: pd.DataFrame) -> dict:
    """{(exp, run): nominal operating hours at the end of that run}, including runs that
    exist only as photos (MISSING_RUN_HOURS)."""
    hours = {(r.exp, int(r.run)): float(r.op_hours_nominal_end) for r in run_summary.itertuples()}
    for (e, r), h in MISSING_RUN_HOURS.items():
        hours[(e, r)] = hours.get((e, r - 1), 0.0) + h
    return hours


def damage_per_tooth(image_scores: pd.DataFrame, run_summary: pd.DataFrame) -> pd.DataFrame:
    """Median of the metrics over shots / passes -> one row per (exp, checkpoint, tooth)."""
    img = image_scores[image_scores.tooth_valid & image_scores.variant.isin(["all_teeth", "all_teeth_2", "burst"])]
    keys = ["exp", "order", "checkpoint", "tooth"]
    pt = img.groupby(keys)[METRICS].median()
    pt["n_img"] = img.groupby(keys).size()
    pt = pt.reset_index()
    hours = checkpoint_hours(run_summary)
    pt["hours"] = [hours.get((e, o), np.nan) if o >= 1 else (0.0 if o == -1 else -1.0)
                   for e, o in zip(pt.exp, pt.order)]      # break-in = 0 h, new gear = -1 (marker)
    return pt


def damage_trajectory(per_tooth: pd.DataFrame) -> pd.DataFrame:
    """Aggregate over teeth: mean / median / max per metric, plus the top-3 mean of band_excess."""
    agg = (per_tooth.groupby(["exp", "order", "checkpoint", "hours"])
           .agg(**{f"{m}_{s}": (m, s) for m in METRICS for s in ("mean", "median", "max")},
                n_teeth=("tooth", "nunique"))
           .reset_index().sort_values(["exp", "order"]))
    top3 = (per_tooth.sort_values("band_excess", ascending=False)
            .groupby(["exp", "order"]).head(3)
            .groupby(["exp", "order"])["band_excess"].mean().rename("band_excess_top3"))
    return agg.merge(top3, on=["exp", "order"]).reset_index(drop=True)


def damage_monotonicity(trajectory: pd.DataFrame, cols=None) -> pd.DataFrame:
    """Spearman(checkpoint order, aggregate) per experiment, from break-in onwards."""
    cols = cols or ["peak_ratio_mean", "band_excess_mean", "band_excess_top3", "band_height_frac_mean"]
    rows = []
    for e, a in trajectory[trajectory.order >= -1].groupby("exp"):
        rows.append({"exp": e, **{c: spearmanr(a.order, a[c]).statistic for c in cols}})
    return pd.DataFrame(rows).set_index("exp")


def burst_repeatability(image_scores: pd.DataFrame, per_tooth: pd.DataFrame, metric="band_excess"):
    """Within-burst std (same tooth, ~10 shots) vs mean |change| between consecutive checkpoints."""
    b = image_scores[image_scores.variant == "burst"].groupby(["exp", "order", "tooth"])[metric].agg(["std", "count"])
    within = b[b["count"] >= 5]["std"]
    between = (per_tooth[per_tooth.order >= -1].sort_values("order")
               .groupby(["exp", "tooth"])[metric].apply(lambda s: s.diff().abs().mean()).dropna())
    return within, between


# ----------------------------------------------------------------------------- alignment
def align_runs_and_damage(run_features: pd.DataFrame, trajectory: pd.DataFrame) -> pd.DataFrame:
    """Pair sensor run N with the photos taken after run N. Adds <ci>__rel (ratio to run 1)
    and <ci>__z (change from run 1 in within-experiment std units)."""
    d = trajectory[trajectory.order >= 1].rename(columns={"order": "run"})
    m = run_features.merge(d[["exp", "run", "hours"] + DAMAGE_TARGETS], on=["exp", "run"])
    for c in _cis(m):
        m[c + "__rel"] = m.groupby("exp")[c].transform(lambda s: s / s.iloc[0])
        m[c + "__z"] = m.groupby("exp")[c].transform(lambda s: (s - s.iloc[0]) / (s.std() + 1e-9))
    return m


def ci_vs_damage(aligned: pd.DataFrame, targets=None) -> pd.DataFrame:
    """Spearman of every CI with every damage target: pooled raw, pooled run-1-normalised,
    and within-experiment mean / min."""
    targets = targets or DAMAGE_TARGETS
    rows = []
    for c in _cis(aligned):
        for t in targets:
            per_exp = [spearmanr(g[c], g[t]).statistic for _, g in aligned.groupby("exp") if len(g) >= 4]
            rows.append(dict(ci=c, target=t,
                             rho_pooled_raw=spearmanr(aligned[c], aligned[t]).statistic,
                             rho_pooled_rel=spearmanr(aligned[c + "__rel"], aligned[t]).statistic,
                             rho_within_exp_mean=np.nanmean(per_exp), rho_within_exp_min=np.nanmin(per_exp)))
    return pd.DataFrame(rows)
