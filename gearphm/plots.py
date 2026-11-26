"""Figure functions. Each takes DataFrames, returns a matplotlib Figure, and never writes
to disk, so notebooks show them inline and scripts decide where to save."""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from .config import CI_CHANNELS, EXPERIMENTS
from .plotting import apply_style, EXP_COLORS, exp_legend, MUTED

apply_style()


def _cis(df):
    return [c for c in CI_CHANNELS if c in df.columns]


# ----------------------------------------------------------------------------- sensor side
def plot_operating_conditions(minutes):
    fig, axes = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True)
    for ax, ch, unit in zip(axes, ["PAU Speed", "PAU Torque", "Temperature"], ["RPM", "ft-lbf", "degF"]):
        for e in EXPERIMENTS:
            d = minutes[minutes.exp == e]
            ax.plot(d.op_hours_nominal, d[ch], color=EXP_COLORS[e], lw=0.9)
        ax.set_ylabel(f"{ch} [{unit}]")
    axes[0].set_title("Operating conditions per experiment (1-min medians)")
    axes[-1].set_xlabel("nominal operating hours")
    exp_legend(axes[0], loc="lower right", ncol=4)
    return fig


def plot_ci_trends(minutes, cis=None, ncol=4):
    cis = cis or _cis(minutes)
    nrow = int(np.ceil(len(cis) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(14, 2.3 * nrow), sharex=True, squeeze=False)
    for ax, ch in zip(axes.flat, cis):
        for e in EXPERIMENTS:
            d = minutes[minutes.exp == e]
            ax.plot(d.op_hours_nominal, d[ch], color=EXP_COLORS[e], lw=0.7, alpha=0.9)
        ax.set_title(ch, fontsize=9, loc="left")
    for ax in axes.flat[len(cis):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("nominal operating hours")
    exp_legend(axes.flat[0], loc="upper left", ncol=2)
    fig.suptitle("Condition indicators (radial accelerometer), 1-min medians", y=1.0)
    fig.tight_layout()
    return fig


def plot_ci_run_level(runs, cis, ncol=4):
    nrow = int(np.ceil(len(cis) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(14, 2.8 * nrow), sharex=True, squeeze=False)
    for ax, ch in zip(axes.flat, cis):
        for e in EXPERIMENTS:
            r = runs[runs.exp == e]
            ax.plot(r.op_hours_nominal_end, r[ch] / r[ch].iloc[0], "o-", color=EXP_COLORS[e], ms=4)
        ax.axhline(1, color=MUTED, lw=0.6)
        ax.set_title(f"{ch} (steady-state run median / run 1)", fontsize=9, loc="left")
    for ax in axes.flat[len(cis):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("nominal operating hours at run end")
    exp_legend(axes.flat[0], loc="upper left")
    fig.tight_layout()
    return fig


def plot_warmup(minutes, cis=("Temperature", "rms", "FM4", "NA4", "rms-TSA", "FLEET_WTMADE"), minutes_max=90):
    fig, axes = plt.subplots(2, 3, figsize=(13, 5.5))
    for ax, ch in zip(axes.flat, cis):
        for e in EXPERIMENTS:
            for _, g in minutes[(minutes.exp == e) & (minutes.run_hours * 60 < minutes_max)].groupby("run"):
                ax.plot(g.run_hours * 60, g[ch], color=EXP_COLORS[e], lw=0.7, alpha=0.6)
        ax.set_title(ch, fontsize=9, loc="left"); ax.set_xlabel("minutes since run start")
    exp_legend(axes.flat[0], loc="lower right")
    fig.suptitle("Warm-up transient at the start of every run (each line = one run)", y=1.0)
    fig.tight_layout()
    return fig


def plot_ci_corr(corr):
    fig, ax = plt.subplots(figsize=(10, 9))
    cmap = LinearSegmentedColormap.from_list("div", ["#eb6834", "#f0efec", "#2a78d6"])
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.index, fontsize=7)
    ax.grid(False); fig.colorbar(im, ax=ax, shrink=0.6, label="Spearman rho")
    ax.set_title("CI-CI rank correlation (steady-state minutes, robust z per experiment)")
    return fig


def plot_oil(minutes, prefix="dm4500_"):
    cols = [c for c in minutes.columns if c.startswith(prefix)]
    fig, axes = plt.subplots(2, 4, figsize=(14, 5), sharex=True)
    for ax, ch in zip(axes.flat, cols):
        for e in EXPERIMENTS:
            d = minutes[minutes.exp == e]
            ax.plot(d.op_hours_nominal, d[ch], color=EXP_COLORS[e], lw=0.7)
        ax.set_title(ch, fontsize=9, loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("nominal operating hours")
    exp_legend(axes.flat[0], loc="upper left")
    fig.suptitle("In-line oil particle counts (1 value per minute)", y=1.0)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- image side
def plot_damage_per_tooth(per_tooth, trajectory, metrics=("band_excess", "peak_ratio")):
    fig, axes = plt.subplots(len(metrics), 4, figsize=(15, 3 * len(metrics)), squeeze=False)
    for j, e in enumerate(EXPERIMENTS):
        for i, m in enumerate(metrics):
            ax = axes[i, j]
            for _, g in per_tooth[per_tooth.exp == e].groupby("tooth"):
                ax.plot(g.order, g[m], color=EXP_COLORS[e], lw=0.6, alpha=0.35)
            a = trajectory[trajectory.exp == e]
            ax.plot(a.order, a[f"{m}_mean"], "o-", color=EXP_COLORS[e], lw=2, ms=4, label="mean")
            ax.plot(a.order, a[f"{m}_max"], "s--", color="#0b0b0b", lw=1, ms=3, label="max")
            ax.set_title(f"Exp-{e}  {m}", loc="left", fontsize=9)
            ax.set_xlabel("checkpoint (-2 new, -1 break-in, N = after run N)")
    axes[0, 0].legend(loc="upper left")
    fig.suptitle("Image damage metric per tooth (thin) and aggregated over 28 teeth", y=1.0)
    fig.tight_layout()
    return fig


def plot_damage_trajectory(trajectory, cols=("peak_ratio_mean", "band_excess_mean", "band_excess_top3")):
    fig, axes = plt.subplots(1, len(cols), figsize=(5 * len(cols), 4), squeeze=False)
    for ax, m in zip(axes.flat, cols):
        for e in EXPERIMENTS:
            a = trajectory[(trajectory.exp == e) & (trajectory.order >= -1)]
            ax.plot(a.hours, a[m], "o-", color=EXP_COLORS[e], ms=4)
        ax.set_title(m, loc="left", fontsize=9); ax.set_xlabel("nominal operating hours after break-in")
    exp_legend(axes.flat[0], loc="upper left")
    fig.suptitle("Candidate damage trajectories (training targets)", y=1.02)
    fig.tight_layout()
    return fig


def plot_repeatability(within, between, metric="band_excess"):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(within, bins=30, color="#2a78d6", alpha=0.8, label="within-burst std (same tooth, 10 shots)")
    ax.hist(between, bins=30, color="#eb6834", alpha=0.6, label="mean |change| between consecutive checkpoints")
    ax.set_xlabel(metric); ax.legend(); ax.set_title("Measurement noise vs signal", loc="left")
    return fig


# ----------------------------------------------------------------------------- alignment
def plot_ci_vs_damage(aligned, cis, target="band_excess_top3", ncol=3):
    nrow = int(np.ceil(len(cis) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 3.5 * nrow), squeeze=False)
    for ax, c in zip(axes.flat, cis):
        for e in EXPERIMENTS:
            g = aligned[aligned.exp == e]
            ax.plot(g[target], g[c + "__rel"], "o", color=EXP_COLORS[e], ms=5)
        ax.set_xlabel(f"image damage: {target}"); ax.set_ylabel(f"{c} / run-1 value")
        ax.set_title(c, loc="left", fontsize=9)
    for ax in axes.flat[len(cis):]:
        ax.axis("off")
    exp_legend(axes.flat[0], loc="upper left")
    fig.suptitle("Run-level CI (normalised to run 1) vs image damage at the same checkpoint", y=1.0)
    fig.tight_layout()
    return fig


def plot_hi_overlay(aligned, target="band_excess_top3", cis=("FM4", "NA4", "rms-TSA", "FLEET_WTMADE", "ALR")):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, e in zip(axes, EXPERIMENTS):
        g = aligned[aligned.exp == e]
        y0 = g[target]
        ax.plot(g.hours, (y0 - y0.iloc[0]) / (y0.max() - y0.iloc[0] + 1e-9), "k-o", lw=2, ms=4, label="image damage (scaled)")
        for c in cis:
            y = g[c + "__rel"]
            ax.plot(g.hours, (y - 1) / (np.abs(y - 1).max() + 1e-9), "-", lw=1, alpha=0.8, label=c)
        ax.set_title(f"Exp-{e}", loc="left"); ax.set_xlabel("nominal operating hours")
    axes[0].set_ylabel("scaled change from run 1"); axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle(f"Do sensor indicators follow the image damage trajectory ({target})?", y=1.02)
    fig.tight_layout()
    return fig
