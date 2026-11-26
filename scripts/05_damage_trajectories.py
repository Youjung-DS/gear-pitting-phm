"""Step 5: per-image damage scores -> per-tooth -> per-checkpoint damage trajectories
(thin wrapper around gearphm.analysis / plots).

Outputs: processed/damage_per_tooth.csv, damage_trajectory.csv and the damage figures.
"""
import pandas as pd
from gearphm.config import PATHS
from gearphm import analysis as an, plots as pl

FIG = PATHS["figures"]; OUT = PATHS["processed"]
img = pd.read_parquet(OUT / "image_damage.parquet")
run_summary = pd.read_csv(OUT / "run_summary.csv")

per_tooth = an.damage_per_tooth(img, run_summary)
traj = an.damage_trajectory(per_tooth)
per_tooth.to_csv(OUT / "damage_per_tooth.csv", index=False)
traj.to_csv(OUT / "damage_trajectory.csv", index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(traj[["exp", "checkpoint", "hours", "peak_ratio_mean", "band_excess_mean", "band_excess_top3", "band_excess_max"]].round(3).to_string(index=False))
print("\nSpearman(order, aggregate):\n", an.damage_monotonicity(traj).round(2))
within, between = an.burst_repeatability(img, per_tooth)
print(f"\nburst repeatability: median within-burst std = {within.median():.3f}; median |change| between checkpoints = {between.median():.3f}")

pl.plot_damage_per_tooth(per_tooth, traj).savefig(FIG / "fig_damage_per_tooth.png")
pl.plot_damage_trajectory(traj).savefig(FIG / "fig_damage_trajectory.png")
pl.plot_repeatability(within, between).savefig(FIG / "fig_damage_repeatability.png")
print("figures written to", FIG)
