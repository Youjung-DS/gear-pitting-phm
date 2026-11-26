"""Step 6: relate run-level sensor indicators to image damage at the same checkpoint
(thin wrapper around gearphm.analysis / plots).

Outputs: processed/sensor_vs_image.csv, ci_vs_damage_corr.csv and the relationship figures.
"""
import pandas as pd
from gearphm.config import PATHS
from gearphm import analysis as an, plots as pl

FIG = PATHS["figures"]; OUT = PATHS["processed"]
runs = pd.read_parquet(OUT / "run_features.parquet")
traj = pd.read_csv(OUT / "damage_trajectory.csv")

aligned = an.align_runs_and_damage(runs, traj)
aligned.to_csv(OUT / "sensor_vs_image.csv", index=False)
corr = an.ci_vs_damage(aligned)
corr.to_csv(OUT / "ci_vs_damage_corr.csv", index=False)

pd.set_option("display.width", 220)
for t in an.DAMAGE_TARGETS:
    print(f"\n=== target {t}: top CIs by within-experiment mean Spearman ===")
    print(corr[corr.target == t].sort_values("rho_within_exp_mean", ascending=False).head(8).round(2).to_string(index=False))

best = corr[corr.target == "band_excess_top3"].sort_values("rho_within_exp_mean", ascending=False).ci.head(6).tolist()
pl.plot_ci_vs_damage(aligned, best).savefig(FIG / "fig_ci_vs_damage.png")
pl.plot_hi_overlay(aligned).savefig(FIG / "fig_hi_overlay.png")
print("figures written to", FIG)
