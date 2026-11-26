"""Step 3: sensor-side health-indicator screening (thin wrapper around gearphm.analysis / plots).

Outputs: processed/minute_features.parquet, run_features.csv, ci_screening*.csv, ci_corr_spearman.csv
         and the sensor figures in reports/figures.
"""
import argparse
import pandas as pd
from gearphm.config import PATHS, save_csv
from gearphm.features import load_minute_table, run_table
from gearphm import analysis as an, plots as pl

ap = argparse.ArgumentParser(); ap.add_argument("--rebuild", action="store_true"); args = ap.parse_args()
FIG = PATHS["figures"]; OUT = PATHS["processed"]

mins = load_minute_table(rebuild=args.rebuild)
runs = run_table(mins)
save_csv(runs, OUT / "run_features.csv", index=False)
runs.to_parquet(OUT / "run_features.parquet", index=False)

scr, summary = an.ci_screening(mins, runs)
save_csv(scr, OUT / "ci_screening_by_exp.csv", index=False)
save_csv(summary, OUT / "ci_screening.csv")
corr = an.ci_correlation(mins, order_by=summary.index[0])
save_csv(corr, OUT / "ci_corr_spearman.csv")

pd.set_option("display.width", 200); pd.set_option("display.max_rows", 60)
print(summary.round(3).to_string())

pl.plot_operating_conditions(mins).savefig(FIG / "fig_operating_conditions.png")
pl.plot_ci_trends(mins).savefig(FIG / "fig_ci_trends.png")
pl.plot_ci_run_level(runs, summary.index[:8].tolist()).savefig(FIG / "fig_ci_run_level.png")
pl.plot_warmup(mins).savefig(FIG / "fig_warmup.png")
pl.plot_ci_corr(corr).savefig(FIG / "fig_ci_corr.png")
pl.plot_oil(mins).savefig(FIG / "fig_oil.png")
print("figures written to", FIG)
