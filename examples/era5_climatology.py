"""Summer PFT from ERA5: compute, average by year, and test for trends.

This small version (western US, 4 days in each of 3 summers) downloads tens of GB, one day at a time. For a real
climatology use more years and ``stride=4``, on a machine with many cores.
"""
import numpy as np

import pyrocb
from pyrocb import era5
from pyrocb.analysis import climate, stats

OUT = "era5_west"

if __name__ == "__main__":
    days = era5.season_days(2018, 2020, months=(7,), stride=8)
    failed = era5.run(days, OUT, index=("pft", "hdw"), hours=(18, 21), bbox=(-125, 32, -104, 49), coarsen=2)
    print("failed days:", failed)
    daily = climate.daily_fields(OUT)
    risk = climate.combined_index(stats.season_zscore(daily.log_hdw), stats.season_zscore(daily.log_pft))
    yearly = climate.seasonal_mean(daily.log_pft)
    trend = stats.mann_kendall(yearly)          # needs decades to mean anything
    print("cells with a significant trend:", int(stats.fdr_mask(trend.p.values).sum()))
    axes = pyrocb.plot_map(10 ** yearly.mean("year").rename("pft"), title="Mean July PFT")
    axes.figure.savefig("pft_mean.png", dpi=150)
    print("days per summer of highest risk:", float(climate.high_risk_days(risk).mean()), np.shape(risk))
