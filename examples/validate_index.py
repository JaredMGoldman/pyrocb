"""Does an index single out pyroCb days? Works for any daily gridded index.

Usage: python examples/validate_index.py <ERA5 run folder> <pyroCb inventory CSV>
"""
import sys

import numpy as np

from pyrocb.analysis import climate, inventory, stats, validation


def main(run, inventory_csv):
    daily = climate.daily_fields(run, years=range(2013, 2024), months=(6, 7, 8))
    ok = np.isfinite(daily.log_pft) & np.isfinite(daily.log_hdw)
    events = inventory.read_events(inventory_csv, bbox=(-170, 15, -50, 75), months=[6, 7, 8])
    cells = inventory.events_on_grid(events, daily.latitude, daily.longitude, ok.any("time").values)
    study = validation.EventStudy(cells, daily.time.values, ok.values)
    z_pft, z_hdw = stats.season_zscore(daily.log_pft), stats.season_zscore(daily.log_hdw)
    indices = {"-PFT": -daily.log_pft, "HDW": daily.log_hdw, "z(HDW) - z(PFT)": climate.combined_index(z_hdw, z_pft)}
    print(f"{len(study)} events")
    print(study.auc(indices).round(3).to_string())
    print("events moved to random days (expect about 0.5):")
    print(study.shuffled(0).auc(indices).auc.round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:3])
