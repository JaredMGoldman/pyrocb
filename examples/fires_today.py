"""PFT for the fires burning now in the US and Canada, as a table and an interactive map.

Downloads about 1.5 GB of GFS data; takes a few minutes.  Usage: python examples/fires_today.py [YYYY-MM-DD]
"""
import sys

import pandas as pd

import pyrocb


def main(day):
    fires = pyrocb.active_fires(day)
    fires = [f for f in fires if (f.attributes["area_km2"] or 0) >= 1 and f.attributes.get("type") != "RX"]
    print(f"{len(fires)} fires of at least 1 km2, without prescribed burns")
    bbox = (-170, 25, -50, 72)
    start, end = pyrocb.ngfs_day(day)
    weather = pyrocb.fetch_day("gfs", start, bbox)
    table = pyrocb.fire_pft(weather, fires, start=start, end=end)
    table.to_csv("fire_pft.csv", index=False)
    lowest = table[table.plume_temp == -40].groupby("fire_name").pft.min().sort_values()
    print("lowest PFT (GW):", lowest.head(10).round(0).to_string(), sep="\n")
    grid = pyrocb.pft_grid(weather, elevation=None)
    pyrocb.fire_map(fires, table, "fires.html", grid=grid)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else pd.Timestamp.now("UTC").strftime("%Y-%m-%d"))
