"""Observed pyroCbs and where they fall on a model grid.

Written for the Worldwide PyroCb Inventory 2013-2023 (Peterson et al. 2025, npj Climate and Atmospheric
Science 8:325, supplementary data file 1). That file is not redistributed here: download it from the
journal and save it as CSV with at least the columns ``datetime`` (UTC), ``lat`` and ``lon``;
``fire_name``, ``region`` and ``status`` (``C`` = confirmed) are used when present.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["read_events", "events_on_grid"]


def read_events(path, *, bbox=None, months=None, years=None, confirmed_only: bool = True,
                day_shift_hours: float = 6) -> pd.DataFrame:
    """Read events and add ``fire_day``, the local fire-weather day they belong to.

    A North American pyroCb at 02 UTC grew out of the previous afternoon, so times are moved back by
    ``day_shift_hours`` before taking the date. Use a value that suits your region.
    """
    ev = pd.read_csv(path)
    ev["datetime"] = pd.to_datetime(ev["datetime"], utc=True).dt.tz_localize(None)
    if confirmed_only and "status" in ev:
        ev = ev[ev["status"] == "C"]
    ev = ev.assign(fire_day=(ev["datetime"] - pd.Timedelta(hours=day_shift_hours)).dt.normalize())
    if bbox is not None:
        west, south, east, north = bbox
        ev = ev[ev["lat"].between(south, north) & ev["lon"].between(west, east)]
    if months is not None:
        ev = ev[ev["fire_day"].dt.month.isin(list(months))]
    if years is not None:
        ev = ev[ev["fire_day"].dt.year.between(min(years), max(years))]
    return ev.reset_index(drop=True)


def events_on_grid(events: pd.DataFrame, latitude, longitude, valid=None) -> pd.DataFrame:
    """One row per grid cell and fire day, however many reports there were.

    ``valid`` is a boolean (latitude, longitude) mask, normally land. An event in a masked cell goes to
    the nearest valid neighbour; without one it is dropped. Columns ``row`` and ``col`` index the grid
    and ``cluster`` names the fire and year, for :func:`~pyrocb.analysis.stats.cluster_bootstrap_ci`.
    """
    latitude, longitude = np.asarray(latitude, float), np.asarray(longitude, float)
    ny, nx = len(latitude), len(longitude)
    rows = []
    for e in events.to_dict("records"):
        r, c = int(np.abs(latitude - e["lat"]).argmin()), int(np.abs(longitude - e["lon"]).argmin())
        if valid is not None and not valid[r, c]:
            near = [(i, j) for i in range(max(r - 1, 0), min(r + 2, ny)) for j in range(max(c - 1, 0), min(c + 2, nx))
                    if valid[i, j]]
            if not near:
                continue
            r, c = min(near, key=lambda ij: (latitude[ij[0]] - e["lat"]) ** 2 + (longitude[ij[1]] - e["lon"]) ** 2)
        region = e.get("region", "")
        name = e.get("fire_name")
        rows.append({"row": r, "col": c, "fire_day": e["fire_day"], "region": region,
                     "fire_name": name if isinstance(name, str) else f"unnamed_{region}"})
    if not rows:
        return pd.DataFrame(columns=["row", "col", "fire_day", "n_reports", "fire_name", "region", "lat", "lon",
                                     "cluster"])
    out = pd.DataFrame(rows).groupby(["row", "col", "fire_day"], as_index=False).agg(
        n_reports=("region", "size"), fire_name=("fire_name", "first"), region=("region", "first"))
    return out.assign(lat=latitude[out["row"]], lon=longitude[out["col"]],
                      cluster=out["fire_name"] + "_" + out["fire_day"].dt.year.astype(str))
