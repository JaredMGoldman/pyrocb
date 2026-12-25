"""The fire map as a routine product: one call from the newest forecast to a web page.

:func:`make_dashboard` finds the newest complete model run, the fires that burn now and their observed power (RAVE),
predicts their power, computes PFT at every fire and over the map, and writes everything to one folder per run.
The data come from :mod:`pyrocb.clients`, so any forecast model listed there can be used.

Shell: ``pyrocb map``, or ``pyrocb map --realtime`` for the next hours only.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .aggregate import fire_pft
from .clients import open_client
from .clients.base import _utc
from .fires import read_manifest, write_manifest
from .incidents import active_fires
from .io import write_netcdf, write_table
from .parallel import process_pool

__all__ = ["make_dashboard", "latest_run", "observed_frp", "predict_frp", "publish", "NORTH_AMERICA"]

log = logging.getLogger(__name__)

#: forecast hours held in memory at once
_BATCH = 6

#: Western and central North America, ``(west, south, east, north)``
NORTH_AMERICA = (-140.0, 24.0, -90.0, 75.0)


def latest_run(client, hours: int = 0, *, cycle: int = 6, now=None, look_back: int = 8) -> pd.Timestamp:
    """The newest run of a model that already reaches ``hours`` hours ahead (models with ``available``)."""
    client = open_client(client) if isinstance(client, str) else client
    newest = _utc(pd.Timestamp.now("UTC") if now is None else now).floor(f"{cycle}h")
    for back in range(look_back):
        run = newest - pd.Timedelta(hours=cycle * back)
        if client.available(run, hours):
            return run
    raise RuntimeError(f"no {client.name} run of the last {look_back * cycle} h reaches +{hours} h")


def observed_frp(fires, end, days: int = 3) -> tuple:
    """Hourly RAVE power of each fire over the ``days`` days before ``end`` and on that day.

    Returns ``(table, cells)``: ``fire_idx, time, frp`` in MW, and the RAVE cells of each fire.
    """
    end = _utc(end)
    rows = open_client("rave").fetch_days(pd.date_range(end.normalize() - pd.Timedelta(days=days), end.normalize()), fires)
    table = rows.groupby(["fire_idx", "time"], as_index=False)["FRP_MEAN"].sum().rename(columns={"FRP_MEAN": "frp"})
    return table, rows[["fire_idx", "latitude", "longitude"]].drop_duplicates(ignore_index=True)


def predict_frp(observed: pd.DataFrame, cells: pd.DataFrame, start, hours: int = 48) -> pd.DataFrame:
    """:func:`pyrocb.analysis.frp.forecast_frp` for every fire, with two successive firesmoke.ca forecasts."""
    from .analysis.frp import forecast_frp
    client, start = open_client("firesmoke"), _utc(start)
    issued = (start - pd.Timedelta(hours=6)).normalize()  # a forecast begins at 06 UTC
    runs = [client.fetch(day) for day in (issued - pd.Timedelta(days=1), issued)]
    at_cells = [client.at_points(ds, cells["latitude"], cells["longitude"])["FRP"] for ds in runs]
    groups, parts = cells.groupby("fire_idx").indices, []
    for fire_id, rows in observed.groupby("fire_idx"):
        points = groups[fire_id]
        series = forecast_frp(rows.set_index("time")["frp"], *(da.isel(point=points) for da in at_cells), start,
                              hours=hours)
        parts.append(pd.DataFrame({"fire_idx": fire_id, "time": series.index, "frp": series.values}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["fire_idx", "time", "frp"])


def publish(page, target, names=("latest.html",)) -> None:
    """Copy a page to a folder, here or on a server (``user@host:/folder``, through ``scp`` and your SSH keys)."""
    page = Path(page)
    for name in names:
        if ":" in str(target) and not Path(target).is_dir():
            subprocess.run(["scp", "-q", "-B", "--", str(page), f"{str(target).rstrip('/')}/{name}"], check=True)
        else:
            Path(target).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(page, Path(target) / name)


def _land_pft(weather: xr.Dataset, coarse: int, tops, pool) -> xr.Dataset:
    from .elevation import get_elevation
    from .plumes import pft_grid
    from .soundings import coarsen
    weather = coarsen(weather, coarse)
    lat, lon = weather["latitude"].values, weather["longitude"].values
    if lat.ndim == 1:
        lon, lat = np.meshgrid(lon, lat)
    # cells beyond the box are empty, and may lie outside the elevation grid
    filled = np.isfinite(weather["t"]).any(["time", "level"]).values
    height = np.zeros(lat.shape)
    height[filled] = get_elevation(lat[filled], lon[filled], outside=np.nan)
    return pft_grid(weather, height, tops, mask=height > 0, pool=pool)


def _compute(client, run, leads, bbox, fires, table_file, grid_file, coarse, tops, workers) -> None:
    """PFT at the fires and on the map, whichever file is given, for a few forecast hours at a time."""
    tables, grids = [], []
    with process_pool(workers) as pool:
        for k in range(0, len(leads), _BATCH):
            weather = client.fetch_many([(run, lead) for lead in leads[k:k + _BATCH]], bbox, workers=workers)
            if table_file:
                tables.append(fire_pft(weather, fires, plume_top_temperatures=tops, land_only=True, pool=pool))
            if grid_file:
                grids.append(_land_pft(weather, coarse, tops, pool))
            log.info("PFT until +%d h", leads[k:k + _BATCH][-1])
    if table_file:
        order = {f.id: n for n, f in enumerate(fires)}
        table = pd.concat([t for t in tables if len(t)] or tables[:1], ignore_index=True)
        write_table(table.sort_values("fire_idx", key=lambda s: s.map(order), kind="stable"), table_file)
    if grid_file:
        write_netcdf(xr.concat(grids, "time", data_vars="minimal", coords="minimal", compat="override"), grid_file)


def make_dashboard(out, *, client="rrfs", run=None, hours: int = 72, step: int = 2, bbox=NORTH_AMERICA,
                   fires=None, frp: bool = True, frp_days: int = 3, grid: bool = True, grid_coarsen: int = 2,
                   clouds: bool = False, plume_top_temperatures=(-40.0, -20.0), icon=None, publish_to=None,
                   workers: int | None = None) -> Path:
    """Fetch, compute and draw the fire map of one model run; returns the path of the page.

    Everything goes to ``<out>/<YYYYMMDDHH>/``: ``fires.csv``, ``frp_observed.csv``, ``frp_predicted.csv``,
    ``fire_pft.csv``, ``pft_grid.nc`` and ``pft_map_<YYYYMMDDHH>.html``. Files that exist are used again, so an
    interrupted run continues where it stopped; delete one to have it made anew.

    Parameters
    ----------
    client
        A forecast model or its name. It needs steps every ``step`` hours (3 for ``"gfs"``).
    run
        Start of the model run (UTC). Default: the newest one that reaches ``hours`` ahead.
    fires
        :class:`pyrocb.Fire` objects. Default: the fires burning now in the US and Canada, or on the day of ``run`` if
        that is more than two days ago. Prescribed burns are left out, and so are fires without any RAVE power.
    frp, frp_days
        Whether to use observed and predicted power, and how many days of it. If a source is down the map is made without.
    grid, grid_coarsen
        Whether to compute PFT over all land in ``bbox``, averaging n x n model cells first.
    clouds
        Offer the current GOES-East infrared image as a layer.
    icon
        Image file for the browser tab.
    publish_to
        Folder or ``user@host:/folder``; gets the page under its own name and as ``latest.html``.
    """
    client = open_client(client) if isinstance(client, str) else client
    run = latest_run(client, hours) if run is None else _utc(run)
    folder = Path(out) / f"{run:%Y%m%d%H}"
    folder.mkdir(parents=True, exist_ok=True)
    fires = _fires(folder, fires, run, bbox, frp, frp_days)
    log.info("%s run %s, %d fires", client.name, run, len(fires))
    power = _power(folder, fires, run) if frp else {}

    table_file, grid_file = folder / "fire_pft.csv", folder / "pft_grid.nc"
    if not fires and not table_file.exists():
        write_table(fire_pft(None, []), table_file)
    todo = [None if table_file.exists() else table_file, grid_file if grid and not grid_file.exists() else None]
    if any(todo):
        _compute(client, run, list(range(0, hours + 1, step)), bbox, fires, *todo, grid_coarsen, plume_top_temperatures,
                 workers)
    table = pd.read_csv(table_file, parse_dates=["time"], dtype={"fire_idx": str})

    from .plotting import fire_map
    mesh = None
    if grid:
        with xr.open_dataset(grid_file) as ds:
            mesh = ds[["pft"]].load()
    page = folder / f"pft_map_{run:%Y%m%d%H}.html"
    fire_map(fires, table, page, grid=mesh, frp=power, clouds=clouds, icon=icon, workers=workers,
             title=f"{client.name.upper().replace('_', ' ')} run {run:%Y-%m-%d %H} UTC")
    if publish_to:
        publish(page, publish_to, (page.name, "latest.html"))
    return page


def _fires(folder, fires, run, bbox, frp, frp_days) -> list:
    path, observed_file = folder / "fires.csv", folder / "frp_observed.csv"
    if path.exists():
        return read_manifest(path)
    if fires is None:
        old = pd.Timestamp.now("UTC").tz_localize(None) - run > pd.Timedelta(days=2)
        fires = [f for f in active_fires(run if old else None, bbox=bbox) if f.attributes.get("type") != "RX"]
    fires = list(fires)
    if frp and fires:
        try:
            observed, cells = observed_frp(fires, run, frp_days)
        except Exception as exc:  # noqa: BLE001 -- the map is still useful without FRP
            log.warning("no observed FRP: %s", exc)
        else:
            if len(observed):
                burning = set(observed.loc[observed.groupby("fire_idx")["frp"].transform("sum") > 0, "fire_idx"])
                fires = [f for f in fires if f.id in burning]
                write_table(cells[cells["fire_idx"].isin(burning)], folder / "frp_cells.csv")
                write_table(observed[observed["fire_idx"].isin(burning)], observed_file)
            else:
                log.warning("RAVE has no values for these days; keeping all fires")
    write_manifest(fires, path)
    return read_manifest(path)


def _power(folder, fires, run) -> dict:
    """``{fire id: table}`` of observed and predicted FRP, for :func:`pyrocb.plotting.plot_fire`."""
    observed_file, predicted_file = folder / "frp_observed.csv", folder / "frp_predicted.csv"
    if not fires or not observed_file.exists():
        return {}

    def read(path):
        return pd.read_csv(path, parse_dates=["time"], dtype={"fire_idx": str})
    observed = read(observed_file)
    if not predicted_file.exists():
        try:
            cells = pd.read_csv(folder / "frp_cells.csv", dtype={"fire_idx": str})
            write_table(predict_frp(observed, cells, run), predicted_file)
        except Exception as exc:  # noqa: BLE001
            log.warning("no FRP forecast: %s", exc)
    tables = {"FRP, observed (RAVE)": observed}
    if predicted_file.exists():
        tables["FRP, predicted"] = read(predicted_file)
    wide = {name: dict(tuple(t.groupby("fire_idx"))) for name, t in tables.items()}
    return {f.id: pd.DataFrame({name: parts[f.id].set_index("time")["frp"] for name, parts in wide.items() if f.id in parts})
            for f in fires if any(f.id in parts for parts in wide.values())}
