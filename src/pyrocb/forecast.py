"""From a list of fires to a day of fire-level PFT.

NGFS and the fire pipelines count days from 06 to 06 UTC, so that a North American afternoon and
evening stay together. :func:`ngfs_day` gives the bounds of such a day and :func:`freshest_runs` the
model runs that describe it best: an analysis where there is one, else the 3 h forecast from the
run before.
"""
from __future__ import annotations

import logging

import pandas as pd
import xarray as xr

from .aggregate import FireJob, fire_pft
from .cache import SoundingCache
from .clients import open_client
from .clients.base import _utc, join_times

__all__ = ["ngfs_day", "freshest_runs", "fetch_day", "fire_pft_for_day", "FireJob"]

log = logging.getLogger(__name__)


def ngfs_day(day) -> tuple:
    """``(start, end)`` of the 06-06 UTC day that starts on the given date."""
    start = _utc(day).normalize() + pd.Timedelta(hours=6)
    return start, start + pd.Timedelta(days=1)


def freshest_runs(start, hours: int = 24, step: int = 3, cycle: int = 6) -> list:
    """``(run time, lead hours)`` pairs giving one field every ``step`` hours from ``start``.

    ``cycle`` is the number of hours between model runs; use 1 for hourly analyses.
    """
    runs = []
    for valid in pd.date_range(_utc(start), periods=hours // step, freq=f"{step}h"):
        lead = valid.hour % cycle
        runs.append((valid - pd.Timedelta(hours=lead), lead))
    return runs


def fetch_day(client, start, bbox=None, *, hours: int = 24, step: int = 3, cycle: int = 6, coarsen: int = 1,
              workers: int | None = 4) -> xr.Dataset:
    """Pressure-level fields for ``hours`` hours from ``start``, from the freshest model runs.

    A missing run is replaced by the one before it (same valid time, longer forecast). Valid times
    that neither covers are left out with a warning.

    ``client`` is a model client or its name, for example ``"gfs"``.
    """
    client = open_client(client) if isinstance(client, str) else client
    runs = freshest_runs(start, hours, step, cycle)
    try:
        return client.fetch_many(runs, bbox, coarsen, workers)
    except Exception as exc:  # noqa: BLE001 -- find out below which of the runs is the problem
        log.warning("%s; trying the runs one at a time", exc)
    parts = []
    for run, lead in runs:
        for back in (0, cycle):
            try:
                parts.append(client.fetch(run - pd.Timedelta(hours=back), lead + back, bbox, coarsen))
                break
            except Exception as exc:  # noqa: BLE001
                log.warning("%s run %s +%d h not available: %s", client.name, run - pd.Timedelta(hours=back),
                            lead + back, exc)
    if not parts:
        raise RuntimeError(f"no {client.name} data for {start}")
    return join_times(parts)


def fire_pft_for_day(fires, day, client="gfs", *, bbox=None, margin: float = 1.0, step: int = 3, cycle: int = 6,
                     coarsen: int = 1, cache=None, workers: int | None = None, **options) -> pd.DataFrame:
    """Fetch a 06-06 UTC day of model data around some fires and compute their PFT.

    ``bbox`` defaults to a box around the fires plus ``margin`` degrees. With ``cache`` (a path) the
    soundings are also stored in a :class:`pyrocb.SoundingCache` for later use. Other options go to
    :func:`pyrocb.fire_pft`. Soundings over the sea are left out unless ``land_only=False``.
    """
    options.setdefault("land_only", True)
    start, end = ngfs_day(day)
    if bbox is None:
        from .clients.base import bounds_of
        bbox = tuple(round(float(x), 2) for x in bounds_of(fires, margin))
    ds = fetch_day(client, start, bbox, step=step, cycle=cycle, coarsen=coarsen)
    if cache is not None:
        SoundingCache(cache).add(ds, source=client if isinstance(client, str) else client.name, workers=workers)
    return fire_pft(ds, fires, start=start, end=end, workers=workers, **options)
