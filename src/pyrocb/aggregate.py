"""PFT for fires: average the soundings around each fire, hour by hour.

For every fire, time and plume-top temperature:

1. take the soundings inside the fire's polygon widened by ``padding`` degrees;
2. compute PFT for each, all with the fire's own surface elevation;
3. average PFT, wind, potential temperature excess and density over the soundings;
4. solve the PFT formula for z_fc, so that the reported height, factors and PFT agree.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Iterable, Iterator

import numpy as np
import pandas as pd
import shapely
import xarray as xr

from .cache import SoundingCache
from .fires import Fire
from .parallel import bounded_map
from .plumes import _ENGINES, MOISTURE_RATIO, PFT_VARIABLES, PLUME_TOP_TEMPERATURES, free_convection_height, iter_soundings
from .soundings import Columns, standardize, to_columns

__all__ = ["fire_pft", "fire_pft_batch", "FireJob", "COLUMNS"]

log = logging.getLogger(__name__)

#: Columns of the result tables.
COLUMNS = ["fire_name", "fire_idx", "time", "plume_temp", *PFT_VARIABLES, "fire_elevation"]
_AVERAGED = [v for v in PFT_VARIABLES if v != "z_fc"]


@dataclass
class FireJob:
    """The fires of one day and where their soundings are, for :func:`fire_pft_batch`.

    ``source`` is a dataset, a :class:`SoundingCache` or a list of caches (a 06-06 UTC day can span
    two calendar-day files). ``start``/``end`` limit the valid times to ``start <= time < end``.
    """

    source: object
    fires: list
    label: object = None
    start: object = None
    end: object = None
    _remaining: int = field(default=0, repr=False)


def _average(fire: Fire, elevation: float, rows: list) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["time", "plume_temp", *PFT_VARIABLES])
    if df.empty:
        return pd.DataFrame(columns=COLUMNS)
    mean = df.groupby(["time", "plume_temp"], as_index=False)[_AVERAGED].mean()
    mean["z_fc"] = [free_convection_height(*x) for x in
                    zip(mean["pft"], mean["mean_wind_mps"], mean["d_theta_fc"], mean["density"])]
    mean["fire_name"], mean["fire_idx"], mean["fire_elevation"] = fire.name, fire.id, elevation
    return mean[COLUMNS]


def _soundings_near(source, footprint, start, end):
    """``(time, sounding)`` pairs inside a polygon."""
    if isinstance(source, Columns):
        for _, j, sounding in iter_soundings(source):
            yield source.time[j], sounding
        return
    for path in source:
        for sounding, ((lat, lon), time, _) in SoundingCache(path, create=False).iter_records(
                footprint.bounds, start, end):
            if footprint.intersects(shapely.Point(lon, lat)):
                yield time, sounding


def _near_fires(ds, footprints) -> np.ndarray:
    """Which grid cells lie in the bounding box of a footprint, so that the others are never copied."""
    lat, lon = ds["latitude"], ds["longitude"]
    if lat.ndim == 1 and lat.dims != lon.dims:
        lon, lat = np.meshgrid(lon.values, lat.values)
    lat, lon = np.atleast_1d(np.asarray(lat)), np.atleast_1d(np.asarray(lon))
    near = np.zeros(lat.shape, bool)
    for footprint in footprints:
        west, south, east, north = footprint.bounds
        near |= (lat >= south) & (lat <= north) & (lon >= west) & (lon <= east)
    return near


def _fire_task(task):
    job, fire, elevation, source, temps, padding, moisture_ratio, engine, start, end = task
    kernel = _ENGINES[engine]
    rows = []
    footprint = None if isinstance(source, Columns) else fire.footprint(padding)
    for time, sounding in _soundings_near(source, footprint, start, end):
        for top in temps:
            result = kernel(sounding, moisture_ratio=moisture_ratio, fire_elevation=elevation, MAX_PLUME_TOP_T=top)
            values = [np.nan] * len(PFT_VARIABLES) if result is None else \
                [np.nan if x is None else float(x) for x in result]
            rows.append((pd.Timestamp(time), top, *values))
    return job, _average(fire, elevation, rows)


def _on_land(columns: Columns) -> Columns:
    from .elevation import get_elevation
    return columns.select(get_elevation(columns.lat, columns.lon, outside=np.nan) > 0) if len(columns) else columns


def _tasks(jobs, state, temps, padding, moisture_ratio, engine, land_only):
    """One task per fire. Workers read their own soundings from the caches, so no records pass
    through this process. Elevations are looked up here, so only this process loads that grid."""
    for k, job in enumerate(jobs):
        state[k] = job
        columns = times = None
        if isinstance(job.source, (xr.Dataset, Columns)):
            footprints = [fire.footprint(padding) for fire in job.fires]
            columns = job.source
            if isinstance(columns, xr.Dataset):
                columns = standardize(columns)
                columns = to_columns(columns, _near_fires(columns, footprints))
            if land_only:
                columns = _on_land(columns)
            points = shapely.points(columns.lon, columns.lat)
            times = _time_mask(columns.time, job.start, job.end)
        else:
            caches = job.source if isinstance(job.source, (list, tuple)) else [job.source]
            paths = [getattr(c, "path", c) for c in caches]
        tasks = []
        for n, fire in enumerate(job.fires):
            if columns is None:
                source = paths
            else:
                inside = shapely.intersects(footprints[n], points)
                if not inside.any():
                    continue
                part = columns.select(inside)
                source = Columns({v: a[:, times] for v, a in part.fields.items()}, part.lat, part.lon,
                                 part.time[times], part.level)
            tasks.append((k, fire, fire.surface_elevation(), source, temps, padding, moisture_ratio, engine,
                          job.start, job.end))
        job._remaining = len(tasks)
        if not tasks:
            yield None, k
        for task in tasks:
            yield task, k


def _time_mask(times, start, end):
    index = pd.DatetimeIndex(times)
    keep = np.ones(len(index), bool)
    for bound, op in ((start, index.__ge__), (end, index.__lt__)):
        if bound is not None:
            t = pd.Timestamp(bound)
            keep &= op(t.tz_convert("UTC").tz_localize(None) if t.tzinfo else t)
    return keep


def _run(item):
    task, k = item
    return (k, None) if task is None else _fire_task(task)


def fire_pft_batch(jobs: Iterable[FireJob], *, plume_top_temperatures=PLUME_TOP_TEMPERATURES,
                   padding: float = 0.3, moisture_ratio: float = MOISTURE_RATIO, workers: int | None = None,
                   engine: str = "fast", land_only: bool = False, pool=None,
                   progress: bool = False) -> Iterator[tuple[FireJob, pd.DataFrame]]:
    """Fire PFT for many days, yielding ``(job, table)`` as each day finishes.

    All days share one pool, so workers never sit idle while the last large fire of a day
    completes. ``jobs`` may be a generator: a day is only prepared once workers are free.

    ``land_only`` leaves out soundings over the sea (ETOPO at or below 0 m), which would otherwise count towards coastal
    fires. It applies to datasets; a :class:`SoundingCache` is used as it is.
    """
    temps = tuple(float(t) for t in plume_top_temperatures)
    state: dict[int, FireJob] = {}
    parts: dict[int, list] = {}
    results = bounded_map(_run, _tasks(jobs, state, temps, padding, moisture_ratio, engine, land_only),
                          workers=workers, pool=pool, progress="fires" if progress else None)
    for k, table in results:
        job = state[k]
        if table is not None:
            job._remaining -= 1
            if len(table):
                parts.setdefault(k, []).append(table)
        if job._remaining == 0:
            done = parts.pop(k, [])
            del state[k]
            order = {f.id: n for n, f in enumerate(job.fires)}
            out = pd.concat(done, ignore_index=True) if done else pd.DataFrame(columns=COLUMNS)
            out = out.sort_values(["fire_idx", "time", "plume_temp"], kind="stable",
                                  key=lambda s: s.map(order) if s.name == "fire_idx" else s)
            yield job, out.reset_index(drop=True)


def fire_pft(source, fires: list[Fire], *, start=None, end=None, **options) -> pd.DataFrame:
    """PFT averaged over the soundings around each fire.

    Parameters
    ----------
    source
        A pressure-level dataset, a :class:`SoundingCache`, or a list of caches.
    fires
        :class:`pyrocb.Fire` objects; see :mod:`pyrocb.fires` for ways to make them.
    start, end
        Only use valid times with ``start <= time < end``.
    options
        ``plume_top_temperatures``, ``padding`` (degrees), ``moisture_ratio``, ``workers``,
        ``engine``, ``land_only``, ``pool`` and ``progress``, as for :func:`fire_pft_batch`.

    Returns
    -------
    DataFrame with one row per fire, time and plume-top temperature; columns :data:`COLUMNS`.
    """
    if not fires:
        return pd.DataFrame(columns=COLUMNS)
    _, table = next(iter(fire_pft_batch([FireJob(source, list(fires), start=start, end=end)], **options)))
    return table
