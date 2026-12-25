"""Gridded PFT and HDW from ERA5, for one day or for decades.

ERA5 pressure-level data come from NSF NCAR's public copy on AWS (``s3://nsf-ncar-era5``, RDA
dataset d633000): no account needed. Files are global, one per variable and day, about 7 GB per
day in total, so long runs download the next days while the current one computes.

>>> from pyrocb import era5
>>> ds = era5.load_day("2020-09-08", hours=[18, 21], bbox=(-125, 32, -104, 49))
>>> era5.run(era5.season_days(2018, 2020, months=[6, 7, 8]), "output/", bbox=(-170, 15, -50, 75))
"""
from __future__ import annotations

import logging
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from . import config
from .elevation import elevation_on_grid
from .io import write_netcdf
from .parallel import bounded_map, process_pool, run_days
from .plumes import PLUME_TOP_TEMPERATURES, hdw_grid, pft_grid
from .soundings import G0, crop

__all__ = ["download_day", "load_day", "daily_field", "static_grid", "season_days", "run"]

log = logging.getLogger(__name__)

BUCKET = "nsf-ncar-era5"
_LSM = f"{BUCKET}/e5.oper.invariant/197901/e5.oper.invariant.128_172_lsm.ll025sc.1979010100_1979010100.nc"
# our name -> (name in the file, short name, parameter id, grid)
_FILES = {"t": ("T", "t", 130, "ll025sc"), "gh": ("Z", "z", 129, "ll025sc"), "u": ("U", "u", 131, "ll025uv"),
          "v": ("V", "v", 132, "ll025uv"), "r": ("R", "r", 157, "ll025sc")}
HOURS = (0, 3, 6, 9, 12, 15, 18, 21)


def _s3():
    import s3fs
    return s3fs.S3FileSystem(anon=True, skip_instance_cache=True)


def _raw_dir(day: pd.Timestamp) -> Path:
    return config.data_dir("era5_raw", f"{day:%Y-%m-%d}", create=False)


def _get(key: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
        _s3().get(key, str(tmp))
        os.replace(tmp, path)
    return path


def download_day(day) -> dict:
    """Download the five files of a day (in parallel) and return ``{variable: path}``."""
    day = pd.Timestamp(day).normalize()

    def fetch(name):
        _, short, number, grid = _FILES[name]
        fname = f"e5.oper.an.pl.128_{number:03d}_{short}.{grid}.{day:%Y%m%d}00_{day:%Y%m%d}23.nc"
        return name, _get(f"{BUCKET}/e5.oper.an.pl/{day:%Y%m}/{fname}", _raw_dir(day) / fname)

    with ThreadPoolExecutor(len(_FILES)) as pool:
        return dict(pool.map(fetch, _FILES))


def _block_mean(a, n):
    if n <= 1:
        return a
    ny, nx = a.shape[-2] // n * n, a.shape[-1] // n * n
    return a[..., :ny, :nx].reshape(*a.shape[:-2], ny // n, n, nx // n, n).mean(axis=(-3, -1))


def _decode(task):
    """Read some hours of one variable. Files hold one hour per chunk, so only those hours are
    decompressed; this is about three times faster than selecting with xarray."""
    import netCDF4
    name, path, day, hours, coarsen, bbox = task
    with netCDF4.Dataset(path) as nc:
        var = nc.variables[_FILES[name][0]]
        var.set_auto_maskandscale(False)
        t = nc.variables["time"]
        times = pd.DatetimeIndex(netCDF4.num2date(t[:], t.units, only_use_cftime_datetimes=False,
                                                  only_use_python_datetimes=True))
        wanted = [day + pd.Timedelta(hours=int(h)) for h in hours]
        a = np.stack([np.asarray(var[times.get_loc(w)]) for w in wanted]).astype(np.float32)
        lat = np.asarray(nc.variables["latitude"][:], float)
        lon = (np.asarray(nc.variables["longitude"][:], float) + 180) % 360 - 180
        level = np.asarray(nc.variables["level"][:], float)
    if lat[0] < lat[-1]:
        a, lat = a[:, :, ::-1], lat[::-1]
    first = int(np.argmin(lon))
    a, lon = np.roll(a, -first, axis=-1), np.roll(lon, -first)
    order = np.argsort(level)[::-1]
    a = _block_mean(a[:, order], coarsen)  # before cropping, so blocks do not depend on bbox
    lat, lon = _coarse_axis(lat, coarsen), _coarse_axis(lon, coarsen)
    if name == "gh":
        a = a / np.float32(G0)  # geopotential to height
    da = xr.DataArray(a.astype(np.float32), dims=("time", "level", "latitude", "longitude"), name=name,
                      coords={"time": pd.DatetimeIndex(wanted), "level": level[order], "latitude": lat,
                              "longitude": lon})
    if bbox is not None:
        da = crop(da, bbox)
    return name, da.copy(data=np.ascontiguousarray(da.values))


def _coarse_axis(x, n):
    return x if n <= 1 else x[:len(x) // n * n].reshape(-1, n).mean(axis=1)


def load_day(day, hours=HOURS, bbox=None, coarsen: int = 1, *, workers: int = 5) -> xr.Dataset:
    """ERA5 pressure-level data for some hours (UTC) of a day, downloading it if needed.

    ``bbox`` is ``(west, south, east, north)``; ``coarsen=2`` averages the 0.25 degree grid to 0.5.
    """
    day = pd.Timestamp(day).normalize()
    tasks = [(name, str(path), day, tuple(hours), coarsen, bbox) for name, path in download_day(day).items()]
    if workers <= 1:
        return xr.Dataset(dict(map(_decode, tasks)))
    with process_pool(min(workers, len(tasks))) as pool:
        return xr.Dataset(dict(pool.map(_decode, tasks)))


def _field_task(task):
    day, name, level, hours, bbox, coarsen = task
    _, short, number, grid = _FILES[name]
    fname = f"e5.oper.an.pl.128_{number:03d}_{short}.{grid}.{day:%Y%m%d}00_{day:%Y%m%d}23.nc"
    local = _raw_dir(day) / fname
    if local.exists():
        source = open(local, "rb")
    else:
        source = _s3().open(f"{BUCKET}/e5.oper.an.pl/{day:%Y%m}/{fname}", block_size=2 ** 22, cache_type="readahead")
    with source, xr.open_dataset(source, engine="h5netcdf") as ds:
        da = ds[_FILES[name][0]].sel(level=level).sel(time=[day + pd.Timedelta(hours=int(h)) for h in hours])
        lat = ds.latitude.values.astype(float)
        lon = (ds.longitude.values.astype(float) + 180) % 360 - 180
        a = da.values.astype(np.float64).mean(axis=0)
    first = int(np.argmin(lon))
    a, lon = _block_mean(np.roll(a, -first, axis=-1), coarsen), _coarse_axis(np.roll(lon, -first), coarsen)
    out = xr.DataArray((a / G0 if name == "gh" else a).astype(np.float32), dims=("latitude", "longitude"), name=name,
                       coords={"latitude": _coarse_axis(lat, coarsen), "longitude": lon})
    return crop(out, bbox) if bbox is not None else out


def daily_field(days, name: str = "gh", level: float = 500, hours=(18, 21), bbox=None, coarsen: int = 4,
                *, workers: int | None = None) -> xr.DataArray:
    """One pressure level of one variable (``gh``, ``t``, ``r``, ``u`` or ``v``), averaged over some hours.

    Only the hours needed are read from the public bucket, or from the raw files if they are on disk. The
    defaults give the 500 hPa height on a 1 degree grid, for :mod:`pyrocb.analysis.analogues`.
    """
    days = pd.DatetimeIndex(days).normalize()
    tasks = [(d, name, level, tuple(hours), bbox, coarsen) for d in days]
    parts = list(bounded_map(_field_task, tasks, workers=workers, ordered=True))
    return xr.concat(parts, dim=pd.Index(days, name="time"), coords="minimal", compat="override")


def static_grid(bbox=None, coarsen: int = 1, min_land_fraction: float = 0.5, min_latitude: float = -60.0) -> xr.Dataset:
    """ERA5 land mask and ETOPO elevation (cell mean and max) on the ERA5 grid.

    Land is ``lsm >= min_land_fraction``; ``min_latitude`` leaves out Antarctica.
    """
    path = _get(_LSM, config.data_dir("era5_raw") / _LSM.rsplit("/", 1)[1])
    with xr.open_dataset(path) as nc:
        lsm = nc["LSM"].isel(time=0, drop=True).load()
    lsm = lsm.assign_coords(longitude=(lsm.longitude + 180) % 360 - 180)
    lsm = lsm.sortby("longitude").sortby("latitude", ascending=False)
    if coarsen > 1:
        lsm = lsm.coarsen(latitude=coarsen, longitude=coarsen, boundary="trim").mean()
    lats, lons = lsm.latitude.values, lsm.longitude.values
    dims = ("latitude", "longitude")
    ds = xr.Dataset({"lsm": lsm.astype(np.float32),
                     "elevation_mean": (dims, elevation_on_grid(lats, lons, "mean"), {"units": "m"}),
                     "elevation_max": (dims, elevation_on_grid(lats, lons, "max"), {"units": "m"})})
    ds["land"] = (ds.lsm >= min_land_fraction) & (ds.latitude >= min_latitude)
    ds["land"].attrs = {}
    return crop(ds, bbox) if bbox is not None else ds


def season_days(first_year: int, last_year: int, months=(6, 7, 8), stride: int = 1) -> list:
    """Every ``stride``-th day of each month, counted from the 1st."""
    return [day for year in range(first_year, last_year + 1) for month in months
            for day in pd.date_range(f"{year}-{month:02d}-01", periods=pd.Period(f"{year}-{month:02d}").days_in_month)
            [::stride]]


def output_path(out_dir, day, index: str = "pft") -> Path:
    """``<out_dir>/<year>/era5_pft_<date>.nc``, with HDW in ``<out_dir>/hdw/<year>``."""
    folder = Path(out_dir) if index == "pft" else Path(out_dir) / index
    return folder / f"{day.year}" / f"era5_{index}_{day:%Y-%m-%d}.nc"


def _compute(day, data, pool, *, index, out_dir, grid, elevation, plume_top_temperatures, keep_raw, bbox, coarsen):
    height, land = grid[f"elevation_{elevation}"], grid["land"]
    for name in index:
        path = output_path(out_dir, day, name)
        if path.exists():
            continue
        if name == "pft":
            out = pft_grid(data, height, plume_top_temperatures, mask=land, pool=pool)
            out = out.assign({"land": land.astype(np.int8),
                              **{v: grid[v].astype(np.float32) for v in ("elevation_mean", "elevation_max", "lsm")}})
        else:
            out = hdw_grid(data, height, mask=land, pool=pool)
        out.attrs.update(source="ERA5 pressure levels (NSF NCAR RDA d633000); ETOPO 2022 60 arc-second elevation",
                         surface=f"ETOPO {elevation} over each grid cell", grid=f"{0.25 * coarsen:g} degrees")
        write_netcdf(out, path)
    if not keep_raw:
        shutil.rmtree(_raw_dir(day), ignore_errors=True)


def run(days, out_dir, *, index=("pft",), hours=HOURS, bbox=None, coarsen: int = 1, elevation: str = "mean",
        plume_top_temperatures=PLUME_TOP_TEMPERATURES, workers: int | None = None, prefetch: int = 2,
        keep_raw: bool = False, attempts: int = 3) -> list:
    """Compute PFT and/or HDW over land for many days, one NetCDF file per day and index.

    Days whose files exist are skipped, so an interrupted run continues where it stopped (use a new
    ``out_dir`` when changing the settings). Failed days are retried, the last time from a fresh
    download; those that still fail are returned and listed in ``<out_dir>/failed_days.txt``.

    Parameters
    ----------
    index
        ``"pft"``, ``"hdw"`` or both.
    elevation
        ``"mean"`` or ``"max"`` of the ETOPO heights inside each cell.
    prefetch
        Days downloaded and decoded ahead. Each global day needs about 6 GB of memory.
    keep_raw
        Keep the downloads (about 7 GB per day) for later runs.
    """
    index = (index,) if isinstance(index, str) else tuple(index)
    if not set(index) <= {"pft", "hdw"}:
        raise ValueError("index must be 'pft', 'hdw' or both")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    days = [pd.Timestamp(d).normalize() for d in days]
    todo = [d for d in days if not all(output_path(out_dir, d, name).exists() for name in index)]
    log.info("%d of %d days to compute", len(todo), len(days))
    if not todo:
        return []
    grid = static_grid(bbox, coarsen).load()

    def on_retry(day, attempt):
        if attempt == attempts - 1:  # a complete but corrupt file would fail every time
            shutil.rmtree(_raw_dir(day), ignore_errors=True)

    failed = run_days(
        todo, partial(load_day, hours=hours, bbox=bbox, coarsen=coarsen),
        partial(_compute, index=index, out_dir=out_dir, grid=grid, elevation=elevation, keep_raw=keep_raw,
                plume_top_temperatures=plume_top_temperatures, bbox=bbox, coarsen=coarsen),
        workers=workers, prefetch=prefetch, attempts=attempts, on_retry=on_retry)
    listing = out_dir / "failed_days.txt"
    if failed:
        listing.write_text("".join(f"{d:%Y-%m-%d}\n" for d in failed))
    else:
        listing.unlink(missing_ok=True)
    return failed
