"""From the daily files of an ERA5 run to series and maps for analysis."""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ..parallel import bounded_map

__all__ = ["daily_fields", "seasonal_mean", "combined_index", "high_risk_days", "land_only", "regional_mean",
           "average_onto"]

_DATE = re.compile(r"_(\d{4}-\d{2}-\d{2})\.nc$")


def _files(run_dir, index):
    """``{date: path}``. Files may be sorted into any subfolders."""
    found = {}
    for path in sorted(Path(run_dir).rglob(f"era5_{index}_*.nc")):
        match = _DATE.search(path.name)
        if match:
            found[pd.Timestamp(match.group(1))] = path
    return found


def _read(task):
    path, name, plume_temp, bbox, how = task
    with xr.open_dataset(path) as ds:
        da = ds[name]
        if "plume_temp" in da.dims:
            da = da.sel(plume_temp=plume_temp)
        if bbox is not None:
            west, south, east, north = bbox
            da = da.isel(latitude=np.flatnonzero((ds.latitude >= south) & (ds.latitude <= north)),
                         longitude=np.flatnonzero((ds.longitude >= west) & (ds.longitude <= east)))
        values = da.transpose("time", "latitude", "longitude").values.astype(np.float32)
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            log = np.log10(np.where(values > 0, values, np.nan))
            reduce = np.nanmean if how == "mean" else np.nanmin if name == "pft" else np.nanmax
            day = reduce(log, axis=0)
        return day, da.latitude.values, da.longitude.values


def daily_fields(run_dir, index=("pft", "hdw"), *, years=None, months=None, bbox=None, plume_temp: float = -40.0,
                 how: str = "worst", workers: int | None = None) -> xr.Dataset:
    """One value per day and cell: ``log_pft`` and ``log_hdw``.

    ``how="worst"`` takes the most dangerous hour of the day (lowest PFT, highest HDW), ``"mean"`` the mean
    over its hours. Both are base-10 logarithms, because PFT and HDW span orders of magnitude. ``run_dir`` is the output
    of :func:`pyrocb.era5.run`; ``years`` is ``(first, last)`` or a range. Only days with every index are used.
    """
    if how not in ("worst", "mean"):
        raise ValueError("how must be 'worst' or 'mean'")
    index = (index,) if isinstance(index, str) else tuple(index)
    files = {name: _files(run_dir, name) for name in index}
    days = sorted(set.intersection(*(set(f) for f in files.values())))
    days = [d for d in days if (years is None or min(years) <= d.year <= max(years)) and
            (months is None or d.month in months)]
    if not days:
        raise FileNotFoundError(f"no days with {' and '.join(index)} under {run_dir}")
    tasks = [(str(files[name][d]), name, plume_temp, bbox, how) for name in index for d in days]
    parts = list(bounded_map(_read, tasks, workers=workers, ordered=True))
    _, lat, lon = parts[0]
    dims = ("time", "latitude", "longitude")
    out = xr.Dataset(coords={"time": pd.DatetimeIndex(days), "latitude": lat, "longitude": lon})
    for k, name in enumerate(index):
        out[f"log_{name}"] = dims, np.stack([p[0] for p in parts[k * len(days):(k + 1) * len(days)]])
    return out


def seasonal_mean(daily: xr.DataArray, min_share: float = 0.9) -> xr.DataArray:
    """One map per year: the mean of its days. Years with fewer than ``min_share`` of the usual number
    of days are left out, so that a run in progress does not give odd last years.

    For ``log_pft`` this is a geometric mean, which a few extreme days cannot dominate.
    """
    count = daily.time.dt.year.to_series().value_counts()
    full = count.index[count >= min_share * count.max()]
    return daily.sel(time=daily.time.dt.year.isin(full)).groupby("time.year").mean("time")


def combined_index(z_hdw, z_pft):
    """z(log HDW) - z(log PFT): hot, dry and windy near the ground, and little fire power needed."""
    return z_hdw - z_pft


def high_risk_days(risk: xr.DataArray, percentile: float = 90) -> xr.DataArray:
    """Days per year on which ``risk`` is at or above the cell's own percentile over all years."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        threshold = np.nanpercentile(risk.values, percentile, axis=risk.get_axis_num("time"))
    high = (risk >= risk.isel(time=0, drop=True).copy(data=threshold)).groupby("time.year").sum("time")
    return high.where(risk.notnull().any("time")).astype(float)


def land_only(maps, exclude=("Greenland",)):
    """Set sea, and the listed countries, to NaN (Natural Earth 1:110m; needs regionmask)."""
    import regionmask
    countries = regionmask.defined_regions.natural_earth_v5_0_0.countries_110
    number = countries.mask(maps.longitude, maps.latitude)
    keep = number.notnull()
    for name in exclude:
        keep &= number != countries.map_keys(name)
    return maps.where(keep)


def regional_mean(maps: xr.DataArray, mask=None, weighted: bool = True) -> xr.DataArray:
    """Mean over latitude and longitude, by area unless ``weighted=False``."""
    if mask is not None:
        maps = maps.where(mask)
    if weighted:
        maps = maps.weighted(np.cos(np.deg2rad(maps.latitude)))
    return maps.mean(("latitude", "longitude"))


def _members(source, target, wrap):
    """Index of the target cell that contains each source coordinate, or -1."""
    gap = np.subtract.outer(np.asarray(source, float), np.asarray(target, float))
    if wrap:
        gap = (gap + 180) % 360 - 180
    gap = np.abs(gap)
    nearest = gap.argmin(axis=1)
    half = abs(target[1] - target[0]) / 2
    return np.where(gap[np.arange(len(source)), nearest] <= half + 1e-6, nearest, -1)


def average_onto(field: xr.DataArray, latitude, longitude) -> xr.DataArray:
    """Mean of the points of a fine grid inside each cell of a coarser regular grid (last dims lat, lon).

    For example the 0.25 degree Copernicus fire indices on a 0.5 degree PFT grid. Longitudes may be
    0 to 360 in one and -180 to 180 in the other.
    """
    field = field.transpose(..., "latitude", "longitude")
    latitude, longitude = np.asarray(latitude, float), np.asarray(longitude, float)
    r = _members(field.latitude.values, latitude, False)
    c = _members(field.longitude.values, longitude, True)
    x = field.values[..., r >= 0, :][..., c >= 0]
    cell = (r[r >= 0][:, None] * len(longitude) + c[c >= 0]).ravel()
    lead = x.shape[:-2]
    x = x.reshape(-1, cell.size)
    size = len(latitude) * len(longitude)
    out = np.full((len(x), size), np.nan, np.float32)
    for k, row in enumerate(x):
        ok = np.isfinite(row)
        count = np.bincount(cell[ok], minlength=size)
        total = np.bincount(cell[ok], weights=row[ok], minlength=size)
        out[k, count > 0] = total[count > 0] / count[count > 0]
    dims = field.dims[:-2]
    return xr.DataArray(out.reshape(*lead, len(latitude), len(longitude)), dims=(*dims, "latitude", "longitude"),
                        coords={**{d: field[d] for d in dims}, "latitude": latitude, "longitude": longitude},
                        name=field.name, attrs=field.attrs)
