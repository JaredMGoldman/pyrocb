"""Pressure-level data in one common shape.

Every model source ends up as an :class:`xarray.Dataset` with

* variables ``t`` (K), ``r`` (relative humidity, %), ``gh`` (geopotential height, m),
  ``u`` and ``v`` (m/s);
* dimensions ``time``, ``level`` (hPa) and either ``latitude, longitude``, ``y, x`` (with 2-D
  latitude/longitude coordinates) or a single ``point`` dimension.

:func:`standardize` gets a dataset into that form and :class:`Columns` holds it as plain
``(point, time, level)`` arrays, which is what the PFT/HDW kernels and worker processes use.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import xarray as xr

from ._vendor.pyrometeopy.bufkit import Profile, Sounding, Surface

__all__ = ["VARIABLES", "G0", "Columns", "standardize", "to_columns", "make_sounding", "crop", "coarsen"]

VARIABLES = ("t", "r", "gh", "u", "v")
G0 = 9.80665  # m s-2; geopotential / G0 = geopotential height

_RENAME = {"T": "t", "R": "r", "U": "u", "V": "v", "Z": "z", "ta": "t", "hur": "r", "zg": "gh",
           "ua": "u", "va": "v", "temperature": "t", "relative_humidity": "r",
           "geopotential_height": "gh", "geopotential": "z", "u_component_of_wind": "u",
           "v_component_of_wind": "v"}
_LEVELS = ("level", "isobaricInhPa", "pressure_level", "plev", "pressure")

_EMPTY_PROFILE = {f: (None,) for f in Profile._fields}
_EMPTY_SURFACE = {f: None for f in Surface._fields}


def standardize(ds: xr.Dataset) -> xr.Dataset:
    """Rename variables and coordinates to the common form, and put the surface level first.

    Geopotential (``z``, m2 s-2) is divided by g to give ``gh`` in metres. Longitudes become
    -180..180.
    """
    ds = ds.rename({k: v for k, v in _RENAME.items() if k in ds.variables and v not in ds.variables})
    if "gh" not in ds and "z" in ds:
        ds = ds.assign(gh=(ds["z"] / G0).astype(ds["z"].dtype)).drop_vars("z")
    missing = [v for v in VARIABLES if v not in ds]
    if missing:
        raise ValueError(f"pressure-level dataset lacks {missing}; it has {list(ds.data_vars)}")
    ds = ds[list(VARIABLES)]

    # GRIB readers give both the initialization ("time") and the valid time; soundings need the latter
    if "valid_time" in ds.variables:
        if "valid_time" not in ds.dims:
            if "time" in ds.dims and ds["valid_time"].dims == ("time",):
                ds = ds.assign_coords(time=ds["valid_time"].values)
            elif ds["valid_time"].ndim == 0:
                ds = ds.drop_vars("time", errors="ignore").rename(valid_time="time")
            elif ds["valid_time"].dims == ("step",):
                ds = ds.drop_vars("time", errors="ignore").swap_dims(step="valid_time").rename(valid_time="time")
        else:
            ds = ds.drop_vars("time", errors="ignore").rename(valid_time="time")
        ds = ds.drop_vars("valid_time", errors="ignore")
    if "time" not in ds.coords:
        raise ValueError("dataset has no time or valid_time coordinate")
    if "time" not in ds.dims:
        ds = ds.expand_dims("time")

    level = next((n for n in _LEVELS if n in ds.dims), None)
    if level is None:
        raise ValueError(f"no pressure dimension found (looked for {_LEVELS})")
    if level != "level":
        ds = ds.rename({level: "level"})
    if ds["level"].attrs.get("units") in ("Pa", "pascals") or float(ds["level"].max()) > 2000:
        ds = ds.assign_coords(level=ds["level"] / 100.0)
    if not bool((np.diff(ds["level"].values) < 0).all()):  # sorting copies everything, so only if needed
        ds = ds.sortby("level", ascending=False)

    ds = ds.rename({k: v for k, v in (("lat", "latitude"), ("lon", "longitude")) if k in ds.variables})
    lon = ds["longitude"]
    if float(lon.max()) > 180:
        ds = ds.assign_coords(longitude=(lon.dims, (lon.values + 180) % 360 - 180))
        if lon.ndim == 1 and lon.dims == ("longitude",):
            ds = ds.sortby("longitude")
    return ds.drop_vars([c for c in ds.coords if c not in ("time", "level", "latitude", "longitude")
                         and c not in ds.dims])


def crop(ds: xr.Dataset, bbox) -> xr.Dataset:
    """Keep grid cells inside ``bbox = (west, south, east, north)``."""
    west, south, east, north = bbox
    lat, lon = ds["latitude"], ds["longitude"]
    if lat.ndim == 1 and lat.dims == ("latitude",):
        return ds.isel(latitude=np.flatnonzero((lat.values >= south) & (lat.values <= north)),
                       longitude=np.flatnonzero((lon.values >= west) & (lon.values <= east)))
    inside = (lat >= south) & (lat <= north) & (lon >= west) & (lon <= east)
    if lat.ndim == 1:
        return ds.isel({lat.dims[0]: np.flatnonzero(inside.values)})
    y, x = lat.dims
    rows, cols = np.flatnonzero(inside.any(x).values), np.flatnonzero(inside.any(y).values)
    if not rows.size:
        return ds.isel({y: slice(0, 0), x: slice(0, 0)})
    window = {y: slice(rows[0], rows[-1] + 1), x: slice(cols[0], cols[-1] + 1)}
    return ds.isel(window).where(inside.isel(window))


def coarsen(ds: xr.Dataset, n: int) -> xr.Dataset:
    """Average ``n`` x ``n`` blocks of cells in both horizontal directions."""
    if n <= 1:
        return ds
    lat, lon = ds["latitude"], ds["longitude"]
    dims = lat.dims if lat.ndim == 2 else (lat.dims[0], lon.dims[0])
    if len(set(dims)) != 2:
        raise ValueError("only gridded data can be coarsened")
    return ds.coarsen({d: n for d in dims}, boundary="trim").mean()


@dataclass
class Columns:
    """Profiles as ``(point, time, level)`` arrays, with what is needed to rebuild the grid."""

    fields: dict
    lat: np.ndarray
    lon: np.ndarray
    time: np.ndarray
    level: np.ndarray
    grid_dims: tuple = ("point",)
    grid_shape: tuple = ()
    grid_index: np.ndarray | None = None
    grid_coords: dict | None = None

    def __len__(self):
        return len(self.lat)

    def select(self, index) -> "Columns":
        """The points at ``index`` (slice, integer or boolean array)."""
        return Columns({k: np.ascontiguousarray(v[index]) for k, v in self.fields.items()},
                       self.lat[index], self.lon[index], self.time, self.level)

    def to_grid(self, values: np.ndarray) -> np.ndarray:
        """``(point, ...)`` results -> ``(..., *grid shape)``, NaN where there was no profile."""
        values = np.moveaxis(np.asarray(values), 0, -1)
        if self.grid_index is None:
            return values
        out = np.full(values.shape[:-1] + (int(np.prod(self.grid_shape)),), np.nan, dtype=np.float32)
        out[..., self.grid_index] = values
        return out.reshape(values.shape[:-1] + tuple(self.grid_shape))


def to_columns(ds: xr.Dataset, mask=None) -> Columns:
    """Turn a dataset into :class:`Columns`, skipping cells with no data.

    ``mask`` is an optional boolean array on the horizontal grid (for example land cells).
    """
    ds = standardize(ds)
    lat, lon = ds["latitude"], ds["longitude"]
    if lat.ndim == 0:
        ds = ds.expand_dims("point")
        dims, lat2, lon2 = ("point",), np.atleast_1d(lat.values), np.atleast_1d(lon.values)
    elif lat.ndim == 1 and lat.dims != lon.dims:
        dims = (lat.dims[0], lon.dims[0])
        lon2, lat2 = np.meshgrid(lon.values, lat.values)
    else:
        dims, lat2, lon2 = lat.dims, lat.values, lon.values
    shape = tuple(ds.sizes[d] for d in dims)
    flat = {v: ds[v].transpose("time", "level", *dims).values.reshape(ds.sizes["time"], ds.sizes["level"], -1)
            for v in VARIABLES}
    index = np.arange(flat["t"].shape[2])
    if mask is not None:
        mask = np.asarray(mask, bool)
        if mask.shape != shape:
            raise ValueError(f"mask has shape {mask.shape}, grid has {shape}")
        index = np.flatnonzero(mask)
        flat = {v: a[:, :, index] for v, a in flat.items()}
    keep = np.isfinite(flat["gh"]).any(axis=(0, 1)) & np.isfinite(flat["t"]).any(axis=(0, 1))
    index = index[keep]
    return Columns(
        fields={v: np.ascontiguousarray((a if keep.all() else a[:, :, keep]).transpose(2, 0, 1)) for v, a in flat.items()},
        lat=lat2.ravel()[index].astype(float), lon=lon2.ravel()[index].astype(float),
        time=ds["time"].values.astype("datetime64[ns]"), level=ds["level"].values.astype(float),
        grid_dims=dims, grid_shape=shape, grid_index=index,
        grid_coords={k: ds[k].variable for k in ("latitude", "longitude") if ds[k].ndim})


def make_sounding(pressure, temperature, dewpoint, u, v, height, time=None) -> Sounding:
    """One sounding from plain arrays, surface level first.

    Units: hPa, deg C, deg C, m/s, m/s, m above sea level.
    """
    columns = [tuple(np.asarray(a)) for a in (pressure, temperature, dewpoint, u, v, height)]
    if len({len(c) for c in columns}) != 1:
        raise ValueError("all profile arrays must have the same length")
    p, t, td, u, v, z = columns
    if len(p) > 1 and p[0] < p[-1]:
        p, t, td, u, v, z = (c[::-1] for c in (p, t, td, u, v, z))
    return Sounding(
        Profile(**{**_EMPTY_PROFILE, "time": (time,), "pressure": p, "temp": t, "dewpoint": td,
                   "uWind": u, "vWind": v, "hgt": z, "elevation": float(z[0])}),
        Surface(**{**_EMPTY_SURFACE, "temp": t[0], "dewpoint": td[0]}))
