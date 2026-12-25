"""Surface elevation from ETOPO 2022 (NOAA NCEI).

``get_elevation(lat, lon)`` returns the height of the nearest grid cell. By default that comes from the
global 30 arc-second grid (about 1 km; 1.6 GB, downloaded once), of which only the tiles needed are read.

PFT depends on the surface height, so the grid matters: for 400 PFT values at fires in western North America,
going from 30 to 60 arc-seconds changed the height by a median of 48 m and PFT by a median of 3 %, but by more
than 26 % in one case out of ten. Compare results only when they used the same grid.

Set ``PYROCB_ELEVATION_FILE`` to use another grid, either

* an ETOPO NetCDF file (variables ``lat``, ``lon``, ``z``), or
* an ``.npz`` file with ``lat``, ``lon`` and ``elev`` on a regular grid. :func:`save_subset`
  makes one for a region: small enough to copy to other machines.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import config
from .io import download

__all__ = ["get_elevation", "elevation_on_grid", "etopo_path", "save_subset", "ElevationGrid"]

_URL = ("https://www.ngdc.noaa.gov/thredds/fileServer/global/ETOPO2022/{res}s/"
        "{res}s_surface_elev_netcdf/ETOPO_2022_v1_{res}s_N90W180_surface.nc")


class _Tiles:
    """Reads a large NetCDF grid in square tiles and keeps the most recent ones."""

    SIZE = 1200

    def __init__(self, path):
        import netCDF4
        self._nc = netCDF4.Dataset(path)
        self.lat, self.lon = (np.asarray(self._nc[v][:], float) for v in ("lat", "lon"))
        self._tile = lru_cache(maxsize=64)(self._read)

    def _read(self, i, j):
        n = self.SIZE
        block = np.ma.filled(self._nc["z"][i * n:(i + 1) * n, j * n:(j + 1) * n].astype(float), np.nan)
        return np.rint(block).astype(np.float32)

    def __getitem__(self, index):
        row, col = np.broadcast_arrays(*index)
        out = np.empty(row.shape, np.float32)
        tile = (row // self.SIZE) * 100_000 + col // self.SIZE
        for t in np.unique(tile):
            here = tile == t
            out[here] = self._tile(int(t) // 100_000, int(t) % 100_000)[row[here] % self.SIZE, col[here] % self.SIZE]
        return out


class ElevationGrid:
    """A regular latitude/longitude grid with nearest-cell lookup."""

    def __init__(self, lat, lon, elevation):
        self.lat, self.lon, self.elevation = np.asarray(lat, float), np.asarray(lon, float), elevation
        self.dlat = (self.lat[-1] - self.lat[0]) / (len(self.lat) - 1)
        self.dlon = (self.lon[-1] - self.lon[0]) / (len(self.lon) - 1)

    @classmethod
    def open(cls, path) -> "ElevationGrid":
        path = Path(path)
        if path.suffix == ".npz":
            with np.load(path) as f:
                return cls(f["lat"], f["lon"], f["elev"])
        tiles = _Tiles(path)
        return cls(tiles.lat, tiles.lon, tiles)

    def __call__(self, lat, lon, outside=None):
        lat_a, lon_a = np.asarray(lat, float), np.asarray(lon, float)
        row = np.rint((lat_a - self.lat[0]) / self.dlat)
        col = np.rint((lon_a - self.lon[0]) / self.dlon)
        # half a cell of slack covers points on the outer edge of the grid
        beyond = (row < -1) | (row > len(self.lat)) | (col < -1) | (col > len(self.lon))
        if outside is None and np.any(beyond):
            raise ValueError(f"{int(np.sum(beyond))} point(s) outside the elevation grid "
                             f"({self.lat.min():g}..{self.lat.max():g} N, {self.lon.min():g}..{self.lon.max():g} E); "
                             "set PYROCB_ELEVATION_FILE to a grid that covers them")
        row = np.clip(row, 0, len(self.lat) - 1).astype(np.int64)
        col = np.clip(col, 0, len(self.lon) - 1).astype(np.int64)
        values = self.elevation[row, col].astype(float)
        if outside is not None:
            values = np.where(beyond, outside, values)
        return float(values) if np.ndim(lat) == 0 and np.ndim(lon) == 0 else values


def etopo_path(resolution: int = 30) -> Path:
    """The global ETOPO 2022 surface file at 30 or 60 arc-seconds, downloaded if needed."""
    if resolution not in (30, 60):
        raise ValueError("resolution must be 30 or 60 arc-seconds")
    url = _URL.format(res=resolution)
    return download(url, config.data_dir("elevation") / url.rsplit("/", 1)[1], tries=8)


@lru_cache(maxsize=2)
def _grid(path: str) -> ElevationGrid:
    return ElevationGrid.open(path)


def get_elevation(lat, lon, outside=None):
    """Surface height (m above sea level) at points; scalars or arrays, longitude -180..180.

    Points beyond the elevation grid are an error, or get the value ``outside`` if that is given.
    """
    return _grid(str(config.elevation_file() or etopo_path()))(lat, lon, outside)


def save_subset(bbox, path, resolution: int = 30) -> Path:
    """Cut ``bbox = (west, south, east, north)`` out of ETOPO and save it as ``.npz``."""
    import xarray as xr
    west, south, east, north = bbox
    path = Path(path).with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    with xr.open_dataset(etopo_path(resolution)) as ds:
        part = ds["z"].sel(lat=slice(south, north), lon=slice(west, east))
        np.savez_compressed(path, lat=part["lat"].values, lon=part["lon"].values,
                            elev=np.rint(part.values).astype(np.int16))
    return path


def elevation_on_grid(lats, lons, statistic: str = "mean") -> np.ndarray:
    """Mean or max land elevation inside each cell of a regular global or regional grid.

    ``lats`` and ``lons`` are cell centres. Only ETOPO pixels above sea level count, so coastal
    cells are not pulled down by the sea floor; cells without any get 0 m. Uses the 60 arc-second file
    (480 MB), which is ample for means over 0.25 degrees or more. Cached on disk.
    """
    if statistic not in ("mean", "max"):
        raise ValueError("statistic must be 'mean' or 'max'")
    lats, lons = np.asarray(lats, float), np.asarray(lons, float)
    name = (f"etopo2022_cells_{lats[0]:g}_{lats[-1]:g}_{len(lats)}_{lons[0]:g}_{lons[-1]:g}_{len(lons)}.npz")
    cache = config.data_dir("elevation") / name
    if not cache.exists():
        mean, peak = _bin_etopo(lats, lons)
        tmp = cache.with_name(f"{os.getpid()}_{cache.name}")
        np.savez_compressed(tmp, mean=mean, max=peak)
        os.replace(tmp, cache)
    with np.load(cache) as f:
        return f[statistic]


def _bin_etopo(lats, lons):
    import xarray as xr
    dlat, dlon = float(lats[1] - lats[0]), float(lons[1] - lons[0])
    n_lat, n_lon = len(lats), len(lons)
    wraps = np.isclose(n_lon * dlon, 360)
    total, count = np.zeros(n_lat * n_lon), np.zeros(n_lat * n_lon)
    peak = np.full(n_lat * n_lon, -np.inf)
    with xr.open_dataset(etopo_path(60)) as ds:
        e_lat, e_lon = ds["lat"].values, ds["lon"].values
        col = np.round((e_lon - lons[0]) / dlon).astype(np.int64)
        if wraps:
            col %= n_lon
        col_ok = (col >= 0) & (col < n_lon)
        for start in range(0, len(e_lat), 600):
            row = np.round((e_lat[start:start + 600] - lats[0]) / dlat).astype(np.int64)
            row_ok = (row >= 0) & (row < n_lat)
            if not row_ok.any():
                continue
            block = ds["z"].isel(lat=slice(start, start + 600)).values.astype(float)[row_ok][:, col_ok]
            index = (row[row_ok][:, None] * n_lon + col[col_ok][None, :]).ravel()
            values = block.ravel()
            land = values > 0
            index, values = index[land], values[land]
            total += np.bincount(index, weights=values, minlength=total.size)
            count += np.bincount(index, minlength=count.size)
            np.maximum.at(peak, index, values)
    mean = (total / np.maximum(count, 1)).reshape(n_lat, n_lon)
    return mean, np.where(np.isfinite(peak), peak, 0.0).reshape(n_lat, n_lon)
