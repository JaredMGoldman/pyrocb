"""Empirical orthogonal functions of maps that vary from year to year."""
from __future__ import annotations

import numpy as np
import xarray as xr

__all__ = ["eof"]


def eof(maps: xr.DataArray, n_modes: int = 4, dim: str = "year", lat: str = "latitude") -> xr.Dataset:
    """Leading modes of variability, weighted by grid-cell area.

    The mean over ``dim`` is removed first; cells with any missing value are left out.

    Returns a dataset with

    ``pattern``
        regression of the anomalies on the PC: units of ``maps`` per standard deviation of the PC;
    ``pc``
        one standardised series per mode;
    ``variance_fraction`` and ``variance_error``
        share of the total variance, and its sampling error after North et al. (1982). Modes whose
        shares differ by less than the error are not separable.

    The sign of a mode is arbitrary; here the area-weighted mean of each pattern is positive.
    """
    maps = maps.transpose(dim, ...)
    n = maps.sizes[dim]
    n_modes = min(n_modes, n - 1)
    x = maps.values.reshape(n, -1).astype(float)
    ok = np.isfinite(x).all(axis=0)
    if not ok.any():
        raise ValueError("no cell has data for every step")
    anomaly = x[:, ok] - x[:, ok].mean(axis=0)
    area = np.cos(np.deg2rad(maps[lat])).broadcast_like(maps.isel({dim: 0}, drop=True)).transpose(*maps.dims[1:])
    weight = np.clip(area.values.ravel()[ok], 0, None)
    u, s, _ = np.linalg.svd(anomaly * np.sqrt(weight), full_matrices=False)
    fraction = (s ** 2 / np.sum(s ** 2))[:n_modes]
    pc = u[:, :n_modes] / u[:, :n_modes].std(axis=0)
    pattern = pc.T @ anomaly / n
    sign = np.where(pattern @ weight < 0, -1.0, 1.0)
    grid = np.full((n_modes, x.shape[1]), np.nan)
    grid[:, ok] = pattern * sign[:, None]
    mode = np.arange(1, n_modes + 1)
    space = maps.dims[1:]
    return xr.Dataset(
        {"pattern": (("mode", *space), grid.reshape(n_modes, *maps.shape[1:])),
         "pc": (("mode", dim), (pc * sign).T),
         "variance_fraction": ("mode", fraction),
         "variance_error": ("mode", fraction * np.sqrt(2.0 / n))},
        coords={"mode": mode, dim: maps[dim], **{d: maps[d] for d in space}})
