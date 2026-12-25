"""Pyrocumulonimbus firepower threshold (PFT) and Hot-Dry-Windy index (HDW).

PFT (Tory & Kepert 2021) is the least fire power, in gigawatts, that lets a plume convect
freely up to a chosen plume-top temperature::

    PFT = c * density * z_fc**2 * mean_wind * d_theta_fc

Low PFT means the atmosphere needs little help from the fire. HDW (Srock et al. 2018) is the
largest wind speed times the largest vapour pressure deficit in the lowest 500 m.

* :func:`pft`, :func:`hdw` -- one profile;
* :func:`pft_grid`, :func:`hdw_grid` -- a whole dataset, in parallel;
* :func:`pft_columns`, :func:`hdw_columns` -- arrays, in the calling process.

References
----------
The code behind both is a modified copy of pyrometeopy by Ryan N. Leach
(https://github.com/firelab/pyrometeopy, MIT); see ``_vendor/pyrometeopy/NOTICE.md``.

Tory, K. J., & Kepert, J. D. (2021). Pyrocumulonimbus Firepower Threshold: Assessing the
atmospheric potential for pyroCb. Weather and Forecasting, 36(2). doi:10.1175/WAF-D-20-0027.1

Srock, A. F., Charney, J. J., Potter, B. E., & Goodrick, S. L. (2018). The Hot-Dry-Windy
Index: A new fire weather index. Atmosphere, 9(7), 279. doi:10.3390/atmos9070279
"""
from __future__ import annotations

import warnings
from typing import NamedTuple

import numpy as np
import xarray as xr
from metpy.calc import dewpoint_from_relative_humidity
from metpy.units import units

from ._vendor.pyrometeopy import fire_environment, fire_plumes, fire_plumes_fast
from ._vendor.pyrometeopy.bufkit import Profile, Sounding, Surface
from .parallel import bounded_map
from .soundings import _EMPTY_PROFILE, _EMPTY_SURFACE, Columns, make_sounding, to_columns

__all__ = ["PFTResult", "PFT_VARIABLES", "HDW_VARIABLES", "PLUME_TOP_TEMPERATURES", "MOISTURE_RATIO",
           "pft", "hdw", "pft_columns", "hdw_columns", "pft_grid", "hdw_grid", "free_convection_height"]

#: Plume-top temperatures (deg C) used throughout: -40 for deep pyroCb (homogeneous freezing),
#: -20 for shallower electrified plumes.
PLUME_TOP_TEMPERATURES = (-40.0, -20.0)

#: K of heating per g/kg of moisture the fire adds.
MOISTURE_RATIO = 10.0

#: output name -> (units, description)
PFT_VARIABLES = {
    "pft": ("GW", "pyrocumulonimbus firepower threshold"),
    "z_fc": ("m", "free-convection height above the surface"),
    "mean_wind_mps": ("m s-1", "mean wind speed from the surface to z_fc"),
    "d_theta_fc": ("K", "plume potential temperature excess at free convection"),
    "density": ("scaled", "density factor of the PFT formula"),
    "mean_wind_fc_to_top": ("m s-1", "mean wind speed from z_fc to the plume top"),
    "mean_rh_fc_to_top": ("%", "mean relative humidity from z_fc to the plume top"),
}
HDW_VARIABLES = {
    "hdw": ("hPa m s-1", "Hot-Dry-Windy index"),
    "hdw_max_vpd": ("hPa", "largest surface-adjusted vapour pressure deficit, lowest 500 m"),
    "hdw_max_wind": ("m s-1", "largest wind speed, lowest 500 m"),
}
_HDW_DEPTH_M = 500.0
_HDW_DZ_M = 10.0
_MPS_TO_KT = 1.0 / 0.514444


class PFTResult(NamedTuple):
    """PFT and its factors; see :data:`PFT_VARIABLES` for units."""

    pft: float
    z_fc: float
    mean_wind_mps: float
    d_theta_fc: float
    density: float
    mean_wind_fc_to_top: float
    mean_rh_fc_to_top: float


_ENGINES = {"fast": fire_plumes_fast.pft, "reference": fire_plumes.pft}


def pft(sounding: Sounding | None = None, *, pressure=None, temperature=None, dewpoint=None, u=None,
        v=None, height=None, elevation=None, plume_top_temperature: float = -40.0,
        moisture_ratio: float = MOISTURE_RATIO, engine: str = "fast") -> PFTResult | None:
    """PFT of one profile.

    Pass a ``Sounding`` or the arrays ``pressure`` (hPa), ``temperature`` and ``dewpoint``
    (deg C), ``u``, ``v`` (m/s) and ``height`` (m above sea level).

    Parameters
    ----------
    elevation
        Ground height at the fire, m above sea level. Levels below it are ignored. Defaults to
        the lowest level. Model pressure levels often start below ground, so set this.
    plume_top_temperature
        deg C the plume has to reach.
    engine
        ``"fast"`` (numba) or ``"reference"`` (plain Python). Both give the same numbers.

    Returns
    -------
    PFTResult, or None when no realistic heating leads to free convection.
    """
    if sounding is None:
        sounding = make_sounding(pressure, temperature, dewpoint, u, v, height)
    result = _ENGINES[engine](sounding, moisture_ratio=moisture_ratio,
                              fire_elevation=None if elevation is None else float(elevation),
                              MAX_PLUME_TOP_T=float(plume_top_temperature))
    return None if result is None else PFTResult(*(np.nan if x is None else float(x) for x in result))


def free_convection_height(pft, mean_wind_mps, d_theta_fc, density) -> float:
    """The z_fc (m) that makes the PFT formula hold for the given factors.

    Use it after averaging PFT and its other factors over several soundings: averaging z_fc
    itself would give a height inconsistent with the averaged PFT.
    """
    return fire_plumes.solve_z_fc_from_pft(pft, mean_wind_mps, d_theta_fc, density)


def _dewpoint_c(t_k, rh_percent):
    # Analyses can hold humidities at or slightly below zero; their dew point is NaN, as in pyrometeopy.
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return _dewpoint_from_rh(t_k, rh_percent)


def _dewpoint_from_rh(t_k, rh_percent):
    return np.asarray(dewpoint_from_relative_humidity(t_k * units.kelvin, rh_percent / 100.0).to(units.degC).magnitude)


def iter_soundings(columns: Columns):
    """Yield ``(point index, time index, Sounding)`` for every profile that has data."""
    f = columns.fields
    dewpoint = _dewpoint_c(f["t"], f["r"])
    temp = np.asarray((f["t"] * units.K).to(units.degC).magnitude)
    pressure = tuple(columns.level)
    for i in range(len(columns)):
        for j, time in enumerate(columns.time):
            gh = f["gh"][i, j]
            if np.isnan(gh).all():
                continue
            profile = Profile(**{**_EMPTY_PROFILE, "time": (time,), "pressure": pressure,
                                 "temp": tuple(temp[i, j]), "dewpoint": tuple(dewpoint[i, j]),
                                 "uWind": tuple(f["u"][i, j]), "vWind": tuple(f["v"][i, j]),
                                 "hgt": tuple(gh)})
            yield i, j, Sounding(profile, Surface(**{**_EMPTY_SURFACE, "temp": temp[i, j, 0],
                                                     "dewpoint": dewpoint[i, j, 0]}))


def pft_columns(columns: Columns, elevation, plume_top_temperatures=PLUME_TOP_TEMPERATURES,
                moisture_ratio: float = MOISTURE_RATIO, engine: str = "fast") -> np.ndarray:
    """PFT for every profile: ``(point, time, plume top, len(PFT_VARIABLES))``, NaN where undefined."""
    kernel = _ENGINES[engine]
    elevation = np.broadcast_to(np.asarray(elevation, float), len(columns))
    temps = [float(t) for t in plume_top_temperatures]
    out = np.full((len(columns), len(columns.time), len(temps), len(PFT_VARIABLES)), np.nan, np.float32)
    for i, j, sounding in iter_soundings(columns):
        for k, top in enumerate(temps):
            try:
                result = kernel(sounding, moisture_ratio=moisture_ratio, fire_elevation=float(elevation[i]),
                                MAX_PLUME_TOP_T=top)
            except (ArithmeticError, AssertionError, IndexError, TypeError, ValueError):
                continue  # degenerate profile (e.g. all levels below ground): leave it undefined
            if result is not None:
                out[i, j, k] = [np.nan if x is None else x for x in result]
    return out


def _hdw_layer(gh, lnp, t_c, td_c, u, v, z_sfc):
    """The lowest 500 m on a 10 m grid: linear in height, with ln(p) extrapolated hydrostatically
    where the ground is below the lowest pressure level."""
    z = z_sfc + np.arange(0.0, _HDW_DEPTH_M + _HDW_DZ_M / 2, _HDW_DZ_M)
    lnp_z = np.interp(z, gh, lnp)
    below = z < gh[0]
    if below.any():
        lnp_z[below] = lnp[0] + (lnp[1] - lnp[0]) / (gh[1] - gh[0]) * (z[below] - gh[0])
    wind = np.hypot(np.interp(z, gh, u), np.interp(z, gh, v))
    return z, np.exp(lnp_z), np.interp(z, gh, t_c), np.interp(z, gh, td_c), wind


def _hdw_profile(gh, lnp, t_c, td_c, u, v, z_sfc):
    z, p, t, td, wind = _hdw_layer(gh, lnp, t_c, td_c, u, v, z_sfc)
    blank = dict.fromkeys(Profile._fields)
    profile = Profile(**{**blank, "elevation": z_sfc, "pressure": tuple(p), "temp": tuple(t),
                         "dewpoint": tuple(td), "windSpd": tuple(wind * _MPS_TO_KT), "hgt": tuple(z)})
    value = fire_environment.hdw(Sounding(profile, Surface(**_EMPTY_SURFACE)), elevation=z_sfc)
    top_wind = float(wind.max())
    return value, value / top_wind if top_wind > 0 else np.nan, top_wind


def hdw(pressure, temperature, dewpoint, u, v, height, elevation=None) -> float:
    """HDW (hPa m/s) of one profile; arguments and units as for :func:`pft`."""
    p, t, td, u, v, z = (np.asarray(a, float) for a in (pressure, temperature, dewpoint, u, v, height))
    if p[0] < p[-1]:
        p, t, td, u, v, z = (a[::-1] for a in (p, t, td, u, v, z))
    return float(_hdw_profile(z, np.log(p), t, td, u, v, float(z[0] if elevation is None else elevation))[0])


def hdw_columns(columns: Columns, elevation) -> np.ndarray:
    """HDW and its two components: ``(point, time, 3)`` in the order of :data:`HDW_VARIABLES`."""
    f = columns.fields
    elevation = np.broadcast_to(np.asarray(elevation, float), len(columns))
    out = np.full((len(columns), len(columns.time), 3), np.nan, np.float32)
    t_c = f["t"] - 273.15
    td_c = _dewpoint_c(f["t"], np.clip(f["r"], 1.0, 100.0))
    lnp = np.log(columns.level)
    for i in range(len(columns)):
        for j in range(len(columns.time)):
            gh = f["gh"][i, j]
            if not np.all(np.diff(gh) > 0):
                continue
            try:
                out[i, j] = _hdw_profile(gh, lnp, t_c[i, j], td_c[i, j], f["u"][i, j], f["v"][i, j],
                                         float(elevation[i]))
            except (ArithmeticError, IndexError, TypeError, ValueError):
                continue
    return out


def _pft_task(task):
    return pft_columns(*task)


def _hdw_task(task):
    return hdw_columns(*task)


def _elevation_for(columns: Columns, elevation):
    """Per-point elevations from None (lookup), a number, or an array/DataArray on the grid."""
    if elevation is None:
        from .elevation import get_elevation
        return get_elevation(columns.lat, columns.lon)
    values = np.asarray(getattr(elevation, "values", elevation), float)
    if values.ndim == 0:
        return np.full(len(columns), float(values))
    if values.shape != columns.grid_shape:
        raise ValueError(f"elevation has shape {values.shape}, grid has {columns.grid_shape}")
    return values.ravel()[columns.grid_index]


def run_columns(task_fn, columns: Columns, elevation, extra=(), workers=None, points_per_task=50,
                pool=None, progress=False) -> np.ndarray:
    """Split ``columns`` into chunks of points and run ``task_fn`` on them in a process pool."""
    starts = range(0, len(columns), points_per_task)
    tasks = ((columns.select(slice(s, s + points_per_task)), elevation[s:s + points_per_task], *extra)
             for s in starts)
    parts = list(bounded_map(task_fn, tasks, workers=workers, pool=pool, ordered=True,
                             total=len(starts), progress="profiles" if progress else None))
    if not parts:
        raise ValueError("no profiles with data in the dataset")
    return np.concatenate(parts)


def _to_dataset(columns, grids, dims, coords, variables, attrs):
    all_dims = dims + columns.grid_dims
    ds = xr.Dataset({name: (all_dims, grids[i], {"units": unit, "long_name": text})
                     for i, (name, (unit, text)) in enumerate(variables.items())},
                    coords={**coords, **(columns.grid_coords or {})})
    return ds.assign_attrs(attrs)


def pft_grid(ds: xr.Dataset, elevation=None, plume_top_temperatures=PLUME_TOP_TEMPERATURES, *, mask=None,
             moisture_ratio: float = MOISTURE_RATIO, workers: int | None = None, points_per_task: int = 50,
             engine: str = "fast", pool=None, progress: bool = False) -> xr.Dataset:
    """PFT at every grid cell and time of a pressure-level dataset.

    Parameters
    ----------
    ds
        Anything :func:`pyrocb.soundings.standardize` accepts.
    elevation
        Surface height in m: None looks it up in ETOPO 2022, else a number or an array on the grid.
    mask
        Boolean array on the grid; cells that are False are skipped.
    workers
        Processes (default from :func:`pyrocb.config.max_workers`); 1 runs in this process.

    Returns
    -------
    Dataset with the variables of :data:`PFT_VARIABLES` on ``(time, plume_temp, <grid>)``.
    """
    columns = to_columns(ds, mask)
    temps = tuple(float(t) for t in plume_top_temperatures)
    result = run_columns(_pft_task, columns, _elevation_for(columns, elevation),
                         (temps, moisture_ratio, engine), workers, points_per_task, pool, progress)
    grids = np.moveaxis(columns.to_grid(result), 2, 0)
    return _to_dataset(columns, grids, ("time", "plume_temp"),
                       {"time": columns.time, "plume_temp": ("plume_temp", list(temps), {"units": "degC"})},
                       PFT_VARIABLES, {"algorithm": "PFT, Tory & Kepert (2021), via pyrometeopy",
                                       "moisture_ratio": moisture_ratio})


def hdw_grid(ds: xr.Dataset, elevation=None, *, mask=None, workers: int | None = None,
             points_per_task: int = 200, pool=None, progress: bool = False) -> xr.Dataset:
    """HDW at every grid cell and time; arguments as for :func:`pft_grid`.

    This is HDW at each sampled hour; Srock et al.'s daily index is the maximum over the day.
    """
    columns = to_columns(ds, mask)
    result = run_columns(_hdw_task, columns, _elevation_for(columns, elevation), (), workers,
                         points_per_task, pool, progress)
    grids = np.moveaxis(columns.to_grid(result), 1, 0)
    return _to_dataset(columns, grids, ("time",), {"time": columns.time}, HDW_VARIABLES,
                       {"algorithm": "HDW, Srock et al. (2018), via pyrometeopy"})
