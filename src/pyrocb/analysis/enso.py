"""Links between a yearly series or map and El Nino / La Nina."""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from .. import config
from ..io import download
from .stats import correlation, fdr_mask

__all__ = ["load_nino34", "seasonal_nino", "lag_correlations", "phases", "phase_difference", "SEASONS"]

URL = "https://psl.noaa.gov/data/timeseries/month/data/nino34.long.anom.csv"

#: Months of common seasons as (years after the fire season's year, month).
SEASONS = {"DJF": ((-1, 12), (0, 1), (0, 2)), "MAM": ((0, 3), (0, 4), (0, 5)), "JJA": ((0, 6), (0, 7), (0, 8))}


def load_nino34(path=None) -> pd.Series:
    """Monthly Nino-3.4 anomaly since 1870 (NOAA PSL, HadISST), indexed by the first of the month.

    Downloaded once and kept; delete the file in the data directory to get newer months.
    """
    if path is None:
        path = download(URL, config.data_dir("downloads", "nino34") / "nino34.long.anom.csv")
    table = pd.read_csv(path, skiprows=1, header=None, usecols=[0, 1], names=["date", "nino34"])
    table["date"] = pd.to_datetime(table["date"].str.strip(), errors="coerce")
    table["nino34"] = pd.to_numeric(table["nino34"], errors="coerce")
    table = table[table["date"].notna() & (table["nino34"] > -90)]  # missing months are -99.99 or -9999
    return table.set_index("date")["nino34"].sort_index()


def seasonal_nino(nino: pd.Series, years, season="DJF") -> np.ndarray:
    """Mean anomaly of a season for each year. ``"DJF"`` is the winter *before* the fire season."""
    months = SEASONS[season] if isinstance(season, str) else season
    return np.array([np.mean([nino.get(pd.Timestamp(int(y) + dy, m, 1), np.nan) for dy, m in months]) for y in years])


def lag_correlations(series, years, nino: pd.Series, *, last_month: int = 8, max_lag: int = 19,
                     method: str = "pearson") -> pd.DataFrame:
    """Correlation of a yearly series with Nino-3.4 in each month up to the season's last one.

    ``lag`` counts months back from ``last_month``; only lags before the season can serve as a
    forecast. With 20 lags one or so is expected at p < 0.05 by chance, more so as neighbouring
    months are alike.
    """
    rows = []
    for lag in range(-max_lag, 1):
        months = [pd.Timestamp(int(y), last_month, 1) + pd.DateOffset(months=lag) for y in years]
        r, p = correlation(series, [nino.get(m, np.nan) for m in months], method)
        rows.append({"lag": lag, "month": months[0].strftime("%b") + ("" if months[0].year == years[0] else "(-1)"),
                     "r": r, "p": p})
    return pd.DataFrame(rows).set_index("lag")


def phases(values, threshold: float = 0.5) -> np.ndarray:
    """``"El Nino"``, ``"La Nina"`` or ``"neutral"`` for each seasonal anomaly."""
    values = np.asarray(values, float)
    return np.where(values >= threshold, "El Nino", np.where(values <= -threshold, "La Nina", "neutral"))


def phase_difference(maps: xr.DataArray, phase, *, first="La Nina", second="El Nino", n_permutations: int = 2000,
                     q: float = 0.10, rng=0) -> xr.Dataset:
    """Difference between the mean maps (or values) of two phases, with a permutation test.

    ``phase`` has one label per year. ``p`` is the share of random relabellings with a difference at
    least as large, and ``significant`` marks cells that pass at a false discovery rate of ``q``.
    """
    rng = np.random.default_rng(rng)
    maps = maps.transpose("year", ...)
    phase = np.asarray(phase)
    chosen = (phase == first) | (phase == second)
    x = maps.values[chosen].reshape(chosen.sum(), -1).astype(float)
    label = phase[chosen] == first
    if label.all() or not label.any():
        raise ValueError(f"both {first} and {second} years are needed")
    ok = np.isfinite(x).all(axis=0)
    x = np.where(ok, x, 0.0)

    def difference(lab):
        return (lab / lab.sum() - ~lab / (~lab).sum()) @ x

    observed = difference(label)
    exceed = np.zeros_like(observed)
    for _ in range(n_permutations):
        exceed += np.abs(difference(rng.permutation(label))) >= np.abs(observed) - 1e-12
    p = np.where(ok, (exceed + 1) / (n_permutations + 1), np.nan)
    shape, dims = maps.shape[1:], maps.dims[1:]
    return xr.Dataset({"difference": (dims, np.where(ok, observed, np.nan).reshape(shape)), "p": (dims, p.reshape(shape)),
                       "significant": (dims, fdr_mask(p, q).reshape(shape))}, coords={d: maps[d] for d in dims})
