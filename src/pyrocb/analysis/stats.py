"""Small statistical tools shared by the analyses."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

__all__ = ["season_day", "season_zscore", "effective_n", "correlation", "fdr_mask", "mann_kendall",
           "cluster_bootstrap_ci", "percentile_rank"]


def season_day(dates) -> np.ndarray:
    """Day of a 365-day year, so that a calendar date has the same number in leap years."""
    dates = pd.DatetimeIndex(dates)
    before_month = np.array([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334])
    day = np.where((dates.month == 2) & (dates.day == 29), 28, dates.day)
    return before_month[dates.month - 1] + day


def days_apart(a, b):
    """Distance in days around the 365-day year."""
    gap = np.abs(np.asarray(a) - np.asarray(b))
    return np.minimum(gap, 365 - gap)


def season_zscore(x, dates=None, window: int = 15):
    """Standardise a daily series against all days within ``window`` calendar days, in all years.

    ``x`` has time first; each remaining position (grid cell) is treated on its own. This removes the
    seasonal cycle and differences between places. ``dates`` is not needed for a DataArray whose first
    dimension has dates.
    """
    values = np.asarray(x.values if isinstance(x, xr.DataArray) else x)
    if dates is None:
        dates = x[x.dims[0]].values
    values = values.astype(np.result_type(values, np.float32), copy=False)
    day = season_day(dates)
    unique, index = np.unique(day, return_inverse=True)
    flat = values.reshape(len(values), -1)
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)  # cells without data
        centre = np.nanmean(flat, axis=0, dtype=np.float64)
        # Count, sum and sum of squares per calendar day; a window is then a sum over a few of those.
        n, total, square = (np.zeros((len(unique), flat.shape[1])) for _ in range(3))
        for k in range(len(unique)):
            part = flat[index == k] - centre
            n[k] = np.isfinite(part).sum(axis=0)
            total[k], square[k] = np.nansum(part, axis=0), np.nansum(part * part, axis=0)
        z = np.full_like(flat, np.nan)
        for k, d in enumerate(unique):
            near = days_apart(unique, d) <= window
            count = n[near].sum(axis=0)
            mean = total[near].sum(axis=0) / count
            variance = square[near].sum(axis=0) / count - mean ** 2
            sd = np.sqrt(np.where(variance > 1e-12 * np.maximum(mean ** 2, 1e-12), variance, np.nan))
            z[index == k] = (flat[index == k] - centre - mean) / sd
    z = z.reshape(values.shape)
    return x.copy(data=z) if isinstance(x, xr.DataArray) else z


def percentile_rank(sample, value) -> float:
    """Share of ``sample`` below ``value``, ties counting half; NaNs in the sample are ignored."""
    sample = np.asarray(sample, float)
    sample = sample[np.isfinite(sample)]
    if not sample.size or not np.isfinite(value):
        return np.nan
    return float(np.mean(sample < value) + 0.5 * np.mean(sample == value))


def _lag1(x):
    x = x - x.mean()
    return np.sum(x[1:] * x[:-1]) / np.sum(x * x)


def effective_n(x, y) -> float:
    """Number of independent pairs in two autocorrelated series (Bretherton et al. 1999)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = _lag1(x) * _lag1(y)
    return max(3.0, len(x) * (1 - r) / (1 + r))


def correlation(x, y, method: str = "pearson") -> tuple:
    """``(r, p)``, with p from the effective rather than the nominal sample size."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4:
        return np.nan, np.nan
    if method == "spearman":
        x, y = stats.rankdata(x), stats.rankdata(y)
    elif method != "pearson":
        raise ValueError("method must be 'pearson' or 'spearman'")
    r = np.corrcoef(x, y)[0, 1]
    n = effective_n(x, y)
    t = r * np.sqrt((n - 2) / max(1e-12, 1 - r ** 2))
    return float(r), float(2 * stats.t.sf(abs(t), n - 2))


def fdr_mask(p, q: float = 0.10) -> np.ndarray:
    """True where a p-value is significant with the false discovery rate held at ``q``.

    Benjamini-Hochberg, the usual choice for maps (Wilks 2016): of the cells marked, about a share
    ``q`` are expected to be false alarms.
    """
    p = np.asarray(p, float)
    flat = np.sort(p[np.isfinite(p)])
    below = flat <= q * np.arange(1, flat.size + 1) / max(flat.size, 1)
    return np.isfinite(p) & (p <= (flat[below].max() if below.any() else -1.0))


def mann_kendall(da: xr.DataArray, dim: str = "year") -> xr.Dataset:
    """Theil-Sen ``slope`` (per step of ``dim``) and Mann-Kendall ``p`` for every cell."""
    da = da.transpose(dim, ...)
    t = da[dim].values.astype(float)
    y = da.values.reshape(len(t), -1).astype(float)
    slope, p = np.full(y.shape[1], np.nan), np.full(y.shape[1], np.nan)
    i, j = np.triu_indices(len(t), 1)
    for k in np.flatnonzero(np.isfinite(y).all(axis=0)):
        slope[k] = np.median((y[j, k] - y[i, k]) / (t[j] - t[i]))
        p[k] = stats.kendalltau(t, y[:, k]).pvalue
    first = da.isel({dim: 0}, drop=True)
    return xr.Dataset({"slope": first.copy(data=slope.reshape(first.shape)),
                       "p": first.copy(data=p.reshape(first.shape))})


def cluster_bootstrap_ci(values, clusters, *, level: float = 0.95, n_boot: int = 2000, statistic=np.mean,
                         rng=None) -> tuple:
    """Confidence interval that resamples whole clusters.

    Reports from one fire are not independent, so for pyroCb events use the fire and year as the
    cluster; resampling single events would give intervals that are too narrow.
    """
    rng = np.random.default_rng(rng)
    values, clusters = np.asarray(values, float), np.asarray(clusters)
    ok = np.isfinite(values)
    values, clusters = values[ok], clusters[ok]
    if not values.size:
        return np.nan, np.nan
    groups = [values[clusters == c] for c in np.unique(clusters)]
    boots = [statistic(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
             for _ in range(n_boot)]
    tail = 50 * (1 - level)
    return tuple(float(v) for v in np.percentile(boots, [tail, 100 - tail]))
