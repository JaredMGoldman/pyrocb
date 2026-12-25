"""Flow analogues: what conditions does a day's circulation alone lead one to expect?

After Jezequel, Yiou and Radanovics (2018, Climate Dynamics 50:1145). For a day of interest, find
the days of *other* years with the most similar 500 hPa height pattern around the place. The mean
of a fire-weather index on those days is what the circulation accounts for; what the day had
beyond that came from elsewhere, such as background warming, dry soils or local effects. The
method does not say which.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from .stats import days_apart, percentile_rank, season_day

__all__ = ["detrend_heights", "FlowAnalogues"]


def detrend_heights(z: xr.DataArray, degree: int = 3) -> xr.DataArray:
    """Anomalies of a daily field (time first) from its mean for the calendar day, minus a long-term trend.

    Warming raises pressure surfaces everywhere, so without this the best analogues would mostly
    come from neighbouring decades. The trend is a polynomial fitted to each cell's yearly means. The run
    must have the same calendar days in every year.
    """
    dates = pd.DatetimeIndex(z[z.dims[0]].values)
    values = z.values.astype(float)
    out = np.empty_like(values)
    slot = dates.strftime("%m-%d").values
    for s in np.unique(slot):
        out[slot == s] = values[slot == s] - values[slot == s].mean(axis=0)
    years, index = np.unique(dates.year.values, return_inverse=True)
    if len(years) > degree + 1:
        yearly = np.stack([out[index == k].mean(axis=0) for k in range(len(years))]).reshape(len(years), -1)
        t = (years - years.mean()) / years.std()
        trend = np.polynomial.polynomial.polyval(t, np.polynomial.polynomial.polyfit(t, yearly, degree)).T
        out -= trend.reshape(len(years), *values.shape[1:])[index]
    return z.copy(data=out)


class FlowAnalogues:
    """Search for analogues in a library of daily maps.

    Parameters
    ----------
    heights
        Anomalies (time, latitude, longitude), normally from :func:`detrend_heights`. A 1 degree grid
        is plenty.
    half_box
        Half-size ``(latitude, longitude)`` in degrees of the area compared around each place.
    n
        Number of analogues.
    window
        Analogues come from within this many calendar days of the date.
    """

    def __init__(self, heights: xr.DataArray, *, half_box=(10.0, 15.0), n: int = 20, window: int = 30):
        heights = heights.transpose("time", "latitude", "longitude")
        self.values = heights.values
        self.lat, self.lon = heights.latitude.values.astype(float), heights.longitude.values.astype(float)
        self.dates = pd.DatetimeIndex(heights.time.values)
        self._season, self._year = season_day(self.dates), self.dates.year.values
        self._half = tuple(int(round(h / abs(x[1] - x[0]))) for h, x in zip(half_box, (self.lat, self.lon)))
        self.n, self.window = n, window

    def box(self, lat, lon):
        """Row and column slices of the area around a place; None if it reaches outside the library."""
        r = int(np.argmin(np.abs(self.lat - lat)))
        c = int(np.argmin(np.abs((self.lon - lon + 180) % 360 - 180)))
        dr, dc = self._half
        if r - dr < 0 or r + dr >= len(self.lat) or c - dc < 0 or c + dc >= len(self.lon):
            return None
        return slice(r - dr, r + dr + 1), slice(c - dc, c + dc + 1)

    def _index(self, date):
        k = self.dates.get_indexer([pd.Timestamp(date).normalize()])[0]
        if k < 0:
            raise KeyError(f"{date} is not in the library")
        return int(k)

    def candidates(self, date) -> np.ndarray:
        """Indices of the days analogues may come from: same time of year, any other year."""
        k = self._index(date)
        return np.flatnonzero((days_apart(self._season, self._season[k]) <= self.window) & (self._year != self._year[k]))

    def find(self, date, lat, lon) -> pd.DataFrame | None:
        """The ``n`` closest days, best first: ``index``, ``date``, ``distance`` and pattern ``correlation``.

        ``attrs["distance_ratio"]`` is their mean distance over the median of all candidates; near 1 means
        that no good analogue exists. None if the box reaches outside the library.
        """
        box = self.box(lat, lon)
        if box is None:
            return None
        weight = np.sqrt(np.cos(np.deg2rad(self.lat[box[0]])))[:, None]
        target = (self.values[self._index(date)][box] * weight).ravel()
        candidates = self.candidates(date)
        pool = (self.values[(slice(None), *box)][candidates] * weight).reshape(len(candidates), -1)
        distance = np.sqrt(((pool - target) ** 2).sum(axis=1))
        best = np.argsort(distance)[:self.n]
        out = pd.DataFrame({"index": candidates[best], "date": self.dates[candidates[best]],
                            "distance": distance[best],
                            "correlation": [np.corrcoef(target, pool[b])[0, 1] for b in best]})
        out.attrs["distance_ratio"] = float(distance[best].mean() / np.median(distance))
        return out

    def explain(self, date, lat, lon, series: dict) -> dict | None:
        """Compare the observed value of some indices with what the circulation gives.

        ``series`` maps names to daily values at the place, on the library's dates (standardised
        anomalies, higher = riskier). For each name the result has

        ``<name>_observed``; ``<name>_expected``, the mean over the analogues; ``<name>_sd``, their
        spread; ``<name>_control``, the mean over all candidate days, that is, without knowing the
        circulation; and ``<name>_rank``, the rank of the observed value among the analogues.
        """
        found = self.find(date, lat, lon)
        if found is None:
            return None
        k, candidates = self._index(date), self.candidates(date)
        out = {"date": self.dates[k], "lat": lat, "lon": lon, "distance_ratio": found.attrs["distance_ratio"],
               "pattern_correlation": found["correlation"].mean()}
        for name, x in series.items():
            x = np.asarray(x, float)
            if len(x) != len(self.dates):
                raise ValueError(f"{name} must have one value per day of the library")
            analogue = x[found["index"]]
            out.update({f"{name}_observed": x[k], f"{name}_expected": np.nanmean(analogue),
                        f"{name}_sd": np.nanstd(analogue), f"{name}_control": np.nanmean(x[candidates]),
                        f"{name}_rank": percentile_rank(analogue, x[k])})
        return out

    def composite(self, places) -> xr.DataArray:
        """Mean anomaly around several ``(date, lat, lon)``, in degrees from the place, north up."""
        maps = []
        for date, lat, lon in places:
            box = self.box(lat, lon)
            if box is not None:
                maps.append(self.values[self._index(date)][box])
        if not maps:
            raise ValueError("no place lies far enough inside the library")
        dr, dc = self._half
        step_lat, step_lon = self.lat[1] - self.lat[0], self.lon[1] - self.lon[0]
        return xr.DataArray(np.mean(maps, axis=0), dims=("dlat", "dlon"), name="composite", coords={
            "dlat": np.arange(-dr, dr + 1) * step_lat, "dlon": np.arange(-dc, dc + 1) * step_lon})
