"""Fire radiative power (FRP): sums per fire, comparing sensors, and a simple forecast."""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from ..clients.base import match_points

__all__ = ["sum_by_fire", "match_hourly", "match_nearest", "power_law_fit", "drop_one_sided_zeros", "active_only",
           "forecast_frp"]

_KEY = ["fire_name", "fire_idx"]


def _utc(times) -> pd.Series:
    """Timestamps as UTC without a time zone, so tables from different sources can be joined."""
    return pd.Series(pd.to_datetime(times, utc=True)).dt.tz_localize(None).astype("datetime64[ns]")


def sum_by_fire(detections: pd.DataFrame, fires, *, frp="frp", lat="latitude", lon="longitude", time="time",
                zeros: bool = False) -> pd.DataFrame:
    """Total FRP inside each fire's polygon at each time: ``fire_name, fire_idx, time, frp``.

    Set ``zeros=True`` for an instrument that sees the whole area at every time in the table, such as
    a geostationary imager: a scan without detections then means no fire. For polar orbiters keep it
    False, since no detection mostly means no overpass.
    """
    times = _utc(detections[time])
    parts = []
    for fire, index in match_points(fires, detections[lat].values, detections[lon].values):
        total = detections[frp].iloc[index].groupby(times.iloc[index].values).sum()
        parts.append(pd.DataFrame({"fire_name": fire.name, "fire_idx": fire.id, "time": total.index,
                                   "frp": total.values}))
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[*_KEY, "time", "frp"])
    if zeros:
        every = pd.MultiIndex.from_product([[(f.name, f.id) for f in fires], sorted(times.unique())])
        every = pd.DataFrame([(*fire, t) for fire, t in every], columns=[*_KEY, "time"])
        out = every.merge(out, how="left", on=[*_KEY, "time"]).fillna({"frp": 0.0})
    return out.sort_values([*_KEY, "time"], ignore_index=True)


def match_hourly(scans: pd.DataFrame, hourly: pd.DataFrame) -> pd.DataFrame:
    """Pair every scan with the hourly value of its clock hour (``frp_x``, ``frp_y``).

    Hours without a value count as zero, as for a gridded product with full coverage. Only use hours
    the product covers.
    """
    hourly = hourly.assign(hour=_utc(hourly["time"]).dt.floor("h")).drop(columns="time")
    scans = scans.assign(hour=_utc(scans["time"]).dt.floor("h"))
    return scans.merge(hourly[[*_KEY, "hour", "frp"]], how="left", on=[*_KEY, "hour"]).drop(columns="hour") \
        .fillna({"frp_y": 0.0})


def match_nearest(reference: pd.DataFrame, passes: pd.DataFrame, tolerance="15min") -> pd.DataFrame:
    """Pair every overpass with the reference value nearest in time (``frp_x`` reference, ``frp_y`` pass)."""
    def by_time(df):
        return df.assign(time=_utc(df["time"])).sort_values("time")
    reference = by_time(reference)
    reference["reference_time"] = reference["time"]
    out = pd.merge_asof(by_time(passes), reference, on="time", by=_KEY, direction="nearest",
                        tolerance=pd.Timedelta(tolerance), suffixes=("_y", "_x"))
    return out.dropna(subset=["frp_x"]).reset_index(drop=True)


def drop_one_sided_zeros(pairs: pd.DataFrame) -> pd.DataFrame:
    """Leave out pairs in which only one of the two sensors saw the fire."""
    return pairs[(pairs["frp_x"] > 0) == (pairs["frp_y"] > 0)].reset_index(drop=True)


def power_law_fit(x, y) -> pd.Series:
    """Fit ``y = factor * x ** exponent`` to the positive pairs, by least squares on logarithms."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = (x > 0) & (y > 0)
    if ok.sum() < 3:
        return pd.Series({"factor": np.nan, "exponent": np.nan, "r": np.nan, "n": int(ok.sum())})
    lx, ly = np.log10(x[ok]), np.log10(y[ok])
    exponent, offset = np.polyfit(lx, ly, 1)
    return pd.Series({"factor": 10 ** offset, "exponent": exponent, "r": np.corrcoef(lx, ly)[0, 1], "n": int(ok.sum())})


def active_only(fires, detections: pd.DataFrame, frp: str = "FRP_MEAN") -> list:
    """The fires with any FRP in a table of detections (from a client's ``fetch_days``)."""
    total = detections.groupby("fire_idx")[frp].sum()
    return [f for f in fires if total.get(f.id, 0.0) > 0]


def forecast_frp(observed: pd.Series, previous: xr.DataArray, latest: xr.DataArray, start=None, *, hours: int = 48,
                 min_frp: float = 1.0, max_ratio: float = 100.0) -> pd.Series:
    """Hourly FRP of a fire for the next days: yesterday's observations times the change that a
    forecast model expects.

    For each hour, the observation at the same hour of the last day is multiplied by *latest forecast
    at that hour / previous forecast at the observed hour*, averaged over the fire's grid points. The
    daily cycle thus comes from the fire itself and only the change from the model.

    Parameters
    ----------
    observed
        Hourly total FRP (time index), for example from RAVE.
    previous, latest
        Two successive runs of the model at the fire's points, dims ``(time, point)``. ``previous``
        must cover the day before ``start``, ``latest`` the hours after it.
    start
        First hour to forecast; the default is the hour after the last observation.
    min_frp, max_ratio
        Ratios are 1 where the previous forecast is below ``min_frp`` and at most ``max_ratio``.
    """
    observed = observed.sort_index()
    start = observed.index[-1] + pd.Timedelta(hours=1) if start is None else pd.Timestamp(start)
    before, after = (da.transpose("time", ...).to_pandas() for da in (previous, latest))
    before, after = (x.to_frame() if isinstance(x, pd.Series) else x for x in (before, after))
    times = pd.date_range(start, periods=hours, freq="h", name="time")
    source = pd.DatetimeIndex([start - pd.Timedelta(hours=24) + pd.Timedelta(hours=k % 24) for k in range(hours)])
    base, new = before.reindex(source).values, after.reindex(times).values
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = new / base
    # a missing forecast stays missing; only a weak base falls back to persistence
    ratio = np.where(np.isfinite(new) & np.isfinite(base) & (base < min_frp), 1.0, ratio)
    ratio = np.clip(ratio, 0.0, max_ratio)
    count = np.isfinite(ratio).sum(axis=1)
    mean = np.where(count > 0, np.nansum(ratio, axis=1) / np.maximum(count, 1), np.nan)
    return pd.Series(observed.reindex(source).values * mean, index=times, name="frp")
