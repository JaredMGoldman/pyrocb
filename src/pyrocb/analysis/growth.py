"""Predicting how a fire's radiative power (FRP) changes from one day to the next.

Three steps: :func:`build_feature_table` collects hourly FRP and weather for each fire,
:func:`growth_samples` turns that into predictors and a target, and :func:`cross_validate` tests a
model on fires it has not seen, next to the simplest forecast (no change).

The target is *growth*: the highest FRP of the next calendar day over the highest of the last 24 hours.
The predictors are the FRP of the last days, hour by hour, and the weather of the next day, hour by
hour, which a real forecast would take from a weather model.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..parallel import bounded_map

__all__ = ["feature_table", "build_feature_table", "growth_samples", "cross_validate", "SOURCES"]

log = logging.getLogger(__name__)

#: Default sources: client name -> (options for the client, how to bring it to hourly steps)
SOURCES = {"rave": ({}, "exact"), "hrrr": ({"freq": "1h"}, "interpolate"), "esi": ({}, "hold")}


def _hourly(series, hours, how):
    series = series[~series.index.duplicated()].sort_index()
    if how == "hold":  # weekly or daily products: the last value stays valid
        return series.reindex(hours, method="ffill")
    if how == "interpolate":
        joined = series.reindex(series.index.union(hours)).interpolate("time", limit_area="inside")
        gap = pd.Series(series.index, index=series.index).reindex(joined.index).ffill()
        joined[(joined.index - gap) > pd.Timedelta("6h")] = np.nan
        return joined.reindex(hours)
    return series.reindex(hours)


def feature_table(fire, start, end, sources=None) -> pd.DataFrame:
    """Hourly features of one fire. Columns are ``fire_idx``, ``time`` and ``<source>_<variable>``.

    ``sources`` has the form of :data:`SOURCES`; any client with ``fetch(polygon, start, end)`` works. A
    source that fails gives a warning and no columns.
    """
    from ..clients import open_client
    start, end = pd.Timestamp(start).floor("h"), pd.Timestamp(end).ceil("h")
    hours = pd.date_range(start, end, freq="h", name="time")
    out = pd.DataFrame(index=hours)
    for name, (options, how) in (sources or SOURCES).items():
        lead = pd.Timedelta(days=8) if how == "hold" else pd.Timedelta(0)
        try:
            ds = open_client(name, **options).fetch(fire.geometry, start - lead, end)
        except Exception as exc:  # noqa: BLE001 -- one missing source must not lose the fire
            log.warning("%s: no %s data (%s)", fire.name, name, exc)
            continue
        for v in ds.data_vars:
            if ds[v].dims == ("time",):
                out[f"{name}_{v}"] = _hourly(ds[v].to_series(), hours, how)
    out.insert(0, "fire_idx", fire.id)
    return out.reset_index()


def _table_task(task):
    fire, start, end, sources = task
    return feature_table(fire, start, end, sources)


def build_feature_table(fires, path, *, sources=None, pad="1D", workers: int | None = None) -> pd.DataFrame:
    """:func:`feature_table` for many fires in parallel, saved to a CSV file as it goes.

    Fires need ``start_date`` and ``end_date`` attributes; ``pad`` is added on both sides. Fires already
    in the file are skipped, so an interrupted run can be repeated.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(path, usecols=["fire_idx"], dtype=str)["fire_idx"]) if path.exists() else set()
    pad = pd.Timedelta(pad)
    tasks = [(f, pd.Timestamp(f.attributes["start_date"]) - pad, pd.Timestamp(f.attributes["end_date"]) + pad, sources)
             for f in fires if str(f.id) not in done]
    columns = list(pd.read_csv(path, nrows=0).columns) if path.exists() else None
    for table in bounded_map(_table_task, tasks, workers=workers):
        if columns is not None and set(table.columns) - set(columns):
            table = pd.concat([pd.read_csv(path, parse_dates=["time"]), table], ignore_index=True)
            table.to_csv(path, index=False)
            columns = list(table.columns)
            continue
        if columns is not None:
            table = table.reindex(columns=columns)
        table.to_csv(path, mode="a" if columns is not None else "w", header=columns is None, index=False)
        columns = list(table.columns)
    return pd.read_csv(path, parse_dates=["time"], dtype={"fire_idx": str})


def growth_samples(table: pd.DataFrame, *, frp: str = "rave_FRP_MEAN", weather=None, lookback_days: int = 2,
                   min_frp: float = 1.0) -> tuple:
    """Turn an hourly feature table into ``(samples, predictor names)``.

    Each sample is one fire at one hour. ``samples`` has the predictors plus ``fire_idx``, ``time``,
    ``recent_max`` and ``next_max`` (highest FRP of the last 24 h and of the next calendar day) and the
    target ``log_growth``, their ratio as a base-10 logarithm. FRP is kept at or above ``min_frp`` MW, so a fire
    that goes out has a finite value. Missing FRP counts as no fire; samples with missing weather are dropped.
    ``weather`` defaults to every column other than FRP.
    """
    if weather is None:
        prefix = frp.split("_")[0] + "_"
        weather = [c for c in table.columns if c not in ("fire_idx", "time") and not c.startswith(prefix)]
    parts = []
    for fire, rows in table.groupby("fire_idx"):
        rows = rows.assign(time=pd.to_datetime(rows["time"])).drop_duplicates("time").set_index("time").sort_index()
        rows = rows.reindex(pd.date_range(rows.index[0], rows.index[-1], freq="h"))
        power = rows[frp].fillna(0.0)
        out = {"hour_sin": np.sin(2 * np.pi * rows.index.hour / 24), "hour_cos": np.cos(2 * np.pi * rows.index.hour / 24)}
        for lag in range(24 * lookback_days):
            out[f"frp_lag{lag:02d}"] = power.shift(lag).values
        recent = power.rolling(24, min_periods=24).max().clip(lower=min_frp)
        out["recent_max"] = recent.values
        day, tomorrow = rows.index.normalize(), rows.index.normalize() + pd.Timedelta(days=1)
        per_day = power.groupby(day).agg(["max", "size"])
        full = per_day["max"].where(per_day["size"] == 24)
        out["next_max"] = full.reindex(tomorrow).clip(lower=min_frp).values
        for v in weather:
            by_hour = rows[v].groupby([day, rows.index.hour]).first().unstack().reindex(columns=range(24))
            ahead = by_hour.reindex(tomorrow).values
            out.update({f"{v}_next{h:02d}": ahead[:, h] for h in range(24)})
        parts.append(pd.DataFrame(out).assign(fire_idx=fire, time=rows.index))
    samples = pd.concat(parts, ignore_index=True)
    samples["log_growth"] = np.log10(samples["next_max"] / samples["recent_max"])
    predictors = [c for c in samples if c not in ("fire_idx", "time", "next_max", "log_growth")]
    samples = samples.dropna(subset=[*predictors, "log_growth"]).reset_index(drop=True)
    return samples, predictors


def cross_validate(samples: pd.DataFrame, predictors, model=None, *, folds: int = 5) -> tuple:
    """Test a scikit-learn regressor on fires that were not used to fit it.

    Hours of one fire are nearly copies of each other, so whole fires are held out. Returns
    ``(scores, predictions)``; ``scores`` has the root-mean-square error of log10 growth and R2 for
    the model and for persistence (no growth). A model is of use only if it beats persistence.
    The default is a random forest.
    """
    from sklearn.base import clone
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import GroupKFold
    if model is None:
        model = RandomForestRegressor(200, max_depth=10, min_samples_leaf=10, max_features=0.3, n_jobs=-1, random_state=0)
    x, y = samples[list(predictors)], samples["log_growth"]
    predicted = pd.Series(np.nan, index=samples.index, name="predicted_log_growth")
    groups = samples["fire_idx"]
    for train, test in GroupKFold(min(folds, groups.nunique())).split(x, y, groups):
        predicted.iloc[test] = clone(model).fit(x.iloc[train], y.iloc[train]).predict(x.iloc[test])
    spread = ((y - y.mean()) ** 2).mean()
    scores = pd.DataFrame({name: {"rmse": np.sqrt(((y - p) ** 2).mean()), "r2": 1 - ((y - p) ** 2).mean() / spread}
                           for name, p in (("model", predicted), ("persistence", pd.Series(0.0, index=y.index)))}).T
    return scores, samples[["fire_idx", "time", "log_growth"]].assign(predicted_log_growth=predicted)
