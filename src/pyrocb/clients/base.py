"""What the data clients have in common.

Three kinds of client, by how they are asked:

* model clients -- ``fetch(time, lead_hours=0, bbox=None, coarsen=1)`` gives a pressure-level
  dataset ready for :func:`pyrocb.pft_grid` or :class:`pyrocb.SoundingCache`;
* area clients -- ``fetch(polygon, start, end, variables)`` gives a dataset for one area;
* detection clients -- ``fetch_day(day, fires)`` gives a table with the fire each row belongs to.

Downloads are kept under ``<data dir>/downloads/<client>/`` and reused.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import shapely
import xarray as xr
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .. import config
from ..io import download
from ..parallel import bounded_map
from ..soundings import VARIABLES, coarsen, crop, standardize

__all__ = ["Client", "ModelClient", "DetectionClient"]


class Client:
    """Base class: a cache directory, an HTTP session with retries, and a logger."""

    name = ""
    #: one line for :func:`pyrocb.list_clients`
    summary = ""

    def __init__(self, cache_dir=None):
        self.cache_dir = Path(cache_dir) if cache_dir else config.data_dir("downloads", self.name, create=False)
        self.log = logging.getLogger(f"pyrocb.clients.{self.name}")
        self.session = requests.Session()
        retry = Retry(total=4, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504), allowed_methods=("GET",))
        self.session.mount("https://", HTTPAdapter(max_retries=retry))

    def download(self, url, *subdir, name=None, headers=None) -> Path:
        path = self.cache_dir.joinpath(*map(str, subdir), name or url.rsplit("/", 1)[1])
        return download(url, path, session=self.session, headers=headers)

    def listing(self, url, pattern, headers=None) -> list:
        """File names matching ``pattern`` linked from an HTML directory page ([] if there is none)."""
        r = self.session.get(url, timeout=(20, 120), headers=headers)
        if r.status_code == 404:
            return []
        r.raise_for_status()
        return sorted({href.rsplit("/", 1)[-1] for href in re.findall(r'href="([^"]+)"', r.text)
                       if re.search(pattern, href)})

    def s3_listing(self, base_url, prefix) -> list:
        """URLs of all objects under a prefix of a public S3 bucket."""
        urls, token = [], None
        while True:
            params = {"list-type": "2", "prefix": prefix}
            if token:
                params["continuation-token"] = token
            r = self.session.get(f"{base_url}/", params=params, timeout=60)
            r.raise_for_status()
            urls += [f"{base_url}/{key}" for key in re.findall(r"<Key>([^<]+)</Key>", r.text)]
            more = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", r.text)
            if not more:
                return urls
            token = more.group(1)


class ModelClient(Client):
    """Pressure-level fields from a weather model, stored as GRIB."""

    #: hours between forecast steps that exist
    lead_step = 1

    def __init__(self, cache_dir=None, keep_raw: bool = False):
        super().__init__(cache_dir)
        self.keep_raw = keep_raw

    def raw_file(self, time: pd.Timestamp, lead_hours: int) -> Path:
        """Download (or find) the GRIB file of one run and forecast step."""
        raise NotImplementedError

    def available(self, time, lead_hours: int = 0) -> bool:
        """Whether a run has been published up to this forecast step (models with a ``recent_file`` address)."""
        r = self.session.head(self.recent_file(_utc(time), int(lead_hours)), timeout=30)
        if r.status_code not in (403, 404):
            r.raise_for_status()
        return r.status_code == 200

    def recent_file(self, time: pd.Timestamp, lead_hours: int) -> str:
        """Address of a file of a current run."""
        raise NotImplementedError(f"{self.name} cannot look up its newest run; give the time of the run")

    def _process(self, ds: xr.Dataset, bbox, n: int) -> xr.Dataset:
        ds = standardize(ds)
        return coarsen(crop(ds, bbox) if bbox else ds, n)

    def fetch(self, time, lead_hours: int = 0, bbox=None, coarsen: int = 1, workers: int | None = None) -> xr.Dataset:
        """Fields valid ``lead_hours`` after the model run started at ``time`` (UTC).

        ``bbox`` is ``(west, south, east, north)``; ``coarsen=n`` averages n x n cells. The result is
        cached, and the much larger GRIB file is deleted unless ``keep_raw`` was set.
        """
        with xr.open_dataset(self._fetch_file((time, lead_hours, bbox, coarsen, config.max_workers(workers)))) as ds:
            return ds.load()

    def _fetch_file(self, task) -> Path:
        time, lead, bbox, n, workers = task
        time = _utc(time)
        lead = int(lead)
        if lead % self.lead_step:
            raise ValueError(f"{self.name} has forecasts every {self.lead_step} h, not {lead} h")
        area = "all" if bbox is None else "_".join(f"{x:g}" for x in bbox)
        path = self.cache_dir / "fields" / f"{self.name}_{time:%Y%m%d%H}_f{lead:03d}_{area}_x{n}.nc"
        if path.exists():
            return path
        from ..io import write_netcdf
        raw = self.raw_file(time, lead)
        with _open_grib(raw, list(VARIABLES), bbox, workers) as ds:
            out = self._process(ds, bbox, n).load()
        for v in out.variables.values():
            v.attrs.clear()
        write_netcdf(out, path, complevel=1)
        if not self.keep_raw and self.cache_dir in raw.parents:
            raw.unlink()
        return path

    def fetch_many(self, runs, bbox=None, coarsen: int = 1, workers: int | None = None) -> xr.Dataset:
        """:meth:`fetch` for a list of ``(time, lead_hours)`` pairs, in parallel, joined along time."""
        runs, workers = list(runs), config.max_workers(workers)
        each = max(1, workers // max(1, len(runs)))
        tasks = [(t, lead, bbox, coarsen, each) for t, lead in runs]
        paths = list(bounded_map(self._fetch_file, tasks, workers=min(len(tasks), workers), ordered=True))
        return join_times([xr.open_dataset(p).load() for p in paths])


#: GRIB files larger than this (bytes) are decoded in parallel; smaller ones take seconds anyway
_LARGE_GRIB = 300e6


def _read_grib(path, short_names) -> xr.Dataset:
    return xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": "", "errors": "ignore"},
                           filter_by_keys={"typeOfLevel": "isobaricInhPa", "shortName": short_names})


def _grib_part(task) -> xr.Dataset:
    path, name, levels, window = task
    with _read_grib(path, name) as ds:
        return ds.isel(isobaricInhPa=levels, **window).load()


def _open_grib(path, names, bbox=None, workers: int = 1) -> xr.Dataset:
    """Open the pressure-level variables. Decoding is the slow step (2 s for each field of a 3 km grid), so
    large files are read by several processes, a few levels of one variable at a time."""
    ds = _read_grib(path, names)
    if not set(names) <= set(ds.data_vars):
        # Older files have humidity on fewer levels than the rest, and cfgrib then leaves it out. Read the
        # variables one by one and keep the levels they share.
        ds.close()
        return xr.merge([_read_grib(path, name) for name in names], join="inner", compat="override")
    if workers <= 1 or Path(path).stat().st_size < _LARGE_GRIB:
        return ds
    window = {}
    if bbox is not None and ds["latitude"].ndim == 2:
        west, south, east, north = bbox
        lat, lon = ds["latitude"].values, (ds["longitude"].values + 180) % 360 - 180
        inside = (lat >= south) & (lat <= north) & (lon >= west) & (lon <= east)
        for dim, hits in zip(ds["latitude"].dims, (inside.any(1), inside.any(0))):
            index = np.flatnonzero(hits)
            window[dim] = slice(index[0], index[-1] + 1) if index.size else slice(0, 0)
    ds.close()
    n = ds.sizes["isobaricInhPa"]
    step = max(1, -(-n * len(names) // workers))
    tasks = [(path, name, slice(i, i + step), window) for name in names for i in range(0, n, step)]
    parts = list(bounded_map(_grib_part, tasks, workers=workers, ordered=True))
    by_name = [[p for p, t in zip(parts, tasks) if t[1] == name] for name in names]
    return xr.merge([xr.concat(group, "isobaricInhPa", coords="minimal", compat="override") for group in by_name],
                    compat="override", join="exact")


def join_times(parts: list) -> xr.Dataset:
    ds = xr.concat(parts, dim="time", data_vars="all", coords="minimal", compat="override", join="exact")
    return ds.sortby("time")


class DetectionClient(Client):
    """Satellite products matched to a list of fires, a UTC day at a time."""

    #: columns of the result after fire_name, fire_idx and time
    columns: tuple = ()

    def fetch_day(self, day, fires) -> pd.DataFrame:
        """Rows for every :class:`pyrocb.Fire` on one UTC day."""
        day = _utc(day).normalize()
        rows = list(self._rows(day, fires)) if fires else []
        names = ["fire_name", "fire_idx", "time", *self.columns]
        out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=names)
        return out[[c for c in names if c in out]]

    def fetch_days(self, days, fires) -> pd.DataFrame:
        """:meth:`fetch_day` for several days; ``fires`` is a list, or a function of the day."""
        return pd.concat([self.fetch_day(d, fires(d) if callable(fires) else fires) for d in days], ignore_index=True)

    def _rows(self, day, fires):
        raise NotImplementedError


def _utc(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo else t


def bounds_of(fires, pad: float = 0.1) -> tuple:
    """Box around all fires, so a file is cropped once before looking at each fire."""
    b = np.array([f.geometry.bounds for f in fires])
    return b[:, 0].min() - pad, b[:, 1].min() - pad, b[:, 2].max() + pad, b[:, 3].max() + pad


def _near(fires, lat, lon) -> np.ndarray:
    """Indices of the points in the 0.1 degree boxes that the fires' bounding boxes touch."""
    def box(degrees, offset, n):
        return np.clip(np.floor((degrees + offset) * 10), 0, n - 1).astype(int)
    touched = np.zeros((1800, 3600), bool)
    for fire in fires:
        west, south, east, north = fire.geometry.bounds
        touched[box(south, 90, 1800):box(north, 90, 1800) + 1, box(west, 180, 3600):box(east, 180, 3600) + 1] = True
    good = np.flatnonzero(np.isfinite(lat) & np.isfinite(lon))
    return good[touched[box(lat[good], 90, 1800), box(lon[good], 180, 3600)]]


def match_points(fires, lat, lon):
    """Yield ``(fire, index array)`` for the points inside each fire's polygon."""
    lat, lon = np.ravel(lat), np.ravel(lon)
    near = _near(fires, lat, lon)  # satellite grids have millions of cells, almost all far from any fire
    tree = shapely.STRtree(shapely.points(lon[near], lat[near]))
    for fire in fires:
        index = near[np.sort(tree.query(fire.geometry, predicate="contains"))]
        if index.size:
            yield fire, index


def clip_2d(ds: xr.Dataset, lat: str, lon: str, bbox) -> xr.Dataset | None:
    """Rows and columns of a curvilinear grid that touch ``bbox``; None if there are none."""
    west, south, east, north = bbox
    la, lo = ds[lat].values, ds[lon].values
    inside = (la >= south) & (la <= north) & (lo >= west) & (lo <= east)
    rows, cols = np.flatnonzero(inside.any(1)), np.flatnonzero(inside.any(0))
    if not rows.size:
        return None
    y, x = ds[lat].dims
    return ds.isel({y: slice(rows[0], rows[-1] + 1), x: slice(cols[0], cols[-1] + 1)})


def period(start, end) -> tuple:
    start, end = _utc(start), _utc(end)
    if end < start:
        raise ValueError("end must not be before start")
    return start, end
