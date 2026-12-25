"""Surface weather, drought and fire-danger fields for an area."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import shapely
import xarray as xr

from ..fires import buffer_meters
from .base import Client, period

__all__ = ["HRRRClient", "GridMETClient", "ESIClient", "CEMSFireClient",
           "FireSmokeClient"]


def _points_inside(ds, lat, lon, polygon):
    """Boolean grid mask of cell centres within ``polygon``."""
    la, lo = ds[lat], ds[lon]
    if la.ndim == 1:
        lo2, la2 = np.meshgrid(lo.values, la.values)
        return xr.DataArray(shapely.contains_xy(polygon, lo2, la2), dims=(la.dims[0], lo.dims[0]))
    return xr.DataArray(shapely.contains_xy(polygon, lo.values, la.values), dims=la.dims)


class HRRRClient(Client):
    """Area-mean surface weather from HRRR (3 km), or ECMWF IFS outside the lower 48 states.

    Needs ``pip install herbie-data``.
    """

    name = "hrrr"
    summary = "HRRR surface weather over an area (IFS outside CONUS)"
    CONUS = (-125.0, 24.0, -66.0, 50.0)
    HRRR_VARIABLES = (":TMP:2 m", ":DPT:2 m", ":UGRD:10 m", ":VGRD:10 m", ":RH:2 m", ":APCP:")
    IFS_VARIABLES = (":tp:", ":r:1000", ":10u:", ":10v:", ":2t:", ":2d:")

    def __init__(self, model="auto", freq="4h", lead_hours=0, cache_dir=None):
        if model not in ("auto", "hrrr", "ifs"):
            raise ValueError("model must be 'auto', 'hrrr' or 'ifs'")
        super().__init__(cache_dir)
        self.model, self.freq, self.lead_hours = model, freq, lead_hours

    def model_for(self, polygon) -> str:
        return self.model if self.model != "auto" else \
            ("hrrr" if shapely.box(*self.CONUS).contains(shapely.box(*polygon.bounds)) else "ifs")

    def fetch(self, polygon, start, end, variables=None) -> xr.Dataset:
        """Time series of the mean over the polygon, widened by one grid cell.

        ``variables`` are Herbie search patterns; the defaults are temperature, dew point, wind,
        humidity and precipitation.
        """
        from herbie import Herbie
        start, end = period(start, end)
        if self.model_for(polygon) == "hrrr":
            options, cell, times = {"model": "hrrr", "product": "sfc"}, 3000, pd.date_range(start, end, freq=self.freq)
            variables = variables or self.HRRR_VARIABLES
        else:
            options, cell = {"model": "ifs", "product": "enfo"}, 9000
            times = pd.date_range(start.floor("12h"), end.ceil("12h"), freq="6h")
            variables = variables or self.IFS_VARIABLES
        area = buffer_meters(polygon, cell)
        search = variables[0] if len(variables) == 1 else f"(?:{'|'.join(variables)})"
        out = []
        for time in times:
            found = Herbie(time, fxx=self.lead_hours, save_dir=self.cache_dir, verbose=False, **options).xarray(search)
            means = {}
            for ds in found if isinstance(found, list) else [found]:
                ds = ds.assign_coords(longitude=(ds.longitude + 180) % 360 - 180)
                inside = _points_inside(ds, "latitude", "longitude", area)
                if not inside.any():
                    raise ValueError("no grid cell inside the polygon")
                for v in ds.data_vars:
                    if set(inside.dims) <= set(ds[v].dims):
                        field = ds[v].where(inside)
                        means[v] = float(field.mean())
            out.append(xr.Dataset(means).expand_dims(time=[time]))
        return xr.concat(out, dim="time")


class GridMETClient(Client):
    """gridMET daily 4 km surface weather for the contiguous US (University of Idaho)."""

    name = "gridmet"
    summary = "gridMET daily 4 km weather, contiguous US"
    base_url = "https://www.northwestknowledge.net/metdata/data/permanent"

    def fetch(self, polygon, start, end, variables=None) -> xr.Dataset:
        """Daily fields cropped to the polygon's bounding box, NaN outside the polygon.

        If no cell centre lies inside a small polygon, the nearest cell is used.
        """
        start, end = (t.normalize() for t in period(start, end))
        days = pd.date_range(start, end, freq="D")
        names = {y: set(self.listing(f"{self.base_url}/{y}/", r"permanent_gridmet_\d{8}\.nc$")) for y in set(days.year)}
        parts = []
        for day in days:
            name = f"permanent_gridmet_{day:%Y%m%d}.nc"
            if name not in names[day.year]:
                self.log.warning("no gridMET file for %s", day.date())
                continue
            with xr.open_dataset(self.download(f"{self.base_url}/{day.year}/{name}", day.year)) as ds:
                ds = ds[list(variables)] if variables is not None else ds
                inside = _points_inside(ds, "lat", "lon", polygon)
                if not inside.any():
                    c = polygon.centroid
                    part = ds.sel(lat=[c.y], lon=[c.x], method="nearest")
                else:
                    part = ds.where(inside, drop=True)
                part = part.squeeze("day", drop=True) if "day" in part.dims else part.drop_vars("day", errors="ignore")
                parts.append(part.load().expand_dims(time=[day]))
        if not parts:
            raise FileNotFoundError(f"no gridMET files between {start.date()} and {end.date()}")
        return xr.concat(parts, dim="time")


class ESIClient(Client):
    """Evaporative Stress Index, 4-week composites every 7 days, 5 km (SERVIR)."""

    name = "esi"
    summary = "Evaporative Stress Index, weekly, 5 km"
    base_url = "https://gis1.servirglobal.net/data/esi/4WK"

    def fetch(self, polygon, start, end, buffer_m: float = 4000) -> xr.Dataset:
        """Variable ``esi`` on ``(time, y, x)`` for each day, from the composite that covers it."""
        import rioxarray
        start, end = (t.normalize() for t in period(start, end))
        area = buffer_meters(polygon, buffer_m)
        weeks = {}
        for day in pd.date_range(start, end, freq="D"):
            weeks.setdefault(day - pd.Timedelta(days=(day.dayofyear - 1) % 7), []).append(day)
        parts = []
        for week, days in weeks.items():
            names = self.listing(f"{self.base_url}/{week.year}/", rf"_{week:%Y%j}\.tif$")
            if not names:
                self.log.warning("no ESI composite for %s", week.date())
                continue
            path = self.download(f"{self.base_url}/{week.year}/{names[0]}", week.year)
            da = rioxarray.open_rasterio(path, masked=True).squeeze("band", drop=True)
            if da.rio.crs is None:
                da = da.rio.write_crs(4326)
            da = da.rio.clip([area], 4326, all_touched=True)
            parts.append(da.where(da != -9999).expand_dims(time=days))
        if not parts:
            raise FileNotFoundError(f"no ESI composites between {start.date()} and {end.date()}")
        return xr.concat(parts, dim="time").sortby("time").to_dataset(name="esi")


class CEMSFireClient(Client):
    """Daily fire-danger indices since 1940 (FWI, BUI, KBDI, ...) from Copernicus.

    Needs ``pip install cdsapi``, an ECMWF account with its key in ``~/.cdsapirc``, and the dataset's
    licence accepted once at https://ewds.climate.copernicus.eu/datasets/cems-fire-historical-v1
    """

    name = "cems_fire"
    summary = "Copernicus fire-danger indices since 1940 (ECMWF key)"
    dataset = "cems-fire-historical-v1"
    url = "https://ewds.climate.copernicus.eu/api"
    VARIABLES = ("fire_weather_index", "build_up_index", "drought_code", "duff_moisture_code",
                 "fine_fuel_moisture_code", "initial_fire_spread_index", "energy_release_component",
                 "keetch_byram_drought_index")

    def _client(self):
        import cdsapi
        # reads the same key as the Climate Data Store, but talks to the early-warning data store
        with open(os.path.expanduser(os.environ.get("CDSAPI_RC", "~/.cdsapirc"))) as f:
            key = next(line.split(":", 1)[1].strip() for line in f if line.strip().startswith("key:"))
        return cdsapi.Client(url=self.url, key=key, quiet=True, progress=False)

    def request(self, days, bbox, variables=VARIABLES) -> dict:
        """The request for some days; they must form a full (years x months x days) block."""
        days = pd.DatetimeIndex(days)
        west, south, east, north = bbox
        return {"product_type": "reanalysis", "dataset_type": "consolidated_dataset", "system_version": ["4_1"],
                "variable": list(variables), "year": sorted({f"{d.year}" for d in days}),
                "month": sorted({f"{d.month:02d}" for d in days}), "day": sorted({f"{d.day:02d}" for d in days}),
                "grid": "0.25/0.25", "area": [north, west, south, east], "data_format": "netcdf"}

    def download_days(self, days, bbox, out_dir, variables=VARIABLES, *, by="year", threads: int = 4) -> list:
        """Download days in one file per year (or ``by="month"``), skipping files that exist.

        The service runs about one job per account at a time, so a few large requests are quicker than
        many small ones.
        """
        days = pd.Series(1, index=pd.DatetimeIndex(days)).sort_index()
        groups = {f"{p}": g.index for p, g in days.groupby(days.index.to_period("Y" if by == "year" else "M"))}
        os.makedirs(out_dir, exist_ok=True)

        def one(item):
            label, block = item
            path = os.path.join(out_dir, f"cems_fire_{label}.nc")
            if not os.path.exists(path):
                self._client().retrieve(self.dataset, self.request(block, bbox, variables), path + ".part")
                os.replace(path + ".part", path)
            return path

        with ThreadPoolExecutor(threads) as pool:
            return list(pool.map(one, groups.items()))


class FireSmokeClient(Client):
    """Canadian fire-weather forecasts with modelled FRP (UBC, firesmoke.ca), hourly, 12 km, 55 hours.

    Two successive forecasts are the input of :func:`pyrocb.analysis.frp.forecast_frp`. Files are about
    750 MB; only the variables asked for are kept.
    """

    name = "firesmoke"
    summary = "Canadian fire-weather and FRP forecasts, North America"
    base_url = "https://firesmoke.ca/forecasts/fireweather"

    def fetch(self, day, variables=("FRP",)) -> xr.Dataset:
        """Forecast issued for a date (first hour 06 UTC); 2-D ``latitude`` and ``longitude``."""
        day = pd.Timestamp(day).normalize()
        path = self.cache_dir / f"fwf_{day:%Y%m%d}_{'_'.join(sorted(variables))}.nc"
        if not path.exists():
            from ..io import write_netcdf
            raw = self.download(f"{self.base_url}/{day:%Y%m%d}00/fwf-hourly-d02-{day:%Y%m%d}06.nc")
            with xr.open_dataset(raw) as ds:
                time = pd.DatetimeIndex(ds["Time"].values)
                out = xr.Dataset({v: (("time", "y", "x"), ds[v].values) for v in variables},
                                 coords={"time": time, "latitude": (("y", "x"), ds["XLAT"].values),
                                         "longitude": (("y", "x"), ds["XLONG"].values)})
            write_netcdf(out, path)
            raw.unlink()
        with xr.open_dataset(path) as ds:
            return ds.load()

    @staticmethod
    def at_points(ds: xr.Dataset, latitude, longitude) -> xr.Dataset:
        """The nearest model cells to some points (dims ``time, point``), such as a fire's RAVE cells."""
        from scipy.spatial import cKDTree

        def xyz(lat, lon):
            lat, lon = np.deg2rad(np.ravel(lat)), np.deg2rad(np.ravel(lon))
            return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
        _, k = cKDTree(xyz(ds["latitude"].values, ds["longitude"].values)).query(xyz(latitude, longitude))
        y, x = np.unravel_index(k, ds["latitude"].shape)
        return ds.isel(y=xr.DataArray(y, dims="point"), x=xr.DataArray(x, dims="point"))
