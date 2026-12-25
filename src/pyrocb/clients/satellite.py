"""Fire detections and fire radiative power (FRP) from satellites."""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from io import StringIO

import numpy as np
import pandas as pd
import xarray as xr

from .. import config
from ..fires import buffer_meters
from .base import Client, DetectionClient, bounds_of, clip_2d, match_points, period

__all__ = ["RAVEClient", "GOESCloudMaskClient", "EFIREClient", "VIIRSClient", "FIRMSClient", "MODISClient"]


class RAVEClient(DetectionClient):
    """NOAA RAVE hourly fire emissions and FRP on a 3 km North American grid (September 2024 on)."""

    name = "rave"
    summary = "NOAA RAVE hourly FRP and emissions, 3 km"
    base_url = "https://www.ospo.noaa.gov/pub/Blended/RAVE/RAVE-HrlyEmiss-3km"
    columns = ("latitude", "longitude", "FRP_MEAN", "FRP_SD")

    def __init__(self, cache_dir=None, variables=("FRP_MEAN", "FRP_SD")):
        super().__init__(cache_dir)
        self.variables = tuple(variables)
        self.columns = ("latitude", "longitude", *self.variables)
        self._months = {}
        self._last_grid = (None, None)

    def _files(self, start, end):
        """``[(time, url)]`` with ``start <= time < end``; the newest version of each hour."""
        found = {}
        for month in pd.period_range(start, end, freq="M"):
            folder = f"{self.base_url}/{month.year:04d}/{month.month:02d}"
            if folder not in self._months:
                self._months[folder] = self.listing(folder + "/", r"\.nc$")
            for name in self._months[folder]:
                stamp = re.search(r"_s(\d{10})", name)
                if stamp:
                    time = pd.to_datetime(stamp.group(1), format="%Y%m%d%H")
                    if start <= time < end:
                        found[time] = f"{folder}/{name}"  # names sort by version, then creation time
        return sorted(found.items())

    def _fields(self, start, end, bbox):
        """Yield ``(time, dataset)`` cropped to ``bbox``, with 2-D ``lat``/``lon`` variables."""
        files = self._files(start, end)
        with ThreadPoolExecutor(6) as pool:
            paths = list(pool.map(lambda f: self.download(f[1], f"{f[0]:%Y%m%d}"), files))
        for (time, _), path in zip(files, paths):
            with xr.open_dataset(path) as ds:
                if "time" in ds.dims:
                    ds = ds.isel(time=0)
                window, coords = self._grid(ds, bbox)
                if window is not None:
                    yield time, ds[list(self.variables)].isel(window).load().assign(coords)

    def _grid(self, ds, bbox):
        """Where ``bbox`` lies in the grid, and the coordinates there. Every file repeats the same 16 million cells, so
        they are only read again if the edges of the grid differ from those of the last file."""
        ds = ds[["grid_latt", "grid_lont"]].rename({"grid_latt": "lat", "grid_lont": "lon"}).reset_coords()
        edges = [ds[v][{d: k}].values.tobytes() for v in ("lat", "lon") for d in ds["lat"].dims for k in (0, -1)]
        key = (tuple(ds.sizes.items()), tuple(edges), tuple(bbox))
        if self._last_grid[0] != key:
            whole = ds.assign(lon=(ds["lon"] + 180) % 360 - 180,
                              **{f"_{d}": (d, np.arange(ds.sizes[d])) for d in ds["lat"].dims})
            part = clip_2d(whole, "lat", "lon", bbox)
            found = (None, None)
            if part is not None:
                part = part.load()
                found = ({d: slice(int(part[f"_{d}"][0]), int(part[f"_{d}"][-1]) + 1) for d in ds["lat"].dims},
                         {"lat": part["lat"], "lon": part["lon"]})
            self._last_grid = (key, found)
        return self._last_grid[1]

    def _rows(self, day, fires):
        grid = matches = None
        for time, ds in self._fields(day, day + pd.Timedelta(days=1), bounds_of(fires)):
            if grid is not self._last_grid:
                grid = self._last_grid
                lat, lon = ds.lat.values.ravel(), ds.lon.values.ravel()
                matches = list(match_points(fires, lat, lon))
            for fire, index in matches:
                yield pd.DataFrame({"fire_name": fire.name, "fire_idx": fire.id, "time": time, "latitude": lat[index],
                                    "longitude": lon[index],
                                    **{v: ds[v].values.ravel()[index] for v in self.variables}})

    def fetch(self, polygon, start, end, buffer_m: float = 3000) -> xr.Dataset:
        """Hourly totals over a polygon (widened by one cell); ``*_SD`` add in quadrature."""
        start, end = period(start, end)
        area = buffer_meters(polygon, buffer_m)
        from ..fires import Fire
        times, rows = [], []
        for time, ds in self._fields(start, end + pd.Timedelta(seconds=1), area.bounds):
            index = next((i for _, i in match_points([Fire("", "", area)], ds.lat.values, ds.lon.values)), [])
            values = {v: ds[v].values.ravel()[index] for v in self.variables}
            times.append(time)
            rows.append([np.sqrt(np.nansum(a ** 2)) if v.endswith("_SD") else np.nansum(a) for v, a in values.items()])
        if not times:
            raise FileNotFoundError(f"no RAVE files between {start} and {end}")
        return xr.Dataset({v: ("time", np.array(rows)[:, k]) for k, v in enumerate(self.variables)},
                          coords={"time": times})


class GOESCloudMaskClient(DetectionClient):
    """Cloud fraction over each fire from the GOES-R clear-sky mask (ABI-L2-ACM), scan by scan.

    ``sector="conus"`` has a scan every 5 minutes, ``"full_disk"`` every 10 and reaches Alaska and
    western Canada. A day is several GB; ``every`` keeps only each n-th scan.
    """

    name = "goes_cloud"
    summary = "cloud fraction over fires from GOES ABI"
    columns = ("cloud_fraction", "n_pixels")
    _PRODUCTS = {"conus": "ABI-L2-ACMC", "full_disk": "ABI-L2-ACMF"}

    def __init__(self, sector="conus", satellite=18, every=1, cache_dir=None):
        if sector not in self._PRODUCTS:
            raise ValueError(f"sector must be one of {sorted(self._PRODUCTS)}")
        super().__init__(cache_dir)
        self.product, self.every = self._PRODUCTS[sector], every
        self.base_url = f"https://noaa-goes{satellite}.s3.amazonaws.com"
        self._grid = None

    def _rows(self, day, fires):
        urls = self.s3_listing(self.base_url, f"{self.product}/{day:%Y/%j}/")
        west, south, east, north = bounds_of(fires)
        for url in urls[::self.every]:
            path = self.download(url, self.product, f"{day:%Y%m%d}")
            with xr.open_dataset(path) as ds:
                lat, lon = self._lat_lon(ds)
                near = (lat >= south) & (lat <= north) & (lon >= west) & (lon <= east)
                mask = ds["BCM"].values[near]
                time = pd.Timestamp(ds["t"].values)
            for fire, index in match_points(fires, lat[near], lon[near]):
                values = mask[index]
                n = int(np.isfinite(values).sum())
                if n:
                    yield pd.DataFrame({"fire_name": [fire.name], "fire_idx": fire.id, "time": time,
                                        "cloud_fraction": float(np.nanmean(values)), "n_pixels": n})

    def _lat_lon(self, ds):
        """Positions of the fixed grid: scan angle times satellite height is a map coordinate."""
        import pyproj
        a = ds["goes_imager_projection"].attrs
        key = (a["longitude_of_projection_origin"], ds.sizes["x"], ds.sizes["y"], float(ds.x[0]), float(ds.y[0]))
        if self._grid is None or self._grid[0] != key:
            h = a["perspective_point_height"]
            crs = pyproj.CRS.from_proj4(
                f"+proj=geos +h={h} +lon_0={key[0]} +sweep={a['sweep_angle_axis']} "
                f"+a={a['semi_major_axis']} +b={a['semi_minor_axis']} +units=m +no_defs")
            lon, lat = pyproj.Transformer.from_crs(crs, 4326, always_xy=True).transform(
                *np.meshgrid(ds.x.values * h, ds.y.values * h))
            self._grid = key, lat, lon
        return self._grid[1:]


class EFIREClient(DetectionClient):
    """NOAA's operational VIIRS I-band fires (EFIRE), summed per fire and overpass.

    There are about 1000 small global files per satellite and day, all of which must be fetched.
    """

    name = "efire"
    summary = "NOAA operational VIIRS fire detections"
    columns = ("frp_mw", "n_pixels", "source")
    BUCKETS = {"SNPP": "snpp", "NOAA-20": "n20", "NOAA-21": "n21"}

    def __init__(self, satellites=("SNPP", "NOAA-20", "NOAA-21"), cache_dir=None, threads=8):
        super().__init__(cache_dir)
        self.satellites, self.threads = tuple(satellites), threads

    def _rows(self, day, fires):
        from concurrent.futures import ThreadPoolExecutor
        area = bounds_of(fires, 0.5)
        for satellite in self.satellites:
            urls = [u for u in self.s3_listing(f"https://noaa-nesdis-{self.BUCKETS[satellite]}-pds.s3.amazonaws.com",
                                               f"VIIRS_EFIRE_VIIRSI_EDR/{day:%Y/%m/%d}/") if u.endswith(".nc")]
            with ThreadPoolExecutor(self.threads) as pool:
                paths = list(pool.map(lambda u, s=satellite: self.download(u, f"{day:%Y%m%d}", s), urls))
            for path in paths:
                yield from self._granule(path, area, fires, satellite)

    @staticmethod
    def _granule(path, area, fires, satellite):
        with xr.open_dataset(path) as ds:
            if "FP_Latitude" not in ds.variables or not ds.sizes.get("nfire", 0):
                return
            lat, lon, frp = (ds[f"FP_{v}"].values for v in ("Latitude", "Longitude", "FireRadiativePower"))
            stamp = re.search(r"_s(\d{14})", path.name).group(1)
        if not ((lon >= area[0]) & (lon <= area[2]) & (lat >= area[1]) & (lat <= area[3])).any():
            return
        time = pd.to_datetime(stamp, format="%Y%m%d%H%M%S")
        for fire, index in match_points(fires, lat, lon):
            values = frp[index]
            values = values[np.isfinite(values) & (values >= 0)]
            if values.size:
                yield pd.DataFrame({"fire_name": [fire.name], "fire_idx": fire.id, "time": time,
                                    "frp_mw": float(values.sum()), "n_pixels": values.size, "source": satellite})


def earthdata_login():
    """Sign in to NASA Earthdata with ``EARTHDATA_TOKEN`` if it is set, else ``~/.netrc``."""
    import os

    import earthaccess
    try:
        os.environ["EARTHDATA_TOKEN"] = config.get_credential("EARTHDATA_TOKEN")
        earthaccess.login(strategy="environment")
    except config.CredentialError:
        earthaccess.login(strategy="netrc")
    return earthaccess


class VIIRSClient(DetectionClient):
    """NASA VIIRS 375 m active fires, pixel by pixel. Needs a NASA Earthdata login.

    ``is_saturated`` marks pixels whose 4 um channel saturated (above 358 K) or folded over to exactly
    208 K, which happens at very high radiance; their FRP is unreliable.
    """

    name = "viirs"
    summary = "NASA VIIRS 375 m active fire pixels (Earthdata login)"
    PRODUCTS = ("VNP14IMG", "VJ114IMG", "VJ214IMG")  # Suomi NPP, NOAA-20, NOAA-21
    columns = ("source", "latitude", "longitude", "frp_mw", "confidence", "bright_ti4", "bright_ti5", "is_saturated")
    _FIELDS = {"latitude": "FP_latitude", "longitude": "FP_longitude", "frp_mw": "FP_power",
               "confidence": "FP_confidence", "bright_ti4": "FP_T4", "bright_ti5": "FP_T5"}

    def __init__(self, products=PRODUCTS, cache_dir=None):
        super().__init__(cache_dir)
        self.products = tuple(products)

    def _rows(self, day, fires):
        ea = earthdata_login()
        for product in self.products:
            granules = ea.search_data(short_name=product, bounding_box=tuple(map(float, bounds_of(fires))),
                                      temporal=(day, day + pd.Timedelta(days=1)), count=-1)
            folder = self.cache_dir / f"{day:%Y%m%d}" / product
            folder.mkdir(parents=True, exist_ok=True)
            for path in ea.download(granules, folder) if granules else ():
                pixels = self.read_granule(path)
                if pixels is None:
                    continue
                pixels.insert(0, "source", product)
                for fire, index in match_points(fires, pixels.latitude.values, pixels.longitude.values):
                    yield pixels.iloc[index].assign(fire_name=fire.name, fire_idx=fire.id)

    @classmethod
    def read_granule(cls, path) -> pd.DataFrame | None:
        """All fire pixels of a granule file, or None if it has none."""
        stamp = re.search(r"\.A(\d{7}\.\d{4})\.", str(path))
        with xr.open_dataset(path) as ds:
            if "FP_latitude" not in ds.variables or ds["FP_latitude"].size == 0:
                return None
            df = pd.DataFrame({k: ds[v].values if v in ds.variables else np.nan for k, v in cls._FIELDS.items()})
        t4 = df["bright_ti4"]
        df["is_saturated"] = np.where(t4.notna(), (t4 > 358.0) | ((t4 - 208.0).abs() < 0.01), np.nan)
        df["time"] = pd.to_datetime(stamp.group(1), format="%Y%j.%H%M")
        return df


class FIRMSClient(Client):
    """Active-fire detections in an area from NASA FIRMS. Needs a free map key (``FIRMS_MAP_KEY``)."""

    name = "firms"
    summary = "NASA FIRMS active fire points (map key)"
    base_url = "https://firms.modaps.eosdis.nasa.gov/usfs/api/area/csv"

    def fetch(self, polygon, start, end, source="VIIRS_NOAA20_NRT", buffer_m: float = 375,
              clip: bool = False) -> pd.DataFrame:
        """Detections in the bounding box of ``polygon`` (or inside it, with ``clip``), one per row.

        ``source`` is a FIRMS name such as ``VIIRS_SNPP_SP`` or ``MODIS_NRT``.
        """
        start, end = (t.normalize() for t in period(start, end))
        area = buffer_meters(polygon, buffer_m)
        box = ",".join(f"{x:.5f}" for x in area.bounds)
        key = config.get_credential("FIRMS_MAP_KEY")
        frames = []
        for first in pd.date_range(start, end, freq="5D"):  # the service allows 5 days per request
            n = min(5, (end - first).days + 1)
            r = self.session.get(f"{self.base_url}/{key}/{source}/{box}/{n}/{first:%Y-%m-%d}", timeout=60)
            if r.status_code != 200 or "latitude" not in r.text.split("\n", 1)[0]:
                # the key is part of the URL, so do not let requests put it in an error message
                raise RuntimeError(f"FIRMS request failed ({r.status_code}): {r.text[:200].replace(key, '***')}")
            frames.append(pd.read_csv(StringIO(r.text)))
        df = pd.concat(frames, ignore_index=True)
        if df.empty:
            return df.assign(time=pd.Series(dtype="datetime64[ns]"))
        df = df.drop_duplicates(["acq_date", "acq_time", "latitude", "longitude", "satellite"], ignore_index=True)
        df["time"] = pd.to_datetime(df["acq_date"].astype(str) + df["acq_time"].astype(str).str.zfill(4),
                                    format="%Y-%m-%d%H%M")
        if clip:
            import shapely
            df = df[shapely.contains_xy(area, df.longitude, df.latitude)].reset_index(drop=True)
        return df


class MODISClient(Client):
    """MODIS daily 1 km fire product tiles (MYD14A1/MOD14A1) from LAADS. Needs ``LAADS_TOKEN``.

    Reading them needs a GDAL/rasterio build with HDF4 (conda-forge has it; pip wheels do not).
    """

    name = "modis"
    summary = "MODIS daily 1 km fire product (LAADS token, HDF4)"
    base_url = "https://ladsweb.modaps.eosdis.nasa.gov/archive/allData"
    _R = 6371007.181  # radius of the MODIS sinusoidal sphere, m

    def __init__(self, product="MYD14A1", collection="61", cache_dir=None):
        super().__init__(cache_dir)
        self.product, self.collection = product, collection

    @classmethod
    def tiles(cls, polygon) -> list:
        """Sinusoidal tiles (``h08v05`` ...) that a longitude/latitude polygon touches."""
        import shapely
        size = 2 * np.pi * cls._R / 36
        # dense outline: straight lon/lat edges are curves in the sinusoidal projection
        xy = shapely.get_coordinates(shapely.segmentize(polygon, 0.1))
        lon, lat = np.radians(xy).T
        rows = 9 - cls._R * lat / size
        cols = 18 + cls._R * lon * np.cos(lat) / size
        projected = [(c, r) for c, r in zip(cols, rows)]
        shape = shapely.convex_hull(shapely.MultiPoint(projected))
        west, north, east, south = shape.bounds
        return [f"h{h:02d}v{v:02d}" for h in range(int(west), int(east) + 1) for v in range(int(north), int(south) + 1)
                if shape.intersects(shapely.box(h, v, h + 1, v + 1))]

    def fetch(self, polygon, start, end, variables=("MaxFRP",), buffer_m: float = 500) -> xr.Dataset:
        """Daily fields on the sinusoidal grid, NaN outside the polygon, with lat/lon coordinates."""
        import rioxarray
        from rioxarray.merge import merge_arrays
        start, end = (t.normalize() for t in period(start, end))
        area = buffer_meters(polygon, buffer_m)
        headers = {"Authorization": f"Bearer {config.get_credential('LAADS_TOKEN')}"}
        tiles = self.tiles(area)
        days = pd.date_range(start, end, freq="D")
        periods = {}  # files hold 8 days, starting on day 1, 9, 17, ... of the year
        for day in days:
            first = day - pd.Timedelta(days=(day.dayofyear - 1) % 8)
            periods.setdefault(first, []).append(day)
        parts = []
        for first, wanted in periods.items():
            folder = f"{self.base_url}/{self.collection}/{self.product}/{first:%Y/%j}"
            names = [n for n in self.listing(folder + "/", r"\.hdf$", headers) if any(f".{t}." in n for t in tiles)]
            paths = [self.download(f"{folder}/{n}", self.product, headers=headers) for n in names]
            if not paths:
                continue
            bands = [(d - first).days + 1 for d in wanted]
            fields = {}
            for v in variables:
                mosaic = merge_arrays([self._open(rioxarray, p, v).sel(band=bands) for p in paths])
                fields[v] = mosaic.rio.clip([area], 4326, all_touched=True).drop_vars("band").rename(band="time")
            parts.append(xr.Dataset(fields).assign_coords(time=wanted))
        if not parts:
            raise FileNotFoundError(f"no {self.product} files for tiles {tiles}, {start:%Y-%m-%d} to {end:%Y-%m-%d}")
        return add_lat_lon(xr.concat(parts, dim="time"))

    @staticmethod
    def _open(rioxarray, path, variable):
        import rasterio
        with rasterio.open(path) as src:
            names = [s for s in src.subdatasets if s.rsplit(":", 1)[-1] == variable]
            if not names:
                raise KeyError(f"{variable} is not in {path.name}; it has "
                               f"{[s.rsplit(':', 1)[-1] for s in src.subdatasets]}")
        return rioxarray.open_rasterio(names[0], masked=True)


def add_lat_lon(ds: xr.Dataset) -> xr.Dataset:
    """Add 2-D latitude/longitude coordinates to a projected raster."""
    import pyproj
    x, y = np.meshgrid(ds.x.values, ds.y.values)
    lon, lat = pyproj.Transformer.from_crs(ds.rio.crs, 4326, always_xy=True).transform(x, y)
    return ds.assign_coords(latitude=(("y", "x"), lat), longitude=(("y", "x"), lon))
