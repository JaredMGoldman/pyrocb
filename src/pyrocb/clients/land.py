"""Land cover, fuels and ecoregions."""
from __future__ import annotations

import os
import re
import time
import zipfile

import numpy as np
import xarray as xr

from .base import Client
from .satellite import earthdata_login

__all__ = ["LANDFIREClient", "MODISLandCoverClient", "EcoregionClient", "nearest", "RAVE_LAND_COVER"]

#: IGBP class -> land-cover group used by RAVE; urban, snow, barren and water have none.
RAVE_LAND_COVER = {**dict.fromkeys(range(1, 6), "forest"), 6: "shrubland", 7: "shrubland", 8: "savanna", 9: "savanna",
                   10: "grassland", 11: "grassland", 12: "cropland", 14: "cropland"}
#: Western and central North America (west, south, east, north).
DOMAIN = (-140.0, 24.0, -90.0, 75.0)
_FILL = 255


def nearest(grid: xr.DataArray, lat, lon):
    """Values of a static grid at points."""
    return grid.sel(lat=xr.DataArray(np.atleast_1d(lat), dims="point"),
                    lon=xr.DataArray(np.atleast_1d(lon), dims="point"), method="nearest").values


def _grid(bbox, step):
    """Transform and axes of a regular grid; every static layer uses it, so they line up."""
    from rasterio.transform import from_bounds
    west, south, east, north = bbox
    nx, ny = round((east - west) / step), round((north - south) / step)
    return from_bounds(west, south, east, north, nx, ny), north - step * (np.arange(ny) + 0.5), \
        west + step * (np.arange(nx) + 0.5)


class MODISLandCoverClient(Client):
    """MODIS land cover (MCD12Q1, IGBP classes) on a regular grid. Needs a NASA Earthdata login and a
    GDAL build with HDF4."""

    name = "land_cover"
    summary = "MODIS yearly land cover (Earthdata login, HDF4)"

    def fetch(self, year=2024, bbox=DOMAIN, step=0.01) -> xr.Dataset:
        """Dataset with ``igbp`` codes and ``group`` (the RAVE land-cover group, '' where none)."""
        path = self.cache_dir / f"igbp_{year}_{'_'.join(f'{x:g}' for x in bbox)}_{step:g}.nc"
        if not path.exists():
            self._build(path, year, bbox, step)
        with xr.open_dataset(path) as ds:
            ds = ds.load()
        names = np.array([RAVE_LAND_COVER.get(k, "") for k in range(256)])
        return ds.assign(group=(("lat", "lon"), names[ds.igbp.values.astype(int)]))

    def _build(self, path, year, bbox, step):
        import rioxarray

        from ..io import write_netcdf
        ea = earthdata_login()
        granules = ea.search_data(short_name="MCD12Q1", temporal=(f"{year}-01-01", f"{year}-12-31"),
                                  bounding_box=tuple(bbox), count=-1)
        if not granules:
            raise FileNotFoundError(f"no MCD12Q1 tiles for {year}")
        raw = self.cache_dir / "raw" / str(year)
        raw.mkdir(parents=True, exist_ok=True)
        # reproject every tile straight onto the final grid: tiles reprojected one by one land on
        # different lattices, and merging those shifts the map
        transform, lat, lon = _grid(bbox, step)
        mosaic = np.full((lat.size, lon.size), _FILL, np.uint8)
        for tile in ea.download(granules, raw):
            da = rioxarray.open_rasterio(f'HDF4_EOS:EOS_GRID:"{tile}":MCD12Q1:LC_Type1')
            part = da.rio.reproject(4326, transform=transform, shape=mosaic.shape, nodata=_FILL)
            values = part.squeeze("band", drop=True).values.astype(np.uint8)
            mosaic[values != _FILL] = values[values != _FILL]
        write_netcdf(xr.Dataset({"igbp": (("lat", "lon"), mosaic)}, coords={"lat": lat, "lon": lon}), path)


class EcoregionClient(Client):
    """Level I ecoregions of North America (CEC/EPA) on the same grid as the land cover."""

    name = "ecoregions"
    summary = "Level I ecoregions of North America (CEC/EPA)"
    url = "https://dmap-prod-oms-edc.s3.us-east-1.amazonaws.com/ORD/Ecoregions/cec_na/na_cec_eco_l1.zip"

    def shapes(self):
        """The ecoregion polygons as a GeoDataFrame in longitude/latitude."""
        import geopandas as gpd
        gdf = gpd.read_file(f"zip://{self.download(self.url)}").to_crs(4326)
        gdf["geometry"] = gdf.geometry.buffer(0)  # repairs a few self-intersecting polygons
        gdf["NA_L1CODE"] = gdf["NA_L1CODE"].astype(int)
        return gdf

    def fetch(self, bbox=DOMAIN, step=0.01) -> xr.DataArray:
        """Region names on a regular grid, '' where there is no region."""
        from rasterio.features import rasterize
        gdf = self.shapes()
        transform, lat, lon = _grid(bbox, step)
        codes = rasterize(zip(gdf.geometry, gdf["NA_L1CODE"]), out_shape=(lat.size, lon.size), transform=transform,
                          fill=_FILL, dtype="uint8")
        names = np.full(256, "", dtype=object)
        for code, name in gdf[["NA_L1CODE", "NA_L1NAME"]].drop_duplicates().itertuples(index=False):
            names[code] = name
        return xr.DataArray(names[codes].astype(str), dims=("lat", "lon"), coords={"lat": lat, "lon": lon},
                            name="ecoregion")


class LANDFIREClient(Client):
    """LANDFIRE fuels, vegetation and terrain rasters through the LFPS service.

    The service asks for an email address: pass ``email`` or set ``PYROCB_EMAIL``.
    """

    name = "landfire"
    summary = "LANDFIRE fuels, vegetation and terrain (email address)"
    base_url = "https://lfps.usgs.gov/api/job"

    def __init__(self, email=None, cache_dir=None, poll_s=5.0, max_wait_s=1800):
        super().__init__(cache_dir)
        self.email, self.poll_s, self.max_wait_s = email or os.environ.get("PYROCB_EMAIL"), poll_s, max_wait_s

    def fetch(self, polygon, layers, *, projection=None, resolution_m=None) -> xr.Dataset:
        """Layers (product codes such as ``"ELEV2020"``) for the polygon's bounding box."""
        if not self.email:
            raise ValueError("LANDFIRE needs an email address: LANDFIREClient(email=...) or PYROCB_EMAIL")
        job = {"Layer_List": ";".join(layers), "Area_of_Interest": " ".join(f"{x}" for x in polygon.bounds),
               "Email": self.email}
        if projection:
            job["projection"] = int(projection)
        if resolution_m:
            job["resolution"] = int(resolution_m)
        reply = self._post("submit", job)
        job_id = next((reply[k] for k in ("jobId", "job_id", "id") if k in reply), None)
        if job_id is None:
            raise RuntimeError(f"LANDFIRE gave no job id; reply had {sorted(reply)}")
        archive = self.download(self._wait(job_id)["outputFile"], name=f"{re.sub(r'[^A-Za-z0-9_-]', '_', job_id)}.zip")
        folder = archive.with_suffix("")
        with zipfile.ZipFile(archive) as z:
            z.extractall(folder)
        return self._read(folder)

    def _post(self, action, payload):
        r = self.session.post(f"{self.base_url}/{action}", json=payload, timeout=120)
        if not r.ok:
            raise RuntimeError(f"LANDFIRE {action} failed ({r.status_code}): {r.text[:300]}")
        return r.json()

    def _wait(self, job_id):
        deadline = time.monotonic() + self.max_wait_s
        while time.monotonic() < deadline:
            status = self._post("status", {"JobId": job_id})
            state = str(status.get("status") or status.get("state") or "").lower()
            if state in ("succeeded", "success", "complete", "completed"):
                return status
            if state in ("failed", "error", "canceled"):
                raise RuntimeError(f"LANDFIRE job {job_id} {state}")
            time.sleep(self.poll_s)
        raise TimeoutError(f"LANDFIRE job {job_id} did not finish in {self.max_wait_s} s")

    @staticmethod
    def _read(folder):
        import rioxarray
        out = {}
        for tif in sorted([*folder.rglob("*.tif"), *folder.rglob("*.tiff")]):
            da = rioxarray.open_rasterio(tif)
            names = da.attrs.get("long_name", tif.stem)
            names = [names] * da.sizes["band"] if isinstance(names, str) else list(names)
            for k, name in enumerate(names):
                key = name if name not in out else f"{name}_{k + 1}"
                out[key] = da.isel(band=k, drop=True)
        if not out:
            raise FileNotFoundError("the LANDFIRE download has no GeoTIFF files")
        return xr.Dataset(out)
