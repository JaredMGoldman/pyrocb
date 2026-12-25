"""Weather models on pressure levels: GFS, FNL, NAM, RRFS and ECMWF open data."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import requests

from ..soundings import VARIABLES
from .base import ModelClient

__all__ = ["GFSClient", "GFSHistoricalClient", "FNLClient", "NAMClient", "RRFSClient", "RRFSLocalClient", "ECMWFClient"]

# NCEI's own S3-compatible server. The same bucket name on AWS refuses anonymous access, and the
# older www.ncei.noaa.gov/data/ folders no longer have these models.
_NCEI = "https://www.ncei.noaa.gov/oa/prod-model"


class GFSClient(ModelClient):
    """NCEP GFS 0.5 degree from NCEI. Runs at 00/06/12/18 UTC, steps of 3 h.

    NCEI is about a day behind, so runs it does not have yet come from NOAA's copy on AWS.
    """

    name = "gfs"
    summary = "NCEP GFS 0.5 deg, 3-hourly steps"
    lead_step = 3
    base_url = f"{_NCEI}/global-forecast-system/access/grid-004-0.5-degree/analysis"
    recent_url = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"

    def raw_file(self, time, lead_hours):
        name = f"gfs_4_{time:%Y%m%d}_{time:%H}00_{lead_hours:03d}.grb2"
        try:
            return self.download(f"{self.base_url}/{time:%Y%m}/{time:%Y%m%d}/{name}", "raw")
        except requests.HTTPError as exc:
            if exc.response.status_code != 404:
                raise
        return self.download(self.recent_file(time, lead_hours), "raw", name=name)

    def recent_file(self, time, lead_hours):
        return f"{self.recent_url}/gfs.{time:%Y%m%d}/{time:%H}/atmos/gfs.t{time:%H}z.pgrb2.0p50.f{lead_hours:03d}"


class GFSHistoricalClient(ModelClient):
    """Older GFS analyses from NCEI (March 2004 to May 2020; 1 degree at first, 0.5 degree later). Steps 0, 3, 6 h."""

    name = "gfs_historical"
    summary = "older GFS analyses from NCEI, 1 or 0.5 deg"
    lead_step = 3
    base_url = f"{_NCEI}/global-forecast-system/access/historical/analysis"

    def raw_file(self, time, lead_hours):
        folder = f"{self.base_url}/{time:%Y%m}/{time:%Y%m%d}"
        tail = f"{time:%Y%m%d}_{time:%H}00_{lead_hours:03d}"
        names = [f"gfsanl_4_{tail}.grb2", f"gfsanl_3_{tail}.grb2", f"gfsanl_3_{tail}.grb"]
        for name in reversed(names):  # the order the original pipeline tried them in
            try:
                return self.download(f"{folder}/{name}", "raw")
            except requests.HTTPError as exc:
                if exc.response.status_code != 404:
                    raise
        raise FileNotFoundError(f"no GFS analysis for {time} +{lead_hours} h in {folder}")


class FNLClient(ModelClient):
    """NCEP FNL 0.25 degree analysis from NCAR RDA (d083003). Runs every 6 h, steps 0, 3, 6, 9 h.

    Files are global with all fields, about 470 MB each.
    """

    name = "fnl"
    summary = "NCEP FNL 0.25 deg analysis (470 MB per file)"
    lead_step = 3
    base_url = "https://tds.gdex.ucar.edu/thredds/fileServer/files/g/d083003"

    def raw_file(self, time, lead_hours):
        return self.download(f"{self.base_url}/{time:%Y}/{time:%Y%m}/gdas1.fnl0p25.{time:%Y%m%d%H}.f{lead_hours:02d}.grib2",
                             "raw")


class NAMClient(ModelClient):
    """NAM 12 km (grid 218) forecasts from NCEI."""

    name = "nam"
    summary = "NAM 12 km forecasts over North America"
    base_url = f"{_NCEI}/north-american-mesoscale-model/access/forecast"

    def raw_file(self, time, lead_hours):
        name = f"nam_218_{time:%Y%m%d}_{time:%H}00_{lead_hours:03d}.grb2"
        return self.download(f"{self.base_url}/{time:%Y%m}/{time:%Y%m%d}/{name}", "raw")


class RRFSClient(ModelClient):
    """RRFS on pressure levels from NOAA's public buckets.

    ``product="operational"`` is the 13 km output from 2026-08-12 on; ``"prototype"`` is the 3 km
    RRFS-A output from before that. Use ``coarsen=3`` with 3 km data unless you need every cell.
    """

    name = "rrfs"
    summary = "RRFS 13 km (operational) or 3 km (prototype)"
    _PRODUCTS = {"operational": ("https://noaa-rrfs-ops-pds.s3.amazonaws.com", "13km"),
                 "prototype": ("https://noaa-rrfs-pds.s3.amazonaws.com/rrfs_a", "3km")}

    def __init__(self, product="operational", cache_dir=None, keep_raw=False):
        if product not in self._PRODUCTS:
            raise ValueError(f"product must be one of {sorted(self._PRODUCTS)}")
        self.name = f"rrfs_{product}"
        super().__init__(cache_dir, keep_raw)
        self.base_url, self.resolution = self._PRODUCTS[product]

    def raw_file(self, time, lead_hours):
        return self.download(self.recent_file(time, lead_hours), "raw", f"{time:%Y%m%d}")

    def recent_file(self, time, lead_hours):
        return (f"{self.base_url}/rrfs.{time:%Y%m%d}/{time:%H}/"
                f"rrfs.t{time:%H}z.prslev.{self.resolution}.f{lead_hours:03d}.na.grib2")


class RRFSLocalClient(ModelClient):
    """RRFS files already on disk, as ``<root>/<YYYYMMDD>/rrfs.tHHz.prslev.<res>.fFFF.na.grib2``.

    Made for hourly reanalyses with gaps: if a valid time has no f000 file, the shortest forecast of
    an earlier run that day is used instead. ``overrides`` maps ``(YYYYMMDD, hour)`` to a path below
    ``root`` for hours that need a hand-picked file. Files are never deleted.
    """

    name = "rrfs_local"
    summary = "RRFS GRIB files on your disk, with gaps filled from earlier runs"

    def __init__(self, root, resolution="3km", overrides=None, cache_dir=None):
        super().__init__(cache_dir, keep_raw=True)
        self.root, self.resolution, self.overrides = Path(root), resolution, dict(overrides or {})

    def raw_file(self, time, lead_hours=0):
        valid = time + pd.Timedelta(hours=lead_hours)
        folder = self.root / f"{valid:%Y%m%d}"
        override = self.overrides.get((f"{valid:%Y%m%d}", valid.hour))
        candidates = [folder / self._file(valid.hour, 0)]
        if override:
            candidates.append(self.root / override)
        candidates += [folder / self._file(valid.hour - lead, lead) for lead in range(1, valid.hour + 1)]
        for path in candidates:
            if path.exists():
                return path
        raise FileNotFoundError(f"no RRFS file covers {valid} under {self.root}")

    def _file(self, hour, lead):
        return f"rrfs.t{hour:02d}z.prslev.{self.resolution}.f{lead:03d}.na.grib2"


class ECMWFClient(ModelClient):
    """ECMWF IFS open data (0.25 degree forecasts). Needs ``pip install ecmwf-opendata``."""

    name = "ecmwf"
    summary = "ECMWF IFS open-data forecasts, 0.25 deg"
    lead_step = 3

    def raw_file(self, time, lead_hours):
        from ecmwf.opendata import Client as OpenData
        path = self.cache_dir / "raw" / f"ifs_{time:%Y%m%d%H}_f{lead_hours:03d}.grib2"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_name(f"{path.name}.{os.getpid()}.part")
            OpenData(source="aws").retrieve(date=f"{time:%Y%m%d}", time=time.hour, step=lead_hours, stream="oper",
                                            type="fc", levtype="pl", param=list(VARIABLES), target=str(part))
            os.replace(part, path)
        return path
