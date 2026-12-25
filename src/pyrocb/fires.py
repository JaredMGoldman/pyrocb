"""Fires: where they are and what area their soundings come from.

A :class:`Fire` is a name, an id and a polygon in longitude/latitude. Lists of them can be made
from points, polygons, NGFS daily summaries, the current or historical US and Canadian incident
feeds (:mod:`pyrocb.incidents`), or a manifest CSV written earlier.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

__all__ = ["Fire", "circle", "buffer_meters", "fires_from_points", "fires_from_ngfs", "parse_ngfs_filename",
           "read_manifest", "write_manifest"]

#: Radius given to fires known only as a point.
DEFAULT_RADIUS_KM = 5.0

_CANADA = {"alberta", "british columbia", "manitoba", "new brunswick", "newfoundland and labrador",
           "northwest territories", "nova scotia", "nunavut", "ontario", "prince edward island",
           "quebec", "saskatchewan", "yukon"}
_NGFS_NAME = re.compile(r"^multistream_fire_summary_(\d{8}T\d{6})_to_(\d{8}T\d{6})\.csv$")


@dataclass(frozen=True)
class Fire:
    """One fire.

    ``elevation`` (m) overrides the ETOPO height at the polygon's centroid. ``attributes`` holds
    anything else worth keeping, such as country, start date or fire radiative power.
    """

    name: str
    id: str
    geometry: BaseGeometry
    elevation: float | None = None
    attributes: dict = field(default_factory=dict, compare=False)

    @classmethod
    def from_point(cls, name, lat, lon, *, radius_km=DEFAULT_RADIUS_KM, id=None, elevation=None,
                   **attributes) -> "Fire":
        return cls(name, id or name, circle(lat, lon, radius_km), elevation, attributes)

    def footprint(self, padding: float = 0.3) -> BaseGeometry:
        """The polygon widened by ``padding`` degrees; soundings inside it belong to the fire."""
        return _widen(self.geometry, padding) if padding > 0 else self.geometry

    def surface_elevation(self) -> float:
        """``elevation`` if set, else ETOPO at the centroid.

        Every sounding of the fire uses this one height, whichever model grid it came from. The
        grid cells' own heights can be hundreds of metres off in mountains.
        """
        if self.elevation is not None:
            return float(self.elevation)
        from .elevation import get_elevation
        centre = self.geometry.centroid
        return get_elevation(centre.y, centre.x)


@lru_cache(maxsize=2048)
def _widen(geometry, degrees):
    return geometry.buffer(degrees)  # slow for detailed perimeters, and needed again for every batch of times


def circle(lat: float, lon: float, radius_km: float = DEFAULT_RADIUS_KM) -> Polygon:
    """A circle of ``radius_km`` around a point, as a longitude/latitude polygon."""
    angle = np.linspace(0, 2 * np.pi, 64)
    dlat, dlon = radius_km / 111.0, radius_km / (111.0 * np.cos(np.radians(lat)))
    return Polygon(zip(lon + dlon * np.cos(angle), lat + dlat * np.sin(angle)))


def buffer_meters(geometry: BaseGeometry, distance_m: float) -> BaseGeometry:
    """Widen a longitude/latitude polygon by a distance in metres (via its local UTM zone)."""
    if geometry.is_empty:
        return geometry
    import pyproj
    from shapely.ops import transform
    centre = geometry.centroid
    zone = min(int((centre.x + 180) // 6) + 1, 60)
    utm = pyproj.CRS.from_epsg((32600 if centre.y >= 0 else 32700) + zone)
    forward = pyproj.Transformer.from_crs(4326, utm, always_xy=True).transform
    back = pyproj.Transformer.from_crs(utm, 4326, always_xy=True).transform
    return transform(back, transform(forward, geometry).buffer(distance_m))


def fires_from_points(table: pd.DataFrame, *, name="name", lat="latitude", lon="longitude",
                      radius_km=DEFAULT_RADIUS_KM, elevation: str | None = None) -> list[Fire]:
    """One fire per row of a table; rows without a position are skipped.

    ``radius_km`` is a number or the name of a column; ``elevation`` an optional column name.
    """
    fires = []
    for k, row in enumerate(table.to_dict("records")):
        if not (np.isfinite(row[lat]) and np.isfinite(row[lon])):
            continue
        extra = {c: v for c, v in row.items() if c not in (name, lat, lon, elevation)}
        fires.append(Fire(str(row[name]).strip(), f"fire_idx_{k}",
                          circle(row[lat], row[lon], row[radius_km] if isinstance(radius_km, str) else radius_km),
                          float(row[elevation]) if elevation else None, extra))
    return fires


def parse_ngfs_filename(path):
    """``(start, end)`` UTC timestamps of an NGFS daily summary, or None for any other file."""
    match = _NGFS_NAME.match(Path(path).name)
    if not match:
        return None
    return tuple(pd.to_datetime(s, format="%Y%m%dT%H%M%S", utc=True) for s in match.groups())


def fires_from_ngfs(path, location: str = "centroid", radius_km: float = DEFAULT_RADIUS_KM) -> list[Fire]:
    """Fires in an NGFS daily summary (one file per 06-06 UTC day).

    ``location="centroid"`` uses the reported position and an ETOPO elevation.
    ``location="max_elevation"`` uses the highest pixel of the most energetic fire front together
    with the elevation in the file (needs the ``component1_max_elevation_*`` columns).
    """
    df = pd.read_csv(path)
    if location == "centroid":
        lat, lon, elevation = "latitude_b5", "longitude_b5", None
        df = df[(df[lat] != -999) & (df[lon] != -999)]
    elif location == "max_elevation":
        lat, lon, elevation = (f"component1_max_elevation_{c}" for c in ("lat", "lon", "m"))
        df = df.dropna(subset=[lat, lon, elevation])
    else:
        raise ValueError("location must be 'centroid' or 'max_elevation'")
    window = parse_ngfs_filename(path)
    fires = []
    for k, row in enumerate(df.to_dict("records")):
        attributes = {"country": "CAN" if str(row.get("state")).strip().lower() in _CANADA else "USA",
                      "status": "Active", "feature_frp": row.get("feature_frp")}
        if window:
            attributes.update(start_date=str(window[0].tz_localize(None)), end_date=str(window[1].tz_localize(None)))
        fires.append(Fire(str(row["known_incident_name"]).strip(), f"fire_idx_{k}",
                          circle(row[lat], row[lon], radius_km),
                          float(row[elevation]) if elevation else None, attributes))
    return fires


def write_manifest(fires: list[Fire], path) -> Path:
    """Save fires to CSV; :func:`read_manifest` reads them back."""
    from .io import write_table
    rows = [{"fire_index_id": f.id, "name": f.name, **f.attributes, "fire_elevation_m": f.elevation,
             "wkt_geometry": f.geometry.wkt} for f in fires]
    return write_table(pd.DataFrame(rows, columns=None if rows else ["fire_index_id", "name", "wkt_geometry"]), path)


def read_manifest(path) -> list[Fire]:
    """Read a manifest CSV (columns ``name``, ``fire_index_id``, ``wkt_geometry``)."""
    df = pd.read_csv(path)
    skip = {"name", "fire_index_id", "wkt_geometry", "fire_elevation_m"}
    fires = []
    for row in df.to_dict("records"):
        if not isinstance(row["wkt_geometry"], str):
            continue
        elevation = row.get("fire_elevation_m")
        fires.append(Fire(row["name"], row["fire_index_id"], shapely.from_wkt(row["wkt_geometry"]),
                          None if elevation is None or pd.isna(elevation) else float(elevation),
                          {k: v for k, v in row.items() if k not in skip}))
    return fires
