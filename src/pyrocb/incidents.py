"""Fires burning now, or on a past date, in the US and Canada, from public incident data.

Now:   WFIGS current perimeters and incident locations plus Esri's USA Wildfires feed (US), and the
       active-fire perimeters and points of the Canadian Wildland Fire Information System (CWFIS).
Then:  the WFIGS archives, and CWFIS perimeters derived from satellite hotspots (2018 on).
"""
from __future__ import annotations

import logging
import tempfile
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import shapely
from shapely.geometry import shape

from .fires import DEFAULT_RADIUS_KM, Fire, circle
from .io import download

__all__ = ["active_fires", "us_fires", "canadian_fires"]

log = logging.getLogger(__name__)

_WFIGS = "https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/WFIGS_{}/FeatureServer/0/query"
_USA_V1 = "https://services9.arcgis.com/RHVPKKiFTONKtxq3/ArcGIS/rest/services/USA_Wildfires_v1/FeatureServer/0/query"
_CANADA = "https://services.arcgis.com/wjcPoefzjpzCgffS/ArcGIS/rest/services/{}/FeatureServer/0/query"
_CWFIS = "https://cwfis.cfs.nrcan.gc.ca/downloads/hotspots"
_ACRE_KM2 = 0.00404686
#: Reports not updated for this many days count as abandoned: almost half of the WFIGS archive was
#: never marked "out", so without this every past fire would seem to be burning.
STALE_DAYS = 14
#: For past dates that is not enough, because agencies edit old reports in bulk. A report with neither an "out" nor a
#: containment date counts as burning for at most this many days after discovery.
MAX_OPEN_DAYS = 60
_STAGES = ("OUT", "EXTINGUISHED", "UC", "UNDER CONTROL", "BH", "BEING HELD", "OC", "OUT OF CONTROL")


def active_fires(date=None, *, countries=("USA", "CAN"), bbox=None, only_active: bool = True) -> list[Fire]:
    """Fires burning now (``date=None``) or on a past UTC date, as :class:`pyrocb.Fire` objects.

    A perimeter is used where one exists, otherwise a circle with the reported area.
    ``attributes`` has ``country``, ``status``, ``start_date`` and ``area_km2``, and in the US ``type``
    (``WF`` wildfire, ``RX`` prescribed fire, ``CX`` complex).
    ``bbox`` is ``(west, south, east, north)``.
    """
    fires = []
    if "USA" in countries:
        fires += us_fires(date)
    if "CAN" in countries:
        fires += canadian_fires(date)
    if only_active:
        fires = [f for f in fires if f.attributes["status"] != "Out"]
    if bbox is not None:
        area = shapely.box(*bbox)
        fires = [f for f in fires if area.intersects(f.geometry)]
    return fires


def _arcgis(url: str, where: str = "1=1") -> list:
    """All features of an ArcGIS layer, page by page. Raises if a page fails, so that an outage is
    not mistaken for "no fires"."""
    features = []
    while True:
        r = requests.get(url, timeout=60, params={"where": where, "outFields": "*", "f": "geojson", "outSR": 4326,
                                                  "resultOffset": len(features), "resultRecordCount": 2000})
        r.raise_for_status()
        page = r.json()
        if "error" in page:
            raise RuntimeError(f"ArcGIS query failed: {page['error'].get('message')}")
        new = page.get("features", [])
        features += new
        more = page.get("exceededTransferLimit") or page.get("properties", {}).get("exceededTransferLimit")
        if not new or not (more or len(new) == 2000):
            return features


def _day(date):
    start = pd.Timestamp(date)
    start = (start.tz_convert("UTC").tz_localize(None) if start.tzinfo else start).normalize()
    return start, start + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)


def _burning_on(date, prefix: str = "") -> str:
    start, end = _day(date)
    out, contained = f"{prefix}FireOutDateTime", f"{prefix}ContainmentDateTime"
    return (f"{prefix}FireDiscoveryDateTime <= timestamp '{end}' "
            f"AND ({out} IS NULL OR {out} > timestamp '{start}') "
            f"AND ({contained} IS NULL OR {contained} > timestamp '{start}') "
            f"AND ({out} IS NOT NULL OR {contained} IS NOT NULL OR {prefix}FireDiscoveryDateTime > "
            f"timestamp '{start - pd.Timedelta(days=MAX_OPEN_DAYS)}') "
            f"AND {prefix}ModifiedOnDateTime_dt > timestamp '{start - pd.Timedelta(days=STALE_DAYS)}'")


def _first(props: dict, *names, default=None):
    return next((props[n] for n in names if props.get(n) not in (None, "")), default)


def _polygon(feature):
    geometry = feature.get("geometry")
    if not geometry or geometry["type"] not in ("Polygon", "MultiPolygon"):
        return None
    polygon = shape(geometry)
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    return None if polygon.is_empty else polygon


def _time_ms(value):
    return None if value is None else pd.Timestamp(float(value), unit="ms").floor("s")


def us_fires(date=None) -> list[Fire]:
    """US fires; incidents listed in several feeds appear once."""
    if date is None:
        perimeters = _arcgis(_WFIGS.format("Interagency_Perimeters_Current"))
        incidents = _arcgis(_WFIGS.format("Incident_Locations_Current")) + _arcgis(_USA_V1)
        now = pd.Timestamp.now("UTC").tz_localize(None)
    else:
        perimeters = _arcgis(_WFIGS.format("Interagency_Perimeters"), _burning_on(date, "attr_"))
        incidents = _arcgis(_WFIGS.format("Incident_Locations"), _burning_on(date))
        now = _day(date)[0]
    return merge_us(perimeters, incidents, now)


def _irwin(props):
    return str(_first(props, "IrwinID", "attr_IrwinID", "poly_IRWINID", default="")).strip("{} ").upper()


def merge_us(perimeters: list, incidents: list, now: pd.Timestamp) -> list[Fire]:
    """Join incident records to perimeters by IRWIN id, else by name, and drop duplicates."""
    by_id, by_name = {}, {}
    for feature in perimeters:
        polygon = _polygon(feature)
        if polygon is None:
            continue
        props = feature["properties"]
        entry = (polygon, _first(props, "poly_GISAcres"))
        if _irwin(props):
            by_id[_irwin(props)] = entry
        name = str(_first(props, "poly_IncidentName", "attr_IncidentName", "IncidentName", default="")).strip().upper()
        if name:
            by_name.setdefault(name, []).append(entry)

    fires, seen_ids, seen_places = [], set(), {}
    for feature in incidents:
        props = feature["properties"]
        irwin = _irwin(props)
        if irwin and irwin in seen_ids:
            continue
        name = str(_first(props, "IncidentName", "attr_IncidentName", "poly_IncidentName", default="Unnamed")).strip()
        point = _location(feature)
        polygon, acres = by_id.get(irwin) or _same_name(by_name.get(name.upper(), ()), point) or \
            (_polygon(feature), None)
        acres = acres or _first(props, "DailyAcres", "attr_DailyAcres", "attr_IncidentSize", "IncidentSize",
                                "poly_GISAcres")
        if polygon is None:
            if point is None:
                continue
            radius = max(2.5, np.sqrt(float(acres) * _ACRE_KM2 / np.pi)) if acres else DEFAULT_RADIUS_KM
            polygon = circle(point.y, point.x, radius)
        centre = polygon.centroid
        places = seen_places.setdefault(name.upper(), [])
        if any(centre.distance(p) < 0.1 for p in places):
            continue
        places.append(centre)
        if irwin:
            seen_ids.add(irwin)
        out = _time_ms(_first(props, "FireOutDateTime", "attr_FireOutDateTime"))
        start = _time_ms(_first(props, "FireDiscoveryDateTime", "attr_FireDiscoveryDateTime", "poly_CreateDate"))
        fires.append(Fire(name, irwin or f"US_{name.upper().replace(' ', '_')}", polygon, attributes={
            "country": "USA", "status": "Out" if out is not None and out <= now else "Active",
            "type": _first(props, "IncidentTypeCategory", "attr_IncidentTypeCategory"),
            "start_date": start, "area_km2": round(float(acres) * _ACRE_KM2, 3) if acres else None}))
    return fires


def _same_name(entries, point, max_degrees: float = 0.5):
    """The perimeter with the incident's name that is nearest to it. Names repeat ("Creek", "Bear"),
    so a perimeter far from the reported position is a different fire."""
    if point is None:
        return entries[0] if len(entries) == 1 else None
    near = [(point.distance(e[0]), k) for k, e in enumerate(entries)]
    distance, k = min(near, default=(np.inf, None))
    return entries[k] if distance <= max_degrees else None


def _location(feature):
    geometry = feature.get("geometry")
    if geometry and geometry["type"] == "Point" and len(geometry["coordinates"]) >= 2:
        return shape(geometry)
    if geometry and geometry["type"] in ("Polygon", "MultiPolygon"):
        return shape(geometry).centroid
    props = feature["properties"]
    lon = _first(props, "attr_InitialLongitude", "InitialLongitude", "Longitude")
    lat = _first(props, "attr_InitialLatitude", "InitialLatitude", "Latitude")
    return None if lon is None or lat is None else shapely.Point(float(lon), float(lat))


def canadian_fires(date=None) -> list[Fire]:
    """Canadian fire perimeters. Past dates need geopandas and are available from 2018."""
    if date is not None:
        return _canadian_archive(date)
    return merge_canada(_arcgis(_CANADA.format("Active_Wildfire_Perimeters_in_Canada")),
                        _arcgis(_CANADA.format("activefires")))


def merge_canada(perimeters: list, points: list) -> list[Fire]:
    """Give each incident point to the perimeter around it (or nearest to it), then describe every
    perimeter by its earliest start and most severe stage of control."""
    polygons = [(p, f["properties"]) for f in perimeters if (p := _polygon(f)) is not None]
    if not polygons:
        return []
    tree = shapely.STRtree([p for p, _ in polygons])
    pools = [[] for _ in polygons]
    for feature in points:
        if (feature.get("geometry") or {}).get("type") == "Point":
            pools[tree.nearest(shape(feature["geometry"]))].append(feature["properties"])
    fires = []
    for (polygon, props), pool in zip(polygons, pools):
        lower = [{k.lower(): v for k, v in p.items()} for p in pool]
        fallback = _first({k.lower(): v for k, v in props.items()}, "fire_id", "fireid", default="unknown")
        fire_id = next((i for p in lower if (i := _first(p, "fire_id", "fireid", "id", "objectid"))), fallback)
        name = next((n for p in lower if (n := _first(p, "fire_name", "name", "firename"))), f"Fire {fire_id}")
        starts = [t for p in lower if (t := _start(_first(p, "start_date", "startdate", "discovered"))) is not None]
        fires.append(Fire(str(name), f"CA_{fire_id}", polygon, attributes={
            "country": "CAN", "status": _status([_first(p, "status", "stage_of_control", "stage_of_c") for p in lower]),
            "start_date": min(starts, default=None), "area_km2": round(_area_km2(polygon), 3)}))
    return fires


def _start(value):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        t = pd.to_datetime(value, errors="coerce", utc=True)
        return None if pd.isna(t) else t.tz_localize(None)
    return pd.Timestamp(number, unit="ms" if number > 1e11 else "s").floor("s")


def _status(stages) -> str:
    ranks = [_rank(str(s).upper().strip()) for s in stages if s]
    if not ranks:
        return "Active"
    return "Out" if max(ranks) <= 1 else _STAGES[max(ranks)].capitalize()


def _rank(stage: str) -> int:
    exact = {"OC": 7, "BH": 5, "UC": 3, "EX": 1}
    if stage in exact:
        return exact[stage]
    for rank in (7, 5, 3, 1):  # "OUT OF CONTROL" contains "OUT", so look for the severe ones first
        if _STAGES[rank] in stage:
            return rank
    return 0 if stage == "OUT" else 3


def _area_km2(polygon) -> float:
    import pyproj
    from shapely.ops import transform
    project = pyproj.Transformer.from_crs(4326, "ESRI:102001", always_xy=True).transform  # Canada Albers
    return transform(project, polygon).area / 1e6


@lru_cache(maxsize=4)
def _cwfis_season(year: int):
    """Hotspot-derived perimeters of one season: the final archive, else the season so far."""
    import geopandas as gpd

    from . import config
    folder = config.data_dir("downloads", "cwfis")
    try:
        archive = download(f"{_CWFIS}/archive/{year}_perimeters.zip", folder / f"{year}_perimeters.zip")
        with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(archive) as z:
            z.extractall(tmp)
            gdf = gpd.read_file(next(Path(tmp).rglob("*.shp")))
    except requests.HTTPError as exc:
        if exc.response.status_code != 404 or year != pd.Timestamp.now("UTC").year:
            raise
        with tempfile.TemporaryDirectory() as tmp:  # still growing, so not kept
            for ext in ("shp", "shx", "dbf", "prj"):
                download(f"{_CWFIS}/perimeters.{ext}", Path(tmp) / f"perimeters.{ext}")
            gdf = gpd.read_file(Path(tmp) / "perimeters.shp")
    gdf.columns = [c.lower() for c in gdf.columns]
    gdf = gdf.to_crs(4326)
    for c in ("firstdate", "lastdate"):
        gdf[c] = pd.to_datetime(gdf[c], errors="coerce")
    return gdf


def _canadian_archive(date) -> list[Fire]:
    start, end = _day(date)
    if start.year < 2018:
        log.warning("CWFIS has fire perimeters from 2018 on; no Canadian fires for %s", start.date())
        return []
    gdf = _cwfis_season(start.year)
    fires = []
    for row in gdf[(gdf.firstdate <= end) & (gdf.lastdate >= start)].to_dict("records"):
        if row["geometry"] is None or row["geometry"].is_empty:
            continue
        number = row.get("consis_id", row.get("uid", "unknown"))
        fires.append(Fire(f"CWFIS Fire {number}", f"CA_{number}", row["geometry"], attributes={
            "country": "CAN", "status": "Active", "start_date": row["firstdate"],
            "area_km2": round(float(row.get("area") or 0) / 100, 3)}))  # hectares
    return fires
