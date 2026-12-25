"""Data sources. ``open_client("gfs")`` makes a client; :func:`list_clients` shows them all.

Client classes load on first use, so a missing optional package only matters for the clients
that need it.
"""
from importlib import import_module as _import_module

import pandas as _pd

__all__ = ["open_client", "list_clients"]

_REGISTRY = {
    "gfs": ("models", "GFSClient"), "gfs_historical": ("models", "GFSHistoricalClient"),
    "fnl": ("models", "FNLClient"), "nam": ("models", "NAMClient"), "rrfs": ("models", "RRFSClient"),
    "rrfs_local": ("models", "RRFSLocalClient"), "ecmwf": ("models", "ECMWFClient"),
    "hrrr": ("surface", "HRRRClient"), "gridmet": ("surface", "GridMETClient"), "esi": ("surface", "ESIClient"),
    "cems_fire": ("surface", "CEMSFireClient"), "firesmoke": ("surface", "FireSmokeClient"),
    "rave": ("satellite", "RAVEClient"), "goes_cloud": ("satellite", "GOESCloudMaskClient"),
    "efire": ("satellite", "EFIREClient"), "viirs": ("satellite", "VIIRSClient"),
    "firms": ("satellite", "FIRMSClient"), "modis": ("satellite", "MODISClient"),
    "landfire": ("land", "LANDFIREClient"), "land_cover": ("land", "MODISLandCoverClient"),
    "ecoregions": ("land", "EcoregionClient"),
}
_CLASSES = {cls: module for module, cls in _REGISTRY.values()}


def _load(name):
    module, cls = _REGISTRY[name]
    return getattr(_import_module(f".{module}", __name__), cls)


def __getattr__(name):
    if name in _CLASSES:
        return getattr(_import_module(f".{_CLASSES[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def open_client(name: str, **options):
    """Make a data client by name; ``options`` go to its constructor."""
    try:
        cls = _load(name.lower())
    except KeyError:
        raise ValueError(f"unknown client {name!r}; choose from {', '.join(_REGISTRY)}") from None
    return cls(**options)


def list_clients() -> _pd.DataFrame:
    """Name, kind and summary of every client."""
    kinds = {"ModelClient": "model", "DetectionClient": "detections"}
    rows = []
    for name in _REGISTRY:
        cls = _load(name)
        kind = next((kinds[b.__name__] for b in cls.__mro__ if b.__name__ in kinds), "area")
        rows.append((name, kind, cls.summary))
    return _pd.DataFrame(rows, columns=["name", "kind", "summary"])
