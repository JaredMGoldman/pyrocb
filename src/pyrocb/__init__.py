"""pyrocb: tools for studying the atmosphere's part in fire-generated thunderstorms.

The names below are the main entry points; each is loaded on first use, so ``import pyrocb``
is quick and does not need the optional dependencies.
"""
from importlib import import_module as _import_module

from ._version import __version__  # noqa: F401

_API = {
    "configure": "config",
    "pft": "plumes", "hdw": "plumes", "pft_grid": "plumes", "hdw_grid": "plumes", "PFTResult": "plumes",
    "standardize": "soundings", "make_sounding": "soundings",
    "SoundingCache": "cache",
    "Fire": "fires", "fires_from_points": "fires", "fires_from_ngfs": "fires", "read_manifest": "fires",
    "write_manifest": "fires",
    "active_fires": "incidents",
    "fire_pft": "aggregate", "fire_pft_batch": "aggregate", "FireJob": "aggregate",
    "get_elevation": "elevation",
    "open_client": "clients", "list_clients": "clients",
    "fetch_day": "forecast", "ngfs_day": "forecast",
    "plot_map": "plotting", "plot_fire": "plotting", "fire_map": "plotting",
    "make_dashboard": "dashboard",
    "bounded_map": "parallel", "run_days": "parallel",
}
__all__ = [*sorted(_API), "__version__"]


def __getattr__(name):
    if name not in _API:
        raise AttributeError(f"module 'pyrocb' has no attribute {name!r}")
    value = getattr(_import_module(f".{_API[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return __all__
