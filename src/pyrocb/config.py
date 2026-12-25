"""Where pyrocb keeps data, how many processes it uses, and where it finds credentials.

Nothing here touches the disk at import time. Every setting comes from an environment
variable, or from :func:`configure`, which sets the same variable so that worker processes
see it too.

=========================  =====================================  ==========================
Variable                   Meaning                                Default
=========================  =====================================  ==========================
``PYROCB_DATA_DIR``        downloads, sounding caches, outputs    ``~/pyrocb_data``
``PYROCB_MAX_WORKERS``     default size of process pools          CPU count - 1, at most 8
``PYROCB_ELEVATION_FILE``  elevation grid used for lookups        ETOPO 2022 30 arc-second,
                                                                  downloaded when needed
``PYROCB_CONFIG_DIR``      folder searched for credential files   ``~/.config/pyrocb``
=========================  =====================================  ==========================
"""
from __future__ import annotations

import os
import stat
import warnings
from pathlib import Path

__all__ = ["configure", "data_dir", "max_workers", "elevation_file", "get_credential",
           "CredentialError", "CREDENTIALS"]


class CredentialError(RuntimeError):
    """A data service needs a key or token that has not been set up."""


#: credential name -> where to get one
CREDENTIALS = {
    "FIRMS_MAP_KEY": "https://firms.modaps.eosdis.nasa.gov/api/map_key/",
    "LAADS_TOKEN": "https://ladsweb.modaps.eosdis.nasa.gov/ (Login > Generate Token)",
    "EARTHDATA_TOKEN": "https://urs.earthdata.nasa.gov/ (or keep a login in ~/.netrc)",
}


def configure(*, data_dir=None, max_workers=None, elevation_file=None, config_dir=None) -> None:
    """Change settings for this process and the workers it starts. Call it before anything else."""
    for var, value in (("PYROCB_DATA_DIR", data_dir), ("PYROCB_MAX_WORKERS", max_workers),
                       ("PYROCB_ELEVATION_FILE", elevation_file), ("PYROCB_CONFIG_DIR", config_dir)):
        if value is not None:
            os.environ[var] = str(value)


def data_dir(*parts: str, create: bool = True) -> Path:
    """The data directory, or a subdirectory of it (created unless ``create=False``)."""
    path = Path(os.environ.get("PYROCB_DATA_DIR", "~/pyrocb_data")).expanduser().joinpath(*parts)
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def max_workers(requested: int | None = None) -> int:
    """``requested`` if given, else ``PYROCB_MAX_WORKERS``, else a modest default."""
    if requested is None:
        requested = int(os.environ.get("PYROCB_MAX_WORKERS", 0)) or min(8, (os.cpu_count() or 2) - 1)
    return max(1, int(requested))


def elevation_file() -> Path | None:
    value = os.environ.get("PYROCB_ELEVATION_FILE")
    return Path(value).expanduser() if value else None


def get_credential(name: str) -> str:
    """Read a key or token from the environment, else from ``<config dir>/<NAME>``.

    The value is never logged. Raises :class:`CredentialError` saying where to get one.
    """
    value = os.environ.get(name, "").strip()
    if value:
        return value
    path = Path(os.environ.get("PYROCB_CONFIG_DIR", "~/.config/pyrocb")).expanduser() / name
    if path.exists():
        if os.name == "posix" and path.stat().st_mode & (stat.S_IRGRP | stat.S_IROTH):
            warnings.warn(f"{path} is readable by other users; run: chmod 600 {path}", stacklevel=2)
        value = path.read_text().strip()
        if value:
            return value
    raise CredentialError(f"{name} is not set. Get one at {CREDENTIALS.get(name, 'the data provider')}, "
                          f"then export {name}=... or save it in {path}")
