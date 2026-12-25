"""Downloads and output files."""
from __future__ import annotations

import logging
import os
import random
import re
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import requests

__all__ = ["download", "write_netcdf", "csv_to_mat", "write_table"]

log = logging.getLogger(__name__)
_locks: dict = defaultdict(threading.Lock)


def download(url: str, path, *, session: requests.Session | None = None, tries: int = 5,
             timeout: float = 180, headers: dict | None = None) -> Path:
    """Download ``url`` to ``path`` unless it is already there.

    The file appears under its final name only once complete (size checked against
    Content-Length), so an interrupted run never leaves a truncated file behind. Server errors
    and timeouts are retried with exponential backoff; 4xx answers are not.
    """
    path = Path(path)
    with _locks[str(path)]:
        if path.exists() and path.stat().st_size > 0:
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{path.name}.{os.getpid()}.part")
        for attempt in range(tries):
            try:
                with (session or requests).get(url, stream=True, timeout=timeout, headers=headers) as r:
                    r.raise_for_status()
                    expected = int(r.headers.get("Content-Length") or 0)
                    encoded = r.headers.get("Content-Encoding")
                    with open(part, "wb") as f:
                        for block in r.iter_content(1 << 20):
                            f.write(block)
                if expected and not encoded and part.stat().st_size != expected:
                    raise OSError(f"truncated download: {part.stat().st_size} of {expected} bytes")
                os.replace(part, path)
                return path
            except (requests.RequestException, OSError) as exc:
                part.unlink(missing_ok=True)
                response = getattr(exc, "response", None)
                permanent = response is not None and 400 <= response.status_code < 500 \
                    and response.status_code not in (408, 429)
                if permanent or attempt == tries - 1:
                    raise
                log.info("download failed (%s), retrying", type(exc).__name__)
                time.sleep(2 ** attempt + random.random())
    return path


def write_netcdf(ds, path, complevel: int = 4) -> Path:
    """Write a compressed NetCDF file atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    encoding = {v: {"zlib": True, "complevel": complevel} for v in ds.data_vars
                if np.issubdtype(ds[v].dtype, np.number)}
    ds.to_netcdf(tmp, encoding=encoding, engine="netcdf4")
    os.replace(tmp, path)
    return path


def _mat_columns(df: pd.DataFrame) -> dict:
    out = {}
    for column in df.columns:
        name = re.sub(r"[^a-zA-Z0-9_]", "_", str(column).strip())
        if not name or not name[0].isalpha():
            name = f"var_{name}"
        values = df[column]
        out[name] = values.to_numpy(dtype=object if not pd.api.types.is_numeric_dtype(values) else None)
    return out


def csv_to_mat(csv_path, mat_path) -> Path:
    """Save each column of a CSV file as a MATLAB variable."""
    from scipy.io import savemat
    savemat(mat_path, _mat_columns(pd.read_csv(csv_path)))
    return Path(mat_path)


def write_table(df: pd.DataFrame, path, mat: bool = False) -> Path:
    """Write ``df`` to CSV atomically and, with ``mat=True``, to a .mat file next to it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)
    if mat:
        csv_to_mat(path, path.with_suffix(".mat"))
    return path
