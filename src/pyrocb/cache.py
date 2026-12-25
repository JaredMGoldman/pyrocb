"""An on-disk store of soundings with a spatial index.

A day of model data over a continent is millions of soundings, while a list of fires needs a
few hundred of them. :class:`SoundingCache` keeps them in SQLite with an R-tree, so "every
sounding near this fire" is an indexed lookup and many processes can read at once.
"""
from __future__ import annotations

import io
import os
import pickle
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from .parallel import bounded_map
from .plumes import iter_soundings
from .soundings import Columns, to_columns

__all__ = ["SoundingCache"]


class _SoundingUnpickler(pickle.Unpickler):
    """Only rebuilds soundings. Pickle can otherwise run code hidden in a file someone sent you."""

    _BUFKIT = {"Profile", "Surface", "Sounding"}
    _NUMPY = {"dtype", "ndarray", "scalar", "_reconstruct", "_frombuffer"}

    def find_class(self, module, name):
        if name in self._BUFKIT and module.endswith("pyrometeopy.bufkit"):
            # also accepts caches written before pyrometeopy was bundled with pyrocb
            from ._vendor.pyrometeopy import bufkit
            return getattr(bufkit, name)
        if name in self._NUMPY and module.split(".")[0] == "numpy":
            return super().find_class(module, name)
        if (module, name) == ("_codecs", "encode"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"sounding cache contains an unexpected object: {module}.{name}")


def _loads(blob):
    return _SoundingUnpickler(io.BytesIO(blob)).load()


def _pickle_soundings(task):
    """Pickling happens in the workers; doing it in the parent was the slowest step."""
    columns, source = task
    return [(float(columns.lat[i]), float(columns.lon[i]),
             pickle.dumps((sounding, ((float(columns.lat[i]), float(columns.lon[i])), columns.time[j], source)),
                          protocol=pickle.HIGHEST_PROTOCOL))
            for i, j, sounding in iter_soundings(columns)]


class SoundingCache:
    """SQLite file of soundings, indexed by position.

    >>> cache = SoundingCache("day.db")
    >>> cache.add(dataset, source="GFS")
    >>> records = cache.query(bbox=(-121, 39, -120, 40))

    Records are ``(sounding, ((lat, lon), time, source))``.
    """

    def __init__(self, path, *, create: bool = True):
        self.path = Path(path)
        if not self.path.exists():
            if not create:
                raise FileNotFoundError(self.path)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as con:
                con.execute("PRAGMA journal_mode=WAL")
                con.execute("CREATE TABLE IF NOT EXISTS soundings (id INTEGER PRIMARY KEY, payload BLOB)")
                con.execute("CREATE VIRTUAL TABLE IF NOT EXISTS soundings_rtree "
                            "USING rtree(id, min_lat, max_lat, min_lon, max_lon)")
            con.close()

    def _connect(self):
        return sqlite3.connect(self.path, timeout=60)

    def __len__(self):
        con = self._connect()
        try:
            return con.execute("SELECT COUNT(*) FROM soundings").fetchone()[0]
        finally:
            con.close()

    def add(self, data, source: str = "", *, workers=None, points_per_task: int = 500, pool=None,
            progress: bool = False) -> int:
        """Store every profile of a pressure-level dataset (or :class:`Columns`); returns how many."""
        columns = data if isinstance(data, Columns) else to_columns(data)
        starts = range(0, len(columns), points_per_task)
        tasks = ((columns.select(slice(s, s + points_per_task)), source) for s in starts)
        added = 0
        for rows in bounded_map(_pickle_soundings, tasks, workers=workers, pool=pool, total=len(starts),
                                progress="soundings" if progress else None):
            self._insert(rows)
            added += len(rows)
        return added

    def _insert(self, rows):
        if not rows:
            return
        con = self._connect()
        try:
            with con:
                con.execute("PRAGMA synchronous=OFF")
                con.execute("BEGIN IMMEDIATE")
                first = (con.execute("SELECT MAX(id) FROM soundings").fetchone()[0] or 0) + 1
                con.executemany("INSERT INTO soundings VALUES (?, ?)",
                                ((first + k, blob) for k, (_, _, blob) in enumerate(rows)))
                con.executemany("INSERT INTO soundings_rtree VALUES (?, ?, ?, ?, ?)",
                                ((first + k, lat, lat, lon, lon) for k, (lat, lon, _) in enumerate(rows)))
        finally:
            con.close()

    def iter_records(self, bbox=None, start=None, end=None):
        """Yield records, optionally inside ``bbox = (west, south, east, north)`` and with
        ``start <= valid time < end``."""
        lo, hi = (None if t is None else _utc64(t) for t in (start, end))
        con = self._connect()
        try:
            if bbox is None:
                rows = con.execute("SELECT payload FROM soundings")
            else:
                west, south, east, north = bbox
                rows = con.execute(
                    "SELECT s.payload FROM soundings s JOIN soundings_rtree r ON s.id = r.id "
                    "WHERE r.min_lat <= ? AND r.max_lat >= ? AND r.min_lon <= ? AND r.max_lon >= ?",
                    (north, south, east, west))
            for (blob,) in rows:
                record = _loads(blob)
                if lo is not None or hi is not None:
                    t = _utc64(record[1][1])
                    if (lo is not None and t < lo) or (hi is not None and t >= hi):
                        continue
                yield record
        finally:
            con.close()

    def query(self, bbox=None, start=None, end=None) -> list:
        """:meth:`iter_records` as a list."""
        return list(self.iter_records(bbox, start, end))

    def query_radius(self, lat: float, lon: float, radius_km: float, **time_range) -> list:
        """Records in the box that encloses a circle around a point."""
        dlat = radius_km / 111.0
        dlon = radius_km / (111.0 * np.cos(np.radians(lat)))
        return self.query((lon - dlon, lat - dlat, lon + dlon, lat + dlat), **time_range)

    @property
    def is_indexed(self) -> bool:
        """False for old cache files written without the spatial index."""
        con = self._connect()
        try:
            if not con.execute("SELECT 1 FROM sqlite_master WHERE name = 'soundings_rtree'").fetchone():
                return False
            n = con.execute("SELECT COUNT(*) FROM soundings").fetchone()[0]
            return con.execute("SELECT COUNT(*) FROM soundings_rtree").fetchone()[0] >= n
        finally:
            con.close()

    def build_index(self, chunk: int = 50_000) -> int:
        """Add the spatial index to an old cache file; returns the number of rows indexed."""
        con = self._connect()
        try:
            con.execute("CREATE VIRTUAL TABLE IF NOT EXISTS soundings_rtree "
                        "USING rtree(id, min_lat, max_lat, min_lon, max_lon)")
            rows, done = con.execute("SELECT id, payload FROM soundings"), 0
            while batch := rows.fetchmany(chunk):
                entries = []
                for row_id, blob in batch:
                    (lat, lon), _, _ = _loads(blob)[1]
                    entries.append((row_id, lat, lat, lon, lon))
                con.executemany("INSERT OR IGNORE INTO soundings_rtree VALUES (?, ?, ?, ?, ?)", entries)
                done += len(entries)
            con.commit()
            return done
        finally:
            con.close()

    def delete(self) -> None:
        """Remove the cache file and SQLite's side files."""
        for suffix in ("", "-wal", "-shm"):
            Path(f"{self.path}{suffix}").unlink(missing_ok=True)

    def __fspath__(self):
        return os.fspath(self.path)


def _utc64(t) -> np.datetime64:
    t = pd.Timestamp(t)
    return (t.tz_convert("UTC").tz_localize(None) if t.tzinfo else t).to_datetime64()
