import subprocess
import sys

import numpy as np
import pytest

import pyrocb
from pyrocb.elevation import ElevationGrid


def test_every_public_name_loads():
    pytest.importorskip("matplotlib")
    for name in pyrocb.__all__:
        assert getattr(pyrocb, name) is not None


def test_import_is_light():
    code = "import sys, pyrocb; pyrocb.list_clients(); sys.exit(any(m in sys.modules for m in ('metpy', 'numba')))"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_command_line_help():
    out = subprocess.run([sys.executable, "-m", "pyrocb", "--help"], capture_output=True, text=True)
    assert out.returncode == 0 and "fire-pft" in out.stdout


def test_missing_credential_names_the_place_to_get_one(monkeypatch, tmp_path):
    from pyrocb import config
    monkeypatch.setenv("PYROCB_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("FIRMS_MAP_KEY", raising=False)
    with pytest.raises(config.CredentialError, match="firms.modaps"):
        config.get_credential("FIRMS_MAP_KEY")


def test_elevation_from_tiles_equals_direct_lookup(tmp_path, monkeypatch):
    netCDF4 = pytest.importorskip("netCDF4")
    lat, lon = np.arange(30, 45, 1 / 120), np.arange(-125, -105, 1 / 120)
    z = np.random.default_rng(0).integers(0, 3000, (len(lat), len(lon))).astype("f4")
    with netCDF4.Dataset(tmp_path / "e.nc", "w") as nc:
        for name, values in (("lat", lat), ("lon", lon)):
            nc.createDimension(name, len(values))
            nc.createVariable(name, "f8", (name,))[:] = values
        nc.createVariable("z", "f4", ("lat", "lon"))[:] = z
    rng = np.random.default_rng(1)
    la, lo = rng.uniform(30.1, 44.9, 500), rng.uniform(-124.9, -105.1, 500)
    whole = ElevationGrid(lat, lon, z)
    tiles = ElevationGrid.open(tmp_path / "e.nc")
    np.testing.assert_array_equal(tiles(la, lo), whole(la, lo))
    with pytest.raises(ValueError, match="outside"):
        tiles(0.0, 0.0)
    monkeypatch.setenv("PYROCB_ELEVATION_FILE", str(tmp_path / "e.nc"))
    assert pyrocb.get_elevation(la[0], lo[0]) == whole(la[0], lo[0])


def test_points_beyond_the_elevation_grid(tmp_path):
    from pyrocb.elevation import ElevationGrid
    grid = ElevationGrid([40.0, 41.0], [-121.0, -120.0], np.array([[1.0, 2.0], [3.0, 4.0]]))
    with pytest.raises(ValueError, match="1 point"):
        grid([40.0, 50.0], [-121.0, -121.0])
    assert np.array_equal(grid([40.0, 50.0], [-121.0, -121.0], outside=np.nan), [1.0, np.nan], equal_nan=True)
