import numpy as np
import pandas as pd
import pytest
import xarray as xr

LEVELS = np.array([1000, 950, 900, 850, 800, 750, 700, 650, 600, 550, 500, 450, 400, 350, 300, 250, 200, 150, 100.])


def atmosphere(times=2, lat=(40, 41, 42), lon=(-121, -120), seed=0):
    """A dry, deep summer boundary layer that differs a little from place to place."""
    rng = np.random.default_rng(seed)
    shape = (times, len(LEVELS), len(lat), len(lon))
    z = (44331 * (1 - (LEVELS / 1013.25) ** 0.1903))[None, :, None, None]
    surface = 306 + rng.uniform(-3, 3, (times, 1, len(lat), len(lon)))
    t = np.where(z < 3500, surface - 0.0095 * z, surface - 33.25 - 0.0062 * (z - 3500))
    t = np.maximum(t, 215.0)
    r = np.clip(np.where(z < 3500, 18 + 0.012 * z, 60 - 0.004 * (z - 3500)) + rng.uniform(-3, 3, shape), 5, 95)
    dims = ("time", "level", "latitude", "longitude")
    u = 4 + 0.0015 * z + rng.uniform(-1, 1, shape)
    return xr.Dataset({"t": (dims, t), "r": (dims, r), "u": (dims, u), "v": (dims, 0.3 * u),
                       "gh": (dims, np.broadcast_to(z, shape).copy())},
                      {"time": pd.date_range("2024-07-01 18:00", periods=times, freq="3h"), "level": LEVELS,
                       "latitude": list(map(float, lat)), "longitude": list(map(float, lon))})


@pytest.fixture
def grid():
    return atmosphere()


@pytest.fixture(autouse=True)
def private_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("PYROCB_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("PYROCB_ELEVATION_FILE", raising=False)
