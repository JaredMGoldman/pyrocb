"""The ERA5 run and the reading of its output, with synthetic days in place of downloads."""
import numpy as np
import pandas as pd
import xarray as xr
from conftest import atmosphere

import pyrocb
from pyrocb import era5
from pyrocb.analysis import climate


def fake_day(day, *args, **kwargs):
    ds = atmosphere(seed=pd.Timestamp(day).dayofyear if hasattr(day, "dayofyear") else 0)
    return ds.assign_coords(time=pd.Timestamp(day) + pd.to_timedelta([18, 21], "h"))


def fake_grid(*args, **kwargs):
    template = atmosphere().t[0, 0].drop_vars(["time", "level"])
    land = np.array([[True, True], [True, False], [True, True]])
    return xr.Dataset({"lsm": template * 0 + land, "elevation_mean": template * 0 + 700.0,
                       "elevation_max": template * 0 + 1500.0, "land": template.copy(data=land)})


def test_run_writes_resumes_and_reads_back(tmp_path, monkeypatch):
    loads = []
    monkeypatch.setattr(era5, "load_day", lambda day, *a, **k: loads.append(day) or fake_day(day))
    monkeypatch.setattr(era5, "static_grid", fake_grid)
    days = pd.date_range("2024-07-01", periods=3)
    assert era5.run(days, tmp_path, index=("pft", "hdw"), hours=(18, 21), workers=2) == []
    assert (tmp_path / "2024" / "era5_pft_2024-07-02.nc").exists()
    assert (tmp_path / "hdw" / "2024" / "era5_hdw_2024-07-02.nc").exists()

    with xr.open_dataset(era5.output_path(tmp_path, days[1])) as ds:
        direct = pyrocb.pft_grid(fake_day(days[1]), 700.0, mask=fake_grid().land.values, workers=1)
        np.testing.assert_allclose(ds.pft.values, direct.pft.values, rtol=1e-6)
        assert ds.land.values.tolist() == [[1, 1], [1, 0], [1, 1]]

    era5.run(days, tmp_path, index=("pft", "hdw"), hours=(18, 21), workers=1)
    assert len(loads) == 3, "finished days must not be loaded again"

    daily = climate.daily_fields(tmp_path, years=range(2024, 2025), workers=1)
    assert daily.sizes["time"] == 3 and set(daily.data_vars) == {"log_pft", "log_hdw"}
    assert np.isnan(daily.log_pft.values[:, 1, 1]).all()
