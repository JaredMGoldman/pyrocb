"""The dashboard with every download replaced by made-up data."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from conftest import atmosphere

import pyrocb
from pyrocb import dashboard

pytest.importorskip("folium")
RUN = pd.Timestamp("2024-07-01 18:00")


class Model:
    name = "made_up"
    calls = 0

    def available(self, time, lead):
        return time <= RUN

    def fetch_many(self, runs, bbox, coarsen=1, workers=None):
        Model.calls += 1
        return atmosphere(times=len(runs), lat=(40, 41, 42, 43), lon=(-123, -122, -121, -120))


class Rave:
    def fetch_days(self, days, fires):
        times = pd.date_range(RUN - pd.Timedelta("48h"), RUN, freq="h")
        return pd.DataFrame([{"fire_name": f.name, "fire_idx": f.id, "time": t, "latitude": 41.0, "longitude": -121.0,
                              "FRP_MEAN": 0.0 if f.name == "Cold" else 50.0} for f in fires[:2] for t in times])


class Smoke:
    def fetch(self, day):
        time = pd.date_range(day + pd.Timedelta("6h"), periods=55, freq="h")
        return xr.Dataset({"FRP": (("time", "cell"), np.full((55, 1), 10.0 + day.day))}, {"time": time})

    def at_points(self, ds, lat, lon):
        return ds.isel(cell=xr.DataArray(np.zeros(len(lat), int), dims="point"))


@pytest.fixture
def world(monkeypatch):
    clients = {"rave": Rave(), "firesmoke": Smoke()}
    monkeypatch.setattr(dashboard, "open_client", clients.__getitem__)
    monkeypatch.setattr("pyrocb.elevation.get_elevation",
                        lambda lat, lon, outside=None: np.where(np.asarray(lon) < -122.5, -10.0, 900.0))
    Model.calls = 0
    return clients


@pytest.fixture
def fires():
    return [pyrocb.Fire.from_point("Hot <1>", 41, -121, id="7", elevation=900.0, status="Active", area_km2=12.0),
            pyrocb.Fire.from_point("Cold", 42, -121, id="8", elevation=900.0)]


def test_dashboard_end_to_end(world, fires, tmp_path):
    def make():
        return dashboard.make_dashboard(tmp_path / "out", client=Model(), run=RUN, hours=6, step=3, bbox=None, fires=fires,
                                        grid_coarsen=1, publish_to=tmp_path / "web", workers=1)
    page = make()
    text = page.read_text()
    assert page.parent.name == "2024070118"
    assert "Hot &lt;1&gt;" in text and "Hot <1>" not in text and "Cold" not in text
    assert "12 km²" in text
    assert (tmp_path / "web" / "latest.html").read_bytes() == (tmp_path / "web" / page.name).read_bytes()

    predicted = pd.read_csv(page.parent / "frp_predicted.csv", parse_dates=["time"])
    assert predicted.time.iloc[0] == RUN
    # forecasts issued on 30 June and 1 July: 40 and 11 MW
    assert predicted.frp.iloc[0] == pytest.approx(50 * 11 / 40)
    with xr.open_dataset(page.parent / "pft_grid.nc") as ds:
        assert ds.pft.sel(longitude=-123).isnull().all() and ds.pft.sel(longitude=-121).notnull().any()

    make()
    assert Model.calls == 1  # the second time everything comes from the files


def test_map_is_made_without_frp(world, fires, tmp_path, caplog):
    def down(*args):
        raise OSError("server down")
    world["rave"].fetch_days = down
    page = dashboard.make_dashboard(tmp_path, client=Model(), run=RUN, hours=3, step=3, bbox=None, fires=fires, grid=False,
                                    workers=1)
    assert "Cold" in page.read_text() and "server down" in caplog.text


def test_latest_run_steps_back():
    assert dashboard.latest_run(Model(), 6, now="2024-07-02 07:00") == RUN
    with pytest.raises(RuntimeError, match="no made_up run"):
        dashboard.latest_run(Model(), now="2024-07-20")


def test_publish_to_a_server(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(dashboard.subprocess, "run", lambda command, check: calls.append(command))
    dashboard.publish(tmp_path / "a.html", "me@host:/web/", ("a.html", "latest.html"))
    assert [c[-1] for c in calls] == ["me@host:/web/a.html", "me@host:/web/latest.html"]


def test_a_day_without_fires(world, tmp_path):
    options = dict(client=Model(), run=RUN, hours=3, step=3, bbox=None, fires=[], workers=1)
    dashboard.make_dashboard(tmp_path / "a", grid=False, **options)
    assert Model.calls == 0  # nothing to compute, so nothing is downloaded
    page = dashboard.make_dashboard(tmp_path / "b", grid_coarsen=1, **options)
    assert "pcb-time" in page.read_text()


def test_no_burning_fires(world, fires, tmp_path):
    page = dashboard.make_dashboard(tmp_path, client=Model(), run=RUN, hours=3, step=3, bbox=None, fires=fires[1:],
                                    grid=False, workers=1)
    assert "Cold" not in page.read_text()
