import numpy as np
import pandas as pd
import pytest
import shapely

import pyrocb


@pytest.fixture
def fires():
    return [pyrocb.Fire.from_point("A", 41, -121, elevation=900.0), pyrocb.Fire.from_point("B", 42, -120, elevation=1200.0),
            pyrocb.Fire.from_point("far away", 10, 10, elevation=0.0)]


def test_fire_pft_from_dataset_and_cache_agree(grid, fires, tmp_path):
    direct = pyrocb.fire_pft(grid, fires, workers=1)
    cache = pyrocb.SoundingCache(tmp_path / "c.db")
    cache.add(grid, source="test", workers=1)
    before = pyrocb.fire_pft(cache, fires, workers=1)
    cache.build_index()
    after = pyrocb.fire_pft(cache, fires, workers=2)
    assert set(direct.fire_name) == {"A", "B"}
    for other in (before, after):
        pd.testing.assert_frame_equal(direct.reset_index(drop=True), other.reset_index(drop=True))


def test_one_sounding_gives_the_grid_value(grid, fires):
    table = pyrocb.fire_pft(grid, fires[:1], workers=1)
    cell = pyrocb.pft_grid(grid, elevation=900.0, workers=1).sel(latitude=41, longitude=-121)
    np.testing.assert_allclose(np.sort(table.pft), np.sort(cell.pft.values.ravel()), rtol=1e-6)


def test_time_window(grid, fires):
    table = pyrocb.fire_pft(grid, fires, start="2024-07-01 20:00", end="2024-07-02", workers=1)
    assert table.time.unique().tolist() == [pd.Timestamp("2024-07-01 21:00")]


def test_manifest_round_trip(fires, tmp_path):
    pyrocb.write_manifest(fires, tmp_path / "m.csv")
    back = pyrocb.read_manifest(tmp_path / "m.csv")
    assert [f.name for f in back] == [f.name for f in fires]
    assert all(a.geometry.symmetric_difference(b.geometry).area < 1e-6 for a, b in zip(fires, back))


def test_ngfs_day():
    start, end = pyrocb.ngfs_day("2024-07-01")
    assert (start, end - start <= pd.Timedelta("24h")) == (pd.Timestamp("2024-07-01 06:00"), True)


def test_reports_that_were_never_closed_expire():
    from pyrocb.incidents import _burning_on
    query = _burning_on("2024-07-25")
    assert "FireDiscoveryDateTime > timestamp '2024-05-26" in query and "ContainmentDateTime IS NOT NULL" in query


def test_match_points_equals_checking_every_point():
    from pyrocb.clients.base import match_points
    rng = np.random.default_rng(3)
    lat, lon = rng.uniform(38, 44, 20000), rng.uniform(-124, -118, 20000)
    lat[::500] = np.nan
    fires = [pyrocb.Fire.from_point(str(k), a, o, radius_km=r)
             for k, (a, o, r) in enumerate([(40.0, -120.0, 5), (40.05, -120.02, 30), (43.99, -118.01, 20), (10, 10, 9)])]
    found = {fire.id: index.tolist() for fire, index in match_points(fires, lat, lon)}
    expected = {f.id: np.flatnonzero(shapely.contains_xy(f.geometry, lon, lat)).tolist() for f in fires}
    assert found == {k: v for k, v in expected.items() if v}


def test_soundings_over_the_sea_can_be_left_out(grid, monkeypatch):
    fire = pyrocb.Fire.from_point("Coast", 41, -120.5, elevation=900.0)
    monkeypatch.setattr("pyrocb.elevation.get_elevation",
                        lambda lat, lon, outside=None: np.where(np.asarray(lon) < -120.5, -50.0, 200.0))
    options = dict(workers=1, padding=0.6)
    land = pyrocb.fire_pft(grid, [fire], land_only=True, **options)
    expected = pyrocb.fire_pft(grid.sel(longitude=[-120.0]), [fire], **options)
    pd.testing.assert_frame_equal(land, expected)
    assert not np.allclose(land.pft, pyrocb.fire_pft(grid, [fire], **options).pft)
