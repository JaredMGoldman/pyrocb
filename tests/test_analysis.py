import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pyrocb.analysis import analogues, eof, frp, growth, stats, validation


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def summer(years):
    return pd.DatetimeIndex(np.concatenate([pd.date_range(f"{y}-06-01", f"{y}-08-31") for y in years]))


def test_season_day_ignores_leap_days():
    days = pd.DatetimeIndex(["2023-01-01", "2024-02-29", "2024-03-01", "2023-03-01", "2024-12-31"])
    assert stats.season_day(days).tolist() == [1, 59, 60, 60, 365]


def test_season_zscore_matches_a_plain_loop(rng):
    dates = summer(range(2000, 2004))
    x = rng.normal(size=(len(dates), 2, 1))
    x[5] = np.nan
    z = stats.season_zscore(xr.DataArray(x, dims=("time", "latitude", "longitude"), coords={"time": dates}))
    day = stats.season_day(dates)
    for k in (0, 40, 200, len(dates) - 1):
        near = x[stats.days_apart(day, day[k]) <= 15, 0, 0]
        near = near[np.isfinite(near)]
        sd = [near.std(ddof=d) for d in (0, 1)]
        assert min(abs(float(z.values[k, 0, 0]) - (x[k, 0, 0] - near.mean()) / s) for s in sd) < 1e-5


def test_fdr_mask_is_benjamini_hochberg():
    p = np.array([0.001, 0.02, 0.03, 0.5, np.nan])  # limits at q = 0.1: 0.025, 0.05, 0.075, 0.1
    assert stats.fdr_mask(p, 0.10).tolist() == [True, True, True, False, False]


def test_effective_n_shrinks_with_autocorrelation(rng):
    noise = rng.normal(size=(2, 400))
    red = pd.DataFrame(noise.T).ewm(alpha=0.2).mean().T.values
    assert stats.effective_n(*red) < 0.6 * stats.effective_n(*noise)


def test_mann_kendall_finds_a_trend(rng):
    years = np.arange(40)
    data = np.stack([0.1 * years + rng.normal(0, 0.3, 40), rng.normal(0, 0.3, 40)], axis=1)
    out = stats.mann_kendall(xr.DataArray(data, dims=("year", "x"), coords={"year": years}))
    assert abs(float(out.slope[0]) - 0.1) < 0.02 and float(out.p[0]) < 1e-6 < 0.01 < float(out.p[1])


def test_eof_recovers_a_planted_pattern(rng):
    lat, lon = np.linspace(20, 70, 11), np.linspace(-160, -60, 21)
    pattern = np.outer(np.sin(np.linspace(0, np.pi, 11)), np.cos(np.linspace(0, 3, 21)))
    pc = rng.normal(size=60)
    maps = pc[:, None, None] * pattern + rng.normal(0, 0.05, (60, 11, 21))
    out = eof.eof(xr.DataArray(maps, dims=("year", "latitude", "longitude"),
                               coords={"year": np.arange(60), "latitude": lat, "longitude": lon}), 2)
    assert float(out.variance_fraction[0]) > 0.9
    series = next(v for v in out.data_vars.values() if v.dims in (("mode", "year"), ("year", "mode"))).isel(mode=0)
    assert abs(np.corrcoef(series, pc)[0, 1]) > 0.99


def test_event_study_separates_a_real_signal_from_noise(rng):
    dates = summer(range(2010, 2018))
    risk = rng.normal(size=(len(dates), 3, 3))
    rows = []
    for k in range(60):
        day, r, c = rng.integers(len(dates)), rng.integers(3), rng.integers(3)
        risk[day, r, c] += 2.5
        rows.append((dates[day], r, c, k))
    events = pd.DataFrame(rows, columns=["fire_day", "row", "col", "cluster"])
    noise = rng.normal(size=risk.shape)
    study = validation.EventStudy(events, dates)
    table = study.auc({"signal": risk, "noise": noise})
    assert table.auc["signal"] > 0.9 and table.ci_low["noise"] < 0.5 < table.ci_high["noise"]
    null = [study.shuffled(k).auc({"signal": risk}).auc.iloc[0] for k in range(5)]
    assert abs(np.mean(null) - 0.5) < 0.06


def test_event_study_without_events_says_so():
    events = pd.DataFrame({"fire_day": [pd.Timestamp("1990-07-01")], "row": 0, "col": 0, "cluster": "a"})
    dates = summer([2010])
    with pytest.raises(ValueError, match="no event"):
        validation.EventStudy(events, dates).auc({"x": np.zeros((len(dates), 1, 1))})


def test_flow_analogues_find_the_planted_day(rng):
    dates = summer(range(2000, 2010))
    lat, lon = np.arange(30, 61, 2.0), np.arange(-140, -89, 2.0)
    z = rng.normal(size=(len(dates), len(lat), len(lon)))
    z[300] = z[30] + rng.normal(0, 0.05, z[30].shape)
    heights = xr.DataArray(z, dims=("time", "latitude", "longitude"),
                           coords={"time": dates, "latitude": lat, "longitude": lon})
    found = analogues.FlowAnalogues(heights, n=5, window=60).find(dates[30], 46, -116)
    assert found.date.iloc[0] == dates[300] and found.correlation.iloc[0] > 0.99
    assert (found.date.dt.year != dates[30].year).all()


def test_frp_tables_with_and_without_time_zone_can_be_joined():
    import pyrocb
    fire = pyrocb.Fire.from_point("A", 40, -120, elevation=0.0)
    t = pd.date_range("2024-07-01 18:01", periods=6, freq="10min", tz="UTC")
    hits = pd.DataFrame({"latitude": 40.0, "longitude": -120.0, "time": t, "frp": 10.0})
    mine = frp.sum_by_fire(hits, [fire], zeros=True)
    assert mine.frp.sum() == 60
    hourly = pd.DataFrame({"fire_name": "A", "fire_idx": fire.id, "time": [pd.Timestamp("2024-07-01 18:00")], "frp": 7.0})
    assert len(frp.match_hourly(mine, hourly)) == 6


def test_growth_model_beats_persistence_when_weather_drives_growth(rng):
    parts = []
    for k in range(25):
        days = 8
        heat = rng.normal(size=days)
        level = np.exp(4 + np.cumsum(0.7 * heat))
        hour = np.tile(np.arange(24), days)
        parts.append(pd.DataFrame({
            "fire_idx": str(k), "time": pd.date_range("2024-07-01", periods=24 * days, freq="h"),
            "rave_FRP_MEAN": np.repeat(level, 24) * np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None),
            "hrrr_t": np.repeat(heat, 24)}))
    samples, predictors = growth.growth_samples(pd.concat(parts))
    pytest.importorskip("sklearn")
    scores, predicted = growth.cross_validate(samples, predictors)
    assert scores.rmse["model"] < 0.85 * scores.rmse["persistence"]
    assert len(predicted) == len(samples)
