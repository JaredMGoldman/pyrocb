import numpy as np
import pytest
from conftest import atmosphere

import pyrocb


def test_fast_engine_equals_reference():
    ds = atmosphere(times=3, seed=1)
    fast = pyrocb.pft_grid(ds, elevation=800.0, workers=1)
    slow = pyrocb.pft_grid(ds, elevation=800.0, workers=1, engine="reference")
    assert np.isfinite(fast.pft).mean() > 0.5
    for name in fast.data_vars:
        np.testing.assert_array_equal(fast[name].values, slow[name].values, err_msg=name)


def test_fast_engine_equals_reference_with_negative_humidity():
    """Reanalyses contain slightly negative humidity, which has no dew point."""
    ds = atmosphere(times=1, seed=2)
    ds["r"][0, 12:16] = -0.4
    a, b = (pyrocb.pft_grid(ds, elevation=500.0, workers=1, engine=e) for e in ("fast", "reference"))
    np.testing.assert_array_equal(a.pft.values, b.pft.values)


def test_parallel_result_does_not_depend_on_workers(grid):
    one = pyrocb.pft_grid(grid, elevation=600.0, workers=1)
    two = pyrocb.pft_grid(grid, elevation=600.0, workers=2, points_per_task=2)
    assert one.identical(two)


def test_result_satisfies_the_pft_formula(grid):
    p = pyrocb.pft_grid(grid, elevation=0.0, workers=1).isel(time=0, plume_temp=0)
    # Tory & Kepert (2021): PFT is proportional to z_fc^2 U dtheta_fc
    ratio = p.pft / (p.z_fc ** 2 * p.mean_wind_mps * p.d_theta_fc * p.density)
    assert float(ratio.std() / ratio.mean()) < 0.02


def test_mask_and_elevation(grid):
    mask = np.array([[True, False], [False, True], [True, True]])
    out = pyrocb.pft_grid(grid, elevation=600.0, mask=mask, workers=1)
    assert np.isnan(out.pft.values[..., ~mask]).all()
    higher = pyrocb.pft_grid(grid, elevation=1800.0, workers=1)
    assert float(higher.pft.mean()) < float(pyrocb.pft_grid(grid, elevation=0.0, workers=1).pft.mean())


def test_hdw_scales_with_wind_and_falls_with_humidity(grid):
    base = pyrocb.hdw_grid(grid, elevation=200.0, workers=1).hdw
    windy = pyrocb.hdw_grid(grid.assign(u=2 * grid.u, v=2 * grid.v), elevation=200.0, workers=1).hdw
    moist = pyrocb.hdw_grid(grid.assign(r=grid.r + 30), elevation=200.0, workers=1).hdw
    np.testing.assert_allclose(windy, 2 * base, rtol=1e-5)
    assert (moist < base).all()


def test_missing_variable_is_reported(grid):
    with pytest.raises(ValueError, match="gh"):
        pyrocb.pft_grid(grid.drop_vars("gh"), elevation=0.0)
