# Derived from pyrometeopy's fire_plumes.py (https://github.com/firelab/pyrometeopy),
# Copyright (c) 2020 Ryan N. Leach, MIT License. Compiled version by Jared Goldman, 2026; see NOTICE.md.
"""Faster drop-in for fire_plumes.pft: same algorithm, same results, ~compiled inner loops.

Profiling fire_plumes.pft on global ERA5 soundings showed ~95% of its time in
_free_convection_level, and ~83% in one function: formulas.temperature_c_from_theta_e_saturated_
and_pressure, a 40+-step bisection that _min_temperature_diff_to_max_cloud_top_temperature calls
for every sounding level, for every heating (beta) step, inside the bisection on beta. This module
compiles exactly those hot pieces with numba and leaves everything else as the original code:

- _t_from_theta_e_sat, _theta_q_to_p_t: the same bisections (find_root's brackets, EPS, MAX_IT and
  update rules), formula for formula, so they return the same floats; a None/exception in the
  original is NaN here (NaN input goes to the original function).
- _min_diff: the same level scan as _min_temperature_diff_to_max_cloud_top_temperature. The
  environment's virtual temperature does not depend on beta, so it is computed once per sounding
  with the original formulas.virtual_temperature_c (sounding temperatures are float32, and numpy
  scalar arithmetic keeps parts of that formula in float32 -- computing it with the original
  function keeps those roundings identical).
- pft and _free_convection_level are copies of the originals that call the compiled pieces;
  _entrained_mixed_layer, the wind/RH layer means and _pft_formula are the originals.

If numba is unavailable, pft falls back to fire_plumes.pft. Keep this in sync with fire_plumes.py
when the algorithm there changes; tests/test_plumes.py compares the two.
"""
import itertools
import math

import numpy as np

from . import fire_plumes as fp
from . import formulas as wxf

try:
    from numba import njit
except ImportError:  # pragma: no cover
    njit = None

_R, _CP, _EPS = wxf.R, wxf.cp, wxf.epsilon
_FIND_ROOT_MAX_IT = 50
_FIND_ROOT_EPS = 1.0e-10


if njit is not None:

    @njit(cache=True)
    def _theta_kelvin(p, t_c):
        return (t_c + 273.15) * (1000.0 / p) ** (_R / _CP)

    @njit(cache=True)
    def _temperature_c_from_theta(theta, p):
        return theta * (p / 1000.0) ** (_R / _CP) - 273.15

    @njit(cache=True)
    def _vapor_pressure(t_c):
        return 6.1037 * math.exp(17.641 * t_c / (t_c + 243.27))

    @njit(cache=True)
    def _theta_e_sat(p, t_c):
        # formulas.theta_e_saturated_kelvin; t_c is always within [-80, 50] here, so the latent
        # heat polynomial's [-100, 60] validity check never triggers
        lc = (2500.8 - 2.36 * t_c + 0.0016 * t_c * t_c - 0.00006 * t_c * t_c * t_c) * 1000.0
        theta = _theta_kelvin(p, t_c)
        qs = _vapor_pressure(t_c) / p * _EPS
        return theta * (1.0 + lc * qs / (_CP * (t_c + 273.15)))

    @njit(cache=True)
    def _t_from_theta_e_sat(p, theta_e):
        """formulas.temperature_c_from_theta_e_saturated_and_pressure (find_root on [-80, 50])."""
        low, high = -80.0, 50.0
        f_low = _theta_e_sat(p, low) - theta_e
        f_high = _theta_e_sat(p, high) - theta_e
        if f_high * f_low > 0.0:
            return np.nan
        mid = (high - low) / 2.0 + low
        f_mid = _theta_e_sat(p, mid) - theta_e
        for _ in range(_FIND_ROOT_MAX_IT):
            if f_mid * f_low > 0.0:
                low = mid
                f_low = f_mid
            else:
                high = mid
            if abs(high - low) < _FIND_ROOT_EPS:
                break
            mid = (high - low) / 2.0 + low
            f_mid = _theta_e_sat(p, mid) - theta_e
        return mid

    @njit(cache=True)
    def _theta_q_diff(theta, q, p):
        """fire_plumes._theta_q_to_p_t's diff(p); NaN where the original raises (log of a
        non-positive vapor pressure, or a=1 in the dew point formula)."""
        vp = q * p / _EPS
        if not vp > 0.0:
            return np.nan
        a = math.log(vp / 6.1037) / 17.641
        if a == 1.0:
            return np.nan
        return _temperature_c_from_theta(theta, p) - a * 243.27 / (1.0 - a)

    @njit(cache=True)
    def _theta_q_to_p_t_nb(theta, q):
        """fire_plumes._theta_q_to_p_t: find_root(diff, 1080, 100), i.e. bisection on [100, 1080]."""
        low, high = 100.0, 1080.0
        f_low = _theta_q_diff(theta, q, low)
        f_high = _theta_q_diff(theta, q, high)
        if math.isnan(f_low) or math.isnan(f_high) or f_high * f_low > 0.0:
            return np.nan, np.nan
        mid = (high - low) / 2.0 + low
        f_mid = _theta_q_diff(theta, q, mid)
        if math.isnan(f_mid):
            return np.nan, np.nan
        for _ in range(_FIND_ROOT_MAX_IT):
            if f_mid * f_low > 0.0:
                low = mid
                f_low = f_mid
            else:
                high = mid
            if abs(high - low) < _FIND_ROOT_EPS:
                break
            mid = (high - low) / 2.0 + low
            f_mid = _theta_q_diff(theta, q, mid)
            if math.isnan(f_mid):
                return np.nan, np.nan
        return mid, _temperature_c_from_theta(theta, mid)

    @njit(cache=True)
    def _virtual_temperature_c(t_c, dp_c, p):
        vp = _vapor_pressure(dp_c)
        rv = _EPS * vp / (p - vp)
        vt_k = _theta_kelvin(p, t_c) * (1.0 + rv / _EPS) / (1.0 + rv)
        return _temperature_c_from_theta(vt_k, p)

    @njit(cache=True)
    def _min_diff(ps, env_vts, starting_pressure, theta_e, max_plume_top_t):
        """fire_plumes._min_temperature_diff_to_max_cloud_top_temperature over the sounding's
        complete (no-missing-value) levels, with their environment virtual temperatures
        precomputed. Returns (difference, found); found is False where the original returns None.
        They are separate because the difference can really be NaN: a level with slightly negative
        relative humidity (ERA5 has some) has a NaN dew point, and the original's bisection goes on
        through it instead of giving up."""
        n_taken = 0
        min_diff = 1000.0
        for j in range(ps.shape[0]):
            p = ps[j]
            if not p <= starting_pressure:
                continue
            pcl_t = _t_from_theta_e_sat(p, theta_e)
            if math.isnan(pcl_t):
                continue
            if not (pcl_t >= max_plume_top_t or n_taken < 2):
                break
            d = _virtual_temperature_c(pcl_t, pcl_t, p) - env_vts[j]
            if n_taken == 0 or d < min_diff:   # min(): first item, then strictly smaller ones
                min_diff = d
            n_taken += 1
        return min_diff, n_taken > 0 and min_diff != 1000.0


def _none_if_nan(x):
    return None if math.isnan(x) else x


def _theta_q_to_p_t(theta, q):
    if math.isnan(theta) or math.isnan(q):  # NaN means "failed" in the compiled version
        return fp._theta_q_to_p_t(theta, q)
    p, t = _theta_q_to_p_t_nb(float(theta), float(q))
    if math.isnan(p):
        return (None, None)
    return (p, t)


def _complete_levels(sounding):
    """Pressures and environment virtual temperatures of the levels with pressure, temperature
    and dew point all present -- the rows _min_temperature_diff_to_max_cloud_top_temperature uses."""
    pr = sounding.profile
    rows = [(p, t, dp) for p, t, dp in zip(pr.pressure, pr.temp, pr.dewpoint)
            if p is not None and t is not None and dp is not None]
    ps = np.array([r[0] for r in rows], dtype=np.float64)
    env_vts = np.array([wxf.virtual_temperature_c(t, dp, p) for p, t, dp in rows], dtype=np.float64)
    return ps, env_vts


def _plume_top_pressure(ps, p_fc, t_fc, sp_theta_e, MAX_PLUME_TOP_T):
    """fire_plumes._plume_top_pressure with the compiled theta_e inversion."""
    levels_above = (
        (p, _none_if_nan(_t_from_theta_e_sat(float(p), float(sp_theta_e))))
        for p in ps if p is not None and p < p_fc
    )
    rows = itertools.chain([(p_fc, t_fc)], levels_above)
    rows = ((p, t) for p, t in rows if t is not None)

    rows0, rows1 = itertools.tee(rows)
    try:
        next(rows1)
    except StopIteration:
        return None

    for (p0, t0), (p1, t1) in zip(rows0, rows1):
        if t0 >= MAX_PLUME_TOP_T and t1 < MAX_PLUME_TOP_T:
            return np.interp(MAX_PLUME_TOP_T, (t1, t0), (p1, p0))

    return None


def _free_convection_level(sounding, moisture_ratio, theta_ml, q_ml, fire_elevation, MAX_PLUME_TOP_T):
    """fire_plumes._free_convection_level with the compiled pieces (see the module docstring)."""
    SP_BETA_MAX = 0.25
    DELTA_BETA = 0.01

    lv_ps, lv_env_vts = _complete_levels(sounding)
    max_t = float(MAX_PLUME_TOP_T)

    def min_diff(p, theta_e):
        diff, found = _min_diff(lv_ps, lv_env_vts, float(p), float(theta_e), max_t)
        return diff if found else None

    def apply_beta(beta):
        theta_sp = (1.0 + beta) * theta_ml
        q_sp_val = q_ml + beta / moisture_ratio / 1000.0 * theta_ml

        return (theta_sp, q_sp_val)

    low_beta = float('nan')
    high_beta = float('nan')
    beta = 0.0
    while beta <= SP_BETA_MAX:

        th_sp, q_sp = apply_beta(beta)

        p, t = _theta_q_to_p_t(th_sp, q_sp)

        sp_theta_e = wxf.theta_e_kelvin(t, t, p)
        if sp_theta_e is None:
            beta += DELTA_BETA
            continue

        md = min_diff(p, sp_theta_e)
        meets_theta_e_requirements = md is not None and md >= fp.TEMPERATURE_BUFFER

        if not meets_theta_e_requirements and math.isnan(high_beta):
            low_beta = beta
        elif meets_theta_e_requirements and math.isnan(high_beta):
            high_beta = beta
            break

        beta += DELTA_BETA

    if math.isnan(high_beta) or math.isnan(low_beta):
        return (None, None, None, None, None)

    def find_my_root(b):
        th_sp, q_sp = apply_beta(b)
        p, t = _theta_q_to_p_t(th_sp, q_sp)

        sp_theta_e = wxf.theta_e_kelvin(t, t, p)
        if sp_theta_e is None:
            return None

        md = min_diff(p, sp_theta_e)

        if md is None:
            return None
        return md - fp.TEMPERATURE_BUFFER

    beta = wxf.find_root(find_my_root, low_beta, high_beta)
    if beta is None:
        return (None, None, None, None, None)
    assert low_beta <= beta and beta <= high_beta

    theta_fc, q_sp = apply_beta(beta)

    d_theta_fc = theta_fc - theta_ml
    p_fc, t_fc = _theta_q_to_p_t(theta_fc, q_sp)
    if p_fc is None:
        return (None, None, None, None, None)

    if fire_elevation is None:
        elevation = sounding.profile.elevation
    else:
        elevation = fire_elevation

    ps = sounding.profile.pressure
    zs = sounding.profile.hgt

    z_fc_asl = fp._interp_height_at_pressure(ps, zs, p_fc)
    if z_fc_asl is None:
        return (None, None, None, None, None)
    z_fc = z_fc_asl - elevation

    z_plume_top = None
    sp_theta_e = wxf.theta_e_kelvin(t_fc, t_fc, p_fc)
    if sp_theta_e is not None:
        p_top = _plume_top_pressure(ps, p_fc, t_fc, sp_theta_e, MAX_PLUME_TOP_T)
        if p_top is not None:
            z_top_asl = fp._interp_height_at_pressure(ps, zs, p_top)
            if z_top_asl is not None:
                z_plume_top = z_top_asl - elevation

    return (z_fc, p_fc, theta_fc, d_theta_fc, z_plume_top)


def pft(sounding, moisture_ratio, fire_elevation=None, MAX_PLUME_TOP_T=-20.0):
    """fire_plumes.pft (same arguments and return value; see its docstring), faster."""
    if njit is None:
        return fp.pft(sounding, moisture_ratio, fire_elevation, MAX_PLUME_TOP_T)

    theta_ml, q_ml, p_sfc = fp._entrained_mixed_layer(sounding, fire_elevation)

    if theta_ml is None:
        return None

    z_fc, p_fc, theta_fc, d_theta_fc, z_plume_top = _free_convection_level(
        sounding, moisture_ratio, theta_ml, q_ml, fire_elevation, MAX_PLUME_TOP_T
    )

    if z_fc is None:
        return None

    mean_wind_mps = fp._entrained_layer_mean_wind_speed(z_fc, sounding, fire_elevation)

    if mean_wind_mps is None:
        return None

    pft_val, density = fp._pft_formula(z_fc, p_fc, mean_wind_mps, d_theta_fc, theta_fc, p_sfc)

    mean_wind_fc_to_top = None
    mean_rh_fc_to_top = None
    if z_plume_top is not None:
        if fire_elevation is None:
            elevation = sounding.profile.elevation
        else:
            elevation = fire_elevation
        z_fc_asl = z_fc + elevation
        mean_wind_fc_to_top = fp._entrained_layer_mean_wind_speed(
            z_plume_top - z_fc, sounding, fire_elevation=z_fc_asl
        )
        mean_rh_fc_to_top = fp._entrained_layer_mean_relative_humidity(
            z_plume_top - z_fc, sounding, fire_elevation=z_fc_asl
        )

    return (pft_val, z_fc, mean_wind_mps, d_theta_fc, density, mean_wind_fc_to_top,
            mean_rh_fc_to_top)
