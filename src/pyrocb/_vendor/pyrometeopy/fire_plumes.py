# Part of pyrometeopy (https://github.com/firelab/pyrometeopy), Copyright (c) 2020 Ryan N. Leach, MIT License.
# Modified for pyrocb by Jared Goldman, 2026, and cut down to the PFT calculation; see NOTICE.md.
"""Analysis of Bufkit soundings in the context of wildfire plumes.

This module deals with measures of wildfire plume-atmospheric stability. In other words, it deals
with the degree to which the atmosphere promotes or inhibits the growth for wildfire plumes.

References:

Tory K. J., & Kepert J. D. (2021). Pyrocumulonimbus Firepower Threshold: Assessing the Atmospheric
    Potential for pyroCb, Weather and Forecasting, 36(2), 439-456. Retrieved Jun 2, 2021, 
    from https://journals.ametsoc.org/view/journals/wefo/36/2/WAF-D-20-0027.1.xml

Tory K. J., Thurston W. & Kepert J. D. (2018). Thermodynamics of Pyrocumulus: A Conceptual 
    Study, Monthly Weather Review, 146(8), 2579-2598. Retrieved Jun 2, 2021, from 
    https://journals.ametsoc.org/view/journals/mwre/146/8/mwr-d-17-0377.1.xml

Leach R. N. & Gibson C. V. (2021). Assessing Atmospheric Stability and the Potential for 
    Pyro-Convection and Wildfire Blow Ups. Manuscript submitted for publication.
"""

import math

from . import formulas as wxf

import itertools
import numpy as np

# MAX_PLUME_TOP_T = -20.0

PFT_CONST = 397.3   # Constant component of equation 25 from table 2 in Tory & Kepert, 2021.


def pft(sounding, moisture_ratio, fire_elevation=None, MAX_PLUME_TOP_T = -20.0):
    """Calculate the Pyrocumulonimbus Fire-power Threshold (PFT)

    Reference Tory & Kepert, 2021.

    Arguments:
    sounding is the sounding we want to do the analysis for.
    moisture_ratio how much fire moisture to add, which depends on the
        heating. A value of 10.0 means add 1 g/kg of moisture for every
        10K of heating.
    fire_elevation is the elevation the fire is burning at. This will
        treated as the surface of the sounding.


    Returns None if the sounding doesn't support free convection, otherwise a tuple of
    (pft_val, z_fc, mean_wind_mps, d_theta_fc, density, mean_wind_fc_to_top,
    mean_rh_fc_to_top): the PFT in gigawatts, the free convection level in meters, the
    entrained-layer mean wind speed in m/s, the free-convection potential temperature excess
    in K, and the air density in kg/m^3 at the free convection level -- the four multiplicative
    factors that make up the PFT formula, exposed so downstream aggregation can stay
    self-consistent with the reported PFT (see solve_z_fc_from_pft) -- plus mean_wind_fc_to_top
    and mean_rh_fc_to_top: the mean wind speed in m/s and mean relative humidity in percent in
    the layer between z_fc and the height where the plume's saturated adiabat (extended above
    the free convection level) reaches MAX_PLUME_TOP_T. Neither of those last two is one of the
    PFT formula's factors, just supplementary diagnostics of the entrained layer just above
    z_fc; both are None if that height couldn't be determined.
    """
    theta_ml, q_ml, p_sfc = _entrained_mixed_layer(sounding, fire_elevation)

    if theta_ml is None:
        return None

    z_fc, p_fc, theta_fc, d_theta_fc, z_plume_top = _free_convection_level(
        sounding, moisture_ratio, theta_ml, q_ml, fire_elevation, MAX_PLUME_TOP_T
    )

    if z_fc is None:
        return None

    mean_wind_mps = _entrained_layer_mean_wind_speed(z_fc, sounding, fire_elevation)

    if mean_wind_mps is None:
        return None

    pft_val, density = _pft_formula(z_fc, p_fc, mean_wind_mps, d_theta_fc, theta_fc, p_sfc)

    mean_wind_fc_to_top = None
    mean_rh_fc_to_top = None
    if z_plume_top is not None:
        if fire_elevation is None:
            elevation = sounding.profile.elevation
        else:
            elevation = fire_elevation
        # _entrained_layer_mean_wind_speed (and, the same way, _entrained_layer_mean_relative_
        # humidity) always integrates from its "fire_elevation" argument (ASL) up to
        # "fire_elevation" + its first argument (AGL height above that). Passing z_fc's own ASL
        # height as "fire_elevation" and the AGL *delta* to the plume top (z_plume_top - z_fc,
        # NOT z_plume_top itself, which the function would otherwise re-add elevation to and
        # place too high) turns that same machinery into the average over [z_fc, z_plume_top]
        # with no changes to either function itself.
        z_fc_asl = z_fc + elevation
        mean_wind_fc_to_top = _entrained_layer_mean_wind_speed(
            z_plume_top - z_fc, sounding, fire_elevation=z_fc_asl
        )
        mean_rh_fc_to_top = _entrained_layer_mean_relative_humidity(
            z_plume_top - z_fc, sounding, fire_elevation=z_fc_asl
        )

    return (pft_val, z_fc, mean_wind_mps, d_theta_fc, density, mean_wind_fc_to_top,
            mean_rh_fc_to_top)


def _entrained_mixed_layer(sounding, fire_elevation):
    
    if fire_elevation is None:
        elevation = sounding.profile.elevation
    else:
        elevation = fire_elevation
    
    ps = sounding.profile.pressure
    zs = sounding.profile.hgt
    ts = sounding.profile.temp
    dps = sounding.profile.dewpoint
    
    # Check if the first two levels are the same, and skip one if they are
    if len(zs) >= 2 and zs[0] == zs[1]:
        ps = ps[1:]
        zs = zs[1:]
        ts = ts[1:]
        dps = dps[1:]
    
    # Trim out everything below the fire elevation
    if fire_elevation is not None:
        trim_idx = 0
        for i, z in enumerate(zs):
            if z >= fire_elevation:
                trim_idx = i
                break
        ps = ps[trim_idx:]
        zs = zs[trim_idx:]
        ts = ts[trim_idx:]
        dps = dps[trim_idx:]
    
    try:
        p_sfc = next(p for p in ps if p is not None)
    except StopIteration:
        return (None, None, None)
    
    max_p = p_sfc - 50.0                                                                    # Used to enforce at least a 50 hPa mixed layer is used.

    data_rows = list(zip(ps, zs, ts, dps))
    data_rows = [row for row in data_rows if all(x is not None for x in row)]
    if not data_rows:
        return (None, None, None)

    theta_rows = [(p, z - elevation, wxf.theta_kelvin(p, t), wxf.specific_humidity(dp, p))
                  for p, z, t, dp in data_rows]

    sum_theta = 0.0
    sum_q = 0.0
    avg_vals = []
    for row0, row1 in zip(theta_rows, theta_rows[1:]):
        p0, h0, theta0, q0 = row0
        p1, h1, theta1, q1 = row1

        dh = h1 - h0
        assert dh > 0.0

        sum_theta += (theta0 * h0 + theta1 * h1) * dh
        sum_q += (q0 * h0 + q1 * h1) * dh

        h_sq = h1 * h1
        avg_vals.append((p1, h1, sum_theta / h_sq, sum_q / h_sq))
                                                                                            # Ensure we get to the top of that minimum mixed layer.
    avg_vals = [vals for vals in avg_vals if vals[0] < max_p]

    def convert_to_lcl_pressure(row):
        p, h, avg_theta, avg_q = row

        t = wxf.temperature_c_from_theta(avg_theta, p_sfc)
        dp = wxf.dew_point_from_p_and_specific_humidity(p_sfc, avg_q)

        p_lcl, _ = wxf.press_and_temp_k_at_lcl(t, dp, p_sfc)
        if p_lcl is None:
            return None

        return (p, h, avg_theta, avg_q, p_lcl)

    avg_vals_lcl = [r for r in (convert_to_lcl_pressure(row) for row in avg_vals) if r is not None]

    for row0, row1 in zip(avg_vals_lcl, avg_vals_lcl[1:]):
        p0, h0, avg_theta0, avg_q0, p_lcl0 = row0
        p1, h1, avg_theta1, avg_q1, p_lcl1 = row1

        if p0 > p_lcl0 and p1 < p_lcl1:

            return (avg_theta0, avg_q0, p_sfc)

    # No transition found among the already-averaged, >=50hPa-deep candidates. This is
    # usually not "no mixed layer exists" -- it's a resolution artifact: standard
    # GFS/RRFS pressure levels near the surface are often spaced close to (or more than)
    # 50 hPa apart, so the very first candidate that satisfies the minimum-depth
    # requirement can already be past its own LCL, with no shallower candidate available
    # to have caught the crossing in between. This gets more common as fire_elevation
    # increases, since a higher starting point pushes into coarser parts of the standard
    # pressure-level grid -- verified empirically: across ~6000 real fire soundings, going
    # from fire_elevation=0 to real terrain elevation dropped the mixed-layer success rate
    # from 92% to 78%, concentrated almost entirely at elevations above 1000m.
    #
    # Falls back to checking the RAW (unmixed, single-level) surface parcel against the
    # shallowest averaged candidate: if the raw parcel is itself still uncrossed (its own
    # LCL sits above the surface) while the shallowest averaged candidate is already past
    # it, that's a genuine bracket the discrete-candidate loop above just can't see at its
    # own resolution, and linearly interpolating within it (same style as every other
    # bracket-refinement in this file) recovers a physically consistent theta_ml/q_ml
    # instead of giving up. If even the raw parcel is already past its own LCL, there's
    # truly no bracket to interpolate within (a genuinely saturated/foggy near-surface
    # layer) and this still correctly returns None rather than fabricating a value --
    # forcing a value in that distinct case was tried and found to make ~96% of soundings
    # crash downstream from thermodynamically extreme mixed-layer states.
    if not avg_vals_lcl:
        return (None, None, None)

    p_raw, _, t_raw, dp_raw = data_rows[0]
    theta_raw = wxf.theta_kelvin(p_raw, t_raw)
    q_raw = wxf.specific_humidity(dp_raw, p_raw)
    p_lcl_raw, _ = wxf.press_and_temp_k_at_lcl(t_raw, dp_raw, p_raw)

    if p_lcl_raw is None:
        return (None, None, None)

    p_mix, h_mix, theta_mix, q_mix, p_lcl_mix = avg_vals_lcl[0]

    f_raw = p_raw - p_lcl_raw
    f_mix = p_mix - p_lcl_mix

    if f_raw > 0.0 and f_mix <= 0.0:
        frac = (0.0 - f_raw) / (f_mix - f_raw)
        theta_ml = theta_raw + frac * (theta_mix - theta_raw)
        q_ml = q_raw + frac * (q_mix - q_raw)
        return (theta_ml, q_ml, p_sfc)

    return (None, None, None)


def _free_convection_level(sounding, moisture_ratio, theta_ml, q_ml, fire_elevation, MAX_PLUME_TOP_T):
    
    SP_BETA_MAX = 0.25
    DELTA_BETA = 0.01
    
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
            # Must still advance beta here -- otherwise apply_beta(beta) keeps producing the
            # exact same (unsolvable) th_sp/q_sp forever and this loop never terminates. This
            # was previously masked because _theta_q_to_p_t raised instead of returning None
            # on this path, which crashed the whole computation before this loop could ever
            # spin; now that it fails gracefully instead, this beta value must be skipped
            # the same way any other doesn't-meet-requirements beta would be.
            beta += DELTA_BETA
            continue

        meets_theta_e_requirements = _is_free_convecting(sounding, p, sp_theta_e, MAX_PLUME_TOP_T)
        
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

        min_diff = _min_temperature_diff_to_max_cloud_top_temperature(sounding, p, sp_theta_e, MAX_PLUME_TOP_T)

        if min_diff is None:
            return None
        return min_diff - TEMPERATURE_BUFFER

    beta = wxf.find_root(find_my_root, low_beta, high_beta)
    if beta is None:
        return (None, None, None, None, None)
    assert low_beta <= beta and beta <= high_beta

    theta_fc, q_sp = apply_beta(beta)

    d_theta_fc = theta_fc - theta_ml
    p_fc, t_fc = _theta_q_to_p_t(theta_fc, q_sp)
    if p_fc is None:
        # _theta_q_to_p_t can fail even at the converged beta (find_my_root's bisection
        # refines beta to a very fine tolerance, which can land right at a numerically
        # unstable edge case that coarser probes during the search didn't hit).
        return (None, None, None, None, None)

    if fire_elevation is None:
        elevation = sounding.profile.elevation
    else:
        elevation = fire_elevation

    ps = sounding.profile.pressure
    zs = sounding.profile.hgt

    z_fc_asl = _interp_height_at_pressure(ps, zs, p_fc)
    if z_fc_asl is None:
        return (None, None, None, None, None)
    z_fc = z_fc_asl - elevation

    # Extend the same saturated adiabat (theta_fc/q_sp, i.e. the plume's theta_e at the free
    # convection level) above z_fc to find where its own temperature reaches MAX_PLUME_TOP_T --
    # the plume-top height used by _min_temperature_diff_to_max_cloud_top_temperature's cutoff,
    # but not otherwise reported anywhere.
    z_plume_top = None
    sp_theta_e = wxf.theta_e_kelvin(t_fc, t_fc, p_fc)
    if sp_theta_e is not None:
        p_top = _plume_top_pressure(ps, p_fc, t_fc, sp_theta_e, MAX_PLUME_TOP_T)
        if p_top is not None:
            z_top_asl = _interp_height_at_pressure(ps, zs, p_top)
            if z_top_asl is not None:
                z_plume_top = z_top_asl - elevation

    return (z_fc, p_fc, theta_fc, d_theta_fc, z_plume_top)


def _plume_top_pressure(ps, p_fc, t_fc, sp_theta_e, MAX_PLUME_TOP_T):
    """Finds the pressure, above p_fc, where the plume's own saturated adiabat (fixed at
    sp_theta_e, the plume's theta_e at the free convection level) first drops to
    MAX_PLUME_TOP_T.

    Walks the sounding's actual levels from p_fc upward (the same discrete levels
    _min_temperature_diff_to_max_cloud_top_temperature evaluates pcl_t at) and linearly
    interpolates the crossing between the two bracketing levels, rather than root-finding
    across the whole profile: temperature_c_from_theta_e_saturated_and_pressure inverts over
    only -80C to 50C, and at a very low pressure near the top of a full-depth sounding (e.g. a
    GFS profile reaching 1 hPa), holding this plume's theta_e can require an unphysically
    colder temperature than -80C, so that inversion fails to bracket a root there. Every level
    walked here stays close to p_fc, where the inversion is well posed.

    Returns None if the plume's own adiabat never drops below MAX_PLUME_TOP_T within the
    sounding's profile.
    """
    levels_above = (
        (p, wxf.temperature_c_from_theta_e_saturated_and_pressure(p, sp_theta_e))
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


def _interp_height_at_pressure(ps, zs, p_target):
    """Interpolates the ASL height at p_target from a sounding's parallel pressure/height
    arrays. Mirrors the p_fc -> z_fc_asl interpolation _free_convection_level has always done,
    factored out so it can also locate the plume-top pressure's height. Returns None if
    p_target falls outside the profile's pressure range (no bracketing levels found)."""
    low_idx = 0
    high_idx = 0

    for p, z, i in zip(ps, zs, range(0, len(ps))):
        if p is not None and z is not None:
            if high_idx == 0 and p > p_target:
                low_idx = i
            elif p <= p_target:
                high_idx = i
                break
    if high_idx == 0:
        return None

    low_p = ps[low_idx]
    low_z = zs[low_idx]
    high_p = ps[high_idx]
    high_z = zs[high_idx]

    return (high_z - low_z) / (high_p - low_p) * (p_target - low_p) + low_z


def _theta_q_to_p_t(theta, q):

    def diff(p):
        t = wxf.temperature_c_from_theta(theta, p)
        dp = wxf.dew_point_from_p_and_specific_humidity(p, q)

        return t - dp

    # find_root raises (rather than returning None) when it can't bracket a root -- this
    # theta/q pair can come from the beta-heating sweep in _free_convection_level applied to
    # an already-interpolated mixed-layer state (see _entrained_mixed_layer's raw-surface-
    # parcel fallback), which occasionally lands somewhere thermodynamically extreme enough
    # that no pressure in [100, 1080] hPa reconciles it with a valid dewpoint. That's a real,
    # reachable case (confirmed: it crashed a production batch), not a hypothetical one, so
    # it's handled the same way every other failure mode in this file is: return None and let
    # the caller treat it as "couldn't compute for this beta/level", not an unhandled crash.
    try:
        p = wxf.find_root(diff, 1080, 100)
    except Exception:
        return (None, None)
    if p is None:
        return (None, None)

    t = wxf.temperature_c_from_theta(theta, p)

    return (p, t)


def _is_free_convecting(sounding, p, theta_e, MAX_PLUME_TOP_T):
    min_diff = _min_temperature_diff_to_max_cloud_top_temperature(sounding, p, theta_e, MAX_PLUME_TOP_T)
    
    if min_diff is None:
        return False
    return min_diff >= TEMPERATURE_BUFFER


TEMPERATURE_BUFFER = 0.5


def _min_temperature_diff_to_max_cloud_top_temperature(sounding, starting_pressure, theta_e, MAX_PLUME_TOP_T):
    # MAX_PLUME_TOP_T = -20.0
    
    pp = sounding.profile.pressure
    tp = sounding.profile.temp
    dpp = sounding.profile.dewpoint
    
    rows = zip(pp, tp, dpp)
    # Filter out rows with missing data
    rows = (row for row in rows if all(x is not None for x in row))
    # Skip levels below the starting pressure
    rows = (row for row in rows if row[0] <= starting_pressure)
    # Convert to temperature from potential temperature.
    rows = ((p, t, dp, wxf.temperature_c_from_theta_e_saturated_and_pressure(p, theta_e)) for \
            p, t, dp in rows)
    # Filter out rows that failed.
    rows = (row for row in rows if all(x is not None for x in row))
    # enumerate the rows so we can force a minimum amount.
    rows = enumerate(rows)
    # Select those that are warmer than the maximum required plume top temperature.
    rows = itertools.takewhile(lambda row: row[1][3] >= MAX_PLUME_TOP_T or row[0] < 2, rows)
    # unpack from the enumeration
    rows = (row[1] for row in rows)
    # Convert to virtual temperature.
    rows = ((wxf.virtual_temperature_c(t, dp, p), wxf.virtual_temperature_c(pcl_t, pcl_t, p)) \
            for p, t, dp, pcl_t in rows)
    # Map them to the temperature difference
    diffs = (pcl_vt - e_vt for e_vt, pcl_vt in rows)
    
    min_diff = min(diffs, default=1000.0)
    if min_diff == 1000.0:
        return None
    
    return min_diff


def _entrained_layer_mean_wind_speed(z_fc, sounding, fire_elevation):
    if fire_elevation is None:
        elevation = sounding.profile.elevation
    else:
        elevation = fire_elevation
    
    z_fc_asl = z_fc + elevation
    
    ps = sounding.profile.pressure
    zs = sounding.profile.hgt
    us = sounding.profile.uWind
    vs = sounding.profile.vWind
    
    # Trim out everything below the fire elevation
    if fire_elevation is not None:
        trim_idx = 0
        for i, z in enumerate(zs):
            if z >= fire_elevation:
                trim_idx = i
                break
        ps = ps[trim_idx:]
        zs = zs[trim_idx:]
        us = us[trim_idx:]
        vs = vs[trim_idx:]
    
    rows = zip(ps, zs, us, vs)
    # Filter out rows with missing data
    rows = (row for row in rows if all(x is not None for x in row))
    # Filter out rows below the z_fc
    rows = ((p, u, v) for p, z, u, v in rows if z <= z_fc_asl)
    
    rows0, rows1 = itertools.tee(rows)
    try:
        next(rows1)
    except StopIteration:
        return None
    
    layers = zip(rows0, rows1)
    sum_p = 0.0
    sum_u = 0.0
    sum_v = 0.0
    
    # integrate with the trapezoid rule
    for layer in layers:
        row0, row1 = layer
        p0, u0, v0 = row0
        p1, u1, v1 = row1

        dp = p1 - p0
        sum_u += (u0 * p0 + u1 * p1) * dp
        sum_v += (v0 * p0 + v1 * p1) * dp
        sum_p += (p0 + p1) * dp

    # sum_p is exactly 0.0 only if the layer above the "next(rows1)" check turned out to have
    # just that single row -- rows1 was immediately exhausted by consuming it, so zip(rows0,
    # rows1) paired nothing and the loop above never ran. That's a real case (a thin, e.g.
    # free-convection-to-plume-top, layer can easily straddle only one real sounding level), not
    # a data error, so it's treated the same as the empty-rows case above: no interpolation pair
    # means the layer's wind can't be computed.
    if sum_p == 0.0:
        return None

    avg_u = sum_u / sum_p
    avg_v = sum_v / sum_p

    avg_spd = math.sqrt(avg_u**2 + avg_v**2)

    return avg_spd


def _entrained_layer_mean_relative_humidity(z_fc, sounding, fire_elevation):
    """Same layer-averaging approach as _entrained_layer_mean_wind_speed (trapezoid-rule,
    pressure-weighted, from fire_elevation ASL up to fire_elevation + z_fc AGL), but for
    relative humidity computed at each level from that level's temperature and dewpoint via
    wxf.calc_rh, since the sounding profile itself only carries dewpoint, not RH directly."""
    if fire_elevation is None:
        elevation = sounding.profile.elevation
    else:
        elevation = fire_elevation

    z_fc_asl = z_fc + elevation

    ps = sounding.profile.pressure
    zs = sounding.profile.hgt
    ts = sounding.profile.temp
    dps = sounding.profile.dewpoint

    # Trim out everything below the fire elevation
    if fire_elevation is not None:
        trim_idx = 0
        for i, z in enumerate(zs):
            if z >= fire_elevation:
                trim_idx = i
                break
        ps = ps[trim_idx:]
        zs = zs[trim_idx:]
        ts = ts[trim_idx:]
        dps = dps[trim_idx:]

    rows = zip(ps, zs, ts, dps)
    # Filter out rows with missing data
    rows = (row for row in rows if all(x is not None for x in row))
    # Filter out rows below the z_fc, and convert to relative humidity
    rows = ((p, wxf.calc_rh(t, dp)) for p, z, t, dp in rows if z <= z_fc_asl)
    rows = (row for row in rows if row[1] is not None)

    rows0, rows1 = itertools.tee(rows)
    try:
        next(rows1)
    except StopIteration:
        return None

    layers = zip(rows0, rows1)
    sum_p = 0.0
    sum_rh = 0.0

    # integrate with the trapezoid rule
    for layer in layers:
        row0, row1 = layer
        p0, rh0 = row0
        p1, rh1 = row1

        d_p = p1 - p0
        sum_rh += (rh0 * p0 + rh1 * p1) * d_p
        sum_p += (p0 + p1) * d_p

    # See _entrained_layer_mean_wind_speed's own comment on this same check: a layer thin
    # enough to straddle only one real sounding level is a real case, not a data error.
    if sum_p == 0.0:
        return None

    return sum_rh / sum_p


def _pft_formula(z_fc_meters, p_fc, mean_wind_mps, d_theta_fc, theta_fc, p_sfc):

    z_fc_km = wxf.m_to_km(z_fc_meters)

                            # Equation 28
    p_c = p_sfc - (p_sfc - p_fc) / (1.0 + 0.32 * 0.4)

                            # Equation 26 (divide by 10 because pressure is in hPa)
    density = p_c / 10.0 / (wxf.R * theta_fc) * ((1000.0 / p_c)**(wxf.R / wxf.cp))

    pft_val = PFT_CONST * density * (z_fc_km**2) * mean_wind_mps * d_theta_fc

    return pft_val, density


def solve_z_fc_from_pft(pft_val, mean_wind_mps, d_theta_fc, density):
    """
    Inverts _pft_formula for z_fc given the other three multiplicative factors (mean_wind_mps,
    d_theta_fc, density), so that plugging the result back into _pft_formula reproduces
    pft_val exactly.

    Since PFT = PFT_CONST * density * z_fc_km**2 * mean_wind_mps * d_theta_fc, z_fc enters only
    as z_fc_km**2 -- a clean, always-invertible relationship for physically valid (positive)
    inputs. This exists for aggregating PFT across multiple soundings (e.g. spatially averaging
    pft/wind/d_theta_fc/density independently within a fire's footprint) while keeping the
    reported z_fc self-consistent with the reported pft and the other reported quantities,
    rather than averaging z_fc directly and risking a combination that doesn't correspond to any
    real or reconstructed atmospheric state.

    Returns z_fc in meters, or NaN if the inputs aren't physically valid (e.g. non-positive
    density/wind/d_theta_fc, which would make the formula non-invertible or the sign wrong).
    """
    if pft_val is None or not np.isfinite(pft_val) or pft_val < 0:
        return np.nan

    denom = PFT_CONST * density * mean_wind_mps * d_theta_fc
    if not np.isfinite(denom) or denom <= 0:
        return np.nan

    z_fc_km = np.sqrt(pft_val / denom)
    return z_fc_km * 1000.0
