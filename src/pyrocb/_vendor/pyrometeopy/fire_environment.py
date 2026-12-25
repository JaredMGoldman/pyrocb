# Part of pyrometeopy (https://github.com/firelab/pyrometeopy), Copyright (c) 2020 Ryan N. Leach, MIT License.
# Modified for pyrocb: only the HDW index is kept; see NOTICE.md.
"""Analysis of Bufkit soundings in the context of the wildfire environment.

This module is concerned with aspects of the environment that are not
directly related to the fire plume or the atmosphere's interactions 
with it. These are parameters that may influence the fire at the 
surface independent of the plume.

HDW is the hot-dry-wind index.

References:

Severe Prediction Center website, https://www.spc.noaa.gov/exper/soundings/help/params2.html. 
    Accessed May 26th, 2021.

Srock AF, Charney JJ, Potter BE, Goodrick SL. The Hot-Dry-Windy Index: A New Fire Weather Index. 
    Atmosphere. 2018; 9(7):279. https://doi.org/10.3390/atmos9070279
"""

from itertools import takewhile

from . import formulas as wxf


def hdw(sounding, elevation=None):
    """Calculate the Hot-Dry-Windy index for a sounding."""
    
    bottom = sounding.profile.elevation
    if elevation is not None and elevation > bottom:
        bottom = elevation
    top = bottom + 500.0
    
    # Find the station pressure for the surface adjusted temperature and dew point.
    bottom_p = sounding.surface.pres
    i = 0
    while bottom_p is None or sounding.profile.hgt[i] < bottom:
        bottom_p = sounding.profile.pressure[i]
        i += 1
    
    vals = zip(
        sounding.profile.hgt, sounding.profile.temp, sounding.profile.dewpoint,
        sounding.profile.windSpd, sounding.profile.pressure
    )

    vals = filter(lambda x_: x_[0] >= bottom, vals)
    vals = tuple(takewhile(lambda x: x[0] <= top, vals))
    
    # Filter out None values
    vpds = (
        (x[1], x[2], x[4])
        for x in vals
        if x[1] is not None and x[2] is not None and x[4] is not None
    )
    # Convert to potential temperature and specific humidity for reducing to the surface.
    vpds = ((wxf.theta_kelvin(x[2], x[0]), wxf.specific_humidity(x[1], x[2])) for x in vpds)
    # Finish surface adjustment.
    vpds = (
        (
            wxf.temperature_c_from_theta(x[0], bottom_p),
            wxf.dew_point_from_p_and_specific_humidity(bottom_p, x[1])
        ) for x in vpds
    )
    
    vpds = ((wxf.vapor_pressure_liquid_water(x[0]) - \
            wxf.vapor_pressure_liquid_water(x[1])) for x in vpds)
    max_vpd = max(vpds)
    
    max_wspd = max(x[3] for x in vals if x[3] is not None)
    max_wspd = wxf.knots_to_mps(max_wspd)
    
    return max_vpd * max_wspd
