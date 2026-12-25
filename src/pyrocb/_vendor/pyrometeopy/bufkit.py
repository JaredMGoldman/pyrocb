# Part of pyrometeopy (https://github.com/firelab/pyrometeopy), Copyright (c) 2020 Ryan N. Leach, MIT License.
# Modified for pyrocb: only the sounding types are kept; see NOTICE.md.
"""The sounding types of pyrometeopy's Bufkit reader."""

from collections import namedtuple




class Profile(
    namedtuple(
        'Profile',
        [
                                                      # Location Data
            'stid',                                   # station id, e.g. KMSO
            'stnm',                                   # station number, usually USAF id number
            'lat',                                    # Latitude
            'lon',                                    # Longitude
            'elevation',                              # Station elevation in meters

                                                      # Time Data
            'time',                                   # valid time of the sounding
            'leadTime',                               # lead time in hours from model initialization

                                                      # Indexes
            'show',                                   # Showalter index
            'li',                                     # Lifted Index
            'swet',                                   # SWEAT Index
            'kinx',                                   # K index
            'lcl',                                    # LCL in mb
            'pwat',                                   # precipitable water in inches
            'totl',                                   # Total Totals index
            'cape',                                   # CAPE J/Kg
            'lclt',                                   # Potential Temperature at LCL, kelvin
            'cin',                                    # CIN J/Kg
            'eql',                                    # Equilibrium level, mb
            'lfc',                                    # Level of free convection, mb
            'brch',                                   # Bulk Richardson Number

                                                      # Profiles
            'pressure',                               # Pressure in mb
            'temp',                                   # Temp in deg C
            'wbt',                                    # Wet bulb temp in deg C
            'dewpoint',                               # Dew point in deg C
            'thetaE',                                 # equivalent potential temp in K
            'windDir',                                # wind direction
            'windSpd',                                # wind speed in knots
            'uWind',                                  # west to east wind in m/s
            'vWind',                                  # south to north wind in m/s
            'omega',                                  # vertical velocity in Pa/sec
            'cloud',                                  # Cloud fraction in percent
            'hgt',                                    # Height in meters
        ]
    )
):
    """A profile from a Bufkit data file.

    This object is a single profile parsed from a Bufkit data file and
    it contains no surface data.
    """
    
    __slots__ = ()
    
    def __str__(self):
        return "%s valid = %s lead time = %3d" % \
            (self.stid, self.time.strftime("%m/%d/%Y %H%MZ"), self.leadTime)


class Surface(
    namedtuple(
        'Surface',
        [
            'station',       # 6 digit station number
            'time',          # valid time
            'pmsl',          # mean sea level pressure hPa
            'pres',          # station pressure hPa
            'skin_temp',     # skin temperature C
            'soil_temp1',    # layer 1 soil temperature(K)
            'soil_temp2',    # layer 2 soil temperature (k)
            'snow',          # 1-hour snowfall (kg/m^2)
            'soil_moist',    # percent soil moisture availability
            'precip',        # 1-hour total precipitation (mm)
            'conv_precip',   # 1 hour convective precipitation (mm)
            'lcld',          # low cloud coverage (%)
            'mcld',          # mid cloud coverage (%)
            'hcld',          # high cloud coverage (%)
            'snow_ratio',    # snow ratio from explicit cloud scheme (%)
            'uWind',         # 10 meter u-wind (m/s)
            'vWind',         # 10 meter v-wind (m/s)
            'runoff',        # 1-hour accumulated runoff (mm)
                             # 1-hour accumulated baseflow ground water runoff (mm)
            'baseflow',
            'temp',          # 2-meter temperature (C)
            'q_2',           # 2-meter specific humidity
            'snow_pres',     # True/False
            'fzra_pres',     # True/False
            'ip_pres',       # True/False
            'rain_pres',     # True/False
            'u_storm',       # U-component storm motion (m/s)
            'v_storm',       # V-component storm motion (m/s)
            'helicity',      # storm relative helicity (m^2/s^2)
            'evap',          # 1-hour surface evaporation
            'cloud_base_p',  # Cloud base pressure (hPa)
            'visibility',    # Visibility (km)
            'dewpoint',      # 2-meter dew point (C)
        ]
    )
):
    """A surface section from a Bufkit data file.

    This object is a single set of surface data parsed from a Bufkit
    data file and it contains no upper air data.
    """
    
    __slots__ = ()
    
    def __str__(self):
        return "%s valid = %s" % (self.station, self.time.strftime("%m/%d/%Y %H%MZ"))


class Sounding(namedtuple('Sounding', ['profile', 'surface'])):
    """A matching profile and surface data from a Bufkit data file.
    
    The profile and surface data should be for the same valid time from
    the same file.
    """
    __slots__ = ()
    
    def __str__(self):
        return "Sounding " + str(self.profile)
