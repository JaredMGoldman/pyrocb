"""PFT and HDW of one profile, and how they respond to the height of the ground."""
import numpy as np

import pyrocb

pressure = np.array([1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150.])
height = np.array([110, 790, 1520, 3140, 4400, 5860, 7560, 9650, 10920, 12370, 14180.])
temperature = np.array([36, 30, 23.5, 8.5, -0.5, -11, -24, -41, -51, -58, -62.])
dewpoint = np.array([6, 4, 2, -4, -9, -24, -38, -55, -65, -72, -78.])
u = np.array([3, 4, 5, 7, 9, 12, 16, 22, 25, 24, 18.])
v = np.zeros_like(u)

# PFT needs a finely resolved profile: with only these 11 levels it would jump whenever the ground passes one of them
z = np.arange(height[0], height[-1], 100.0)
pressure = np.exp(np.interp(z, height, np.log(pressure)))
temperature, dewpoint, u, v = (np.interp(z, height, x) for x in (temperature, dewpoint, u, v))
height = z

for elevation in (200, 1000, 1800):
    r = pyrocb.pft(pressure=pressure, temperature=temperature, dewpoint=dewpoint, u=u, v=v, height=height,
                   elevation=elevation)
    h = pyrocb.hdw(pressure, temperature, dewpoint, u, v, height, elevation)
    print(f"ground at {elevation:4d} m: PFT {r.pft:6.0f} GW, free convection at {r.z_fc:5.0f} m, HDW {h:4.0f} hPa m/s")
