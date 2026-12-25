# Vendored: pyrometeopy

- Upstream: https://github.com/firelab/pyrometeopy, commit `e19732e` (17 July 2021)
- Author: Ryan N. Leach
- License: MIT, Copyright (c) 2020 Ryan N. Leach. See `LICENSE` in this folder.

This is a **modified and shortened** copy. For the full package, including the Bufkit reader, blow-up analysis, DCAPE and
GOES tools, use upstream. The PFT and HDW algorithms here are Ryan Leach's implementation; that includes cutting
the profile at a given fire elevation. The changes below were made for pyrocb by Jared Goldman and are not endorsed by the
upstream author. Please report problems with this copy to pyrocb.

## Changes that can alter results

In `fire_plumes.py`:

- **Mixed layer.** Upstream returns no PFT when none of the averaged layers (at least 50 hPa deep) brackets the point where
  the layer top meets the condensation level. This is common with coarse model levels over high ground. The copy
  then interpolates between the surface parcel and the shallowest averaged layer. It therefore gives a PFT for some
  profiles where upstream gives none.
- **Plume top.** The temperature the plume must reach is an argument, `MAX_PLUME_TOP_T`. Upstream fixes it at -20 °C, which is still
  the default of this function; `pyrocb.pft` uses -40 °C.
- **Failures.** Cases that crashed or could loop forever upstream now count as "no result" for that step: no root
  found, no parcel temperature, or a layer that holds a single level.

## Changes that do not

- `fire_plumes.py`: `pft()` returns the factors of the formula along with the PFT, plus mean wind and humidity between the free
  convection level and the plume top. Added `solve_z_fc_from_pft()`.
- `fire_plumes_fast.py`: new file, derived from `fire_plumes.py`. Its inner loops are compiled with numba. It returns the
  same floating-point values as the modified `fire_plumes.py`, also where humidity is missing or negative
  (`tests/test_plumes.py`).
- Imports are relative, and `__main__` demo blocks are removed.
- Code that pyrocb does not use is left out. The functions that remain are otherwise as described here.

| File | Kept | Left out |
|---|---|---|
| `bufkit.py` | `Sounding`, `Profile`, `Surface` | reading Bufkit files |
| `fire_environment.py` | `hdw` | `dcape` and its helpers |
| `fire_plumes.py` | `pft` and its helpers | parcel ascent and blow-up analysis |
| `formulas.py` | what the above need | other conversions |
| `satellite.py` | - | everything (GOES fire data) |

Upstream's README, style files and test data are also left out.

Use `pyrocb.pft` / `pyrocb.hdw` rather than importing from here.
