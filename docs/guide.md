# Guide

## How PFT is computed

For each profile the code looks for the lowest heating at which a plume, diluted by the surrounding air, becomes freely
convective and rises past the *plume-top temperature*. The height at which this happens is `z_fc`. With the mean wind
and the temperature excess below it, this gives

> PFT ∝ z_fc² · U · Δθ_fc · ρ

- **Plume-top temperature.** -40 °C (default, first) stands for a glaciated pyroCb; -20 °C is easier to reach.
- **Moisture ratio.** Kelvin of heating per g/kg of moisture from the fire, 10 by default.
- **No result.** Where no realistic heating gives free convection, PFT is NaN. This is not the same as missing data.
- **PFT is a total power.** Satellites see only the radiated part (FRP), so FRP below PFT does not rule out a pyroCb.

### Surface elevation matters

Pressure-level data continue below the ground, so the profile is cut at the surface height. PFT is sensitive to it: on one
day of fires, going from a 30 to a 60 arc-second elevation grid changed PFT by 3 % in the median and by more than
26 % for one fire in ten. Lookups therefore use 30 arc-seconds. `Fire(elevation=...)` or the `elevation` argument override it.

### Vertical resolution matters too

With few levels, PFT jumps when the ground passes a pressure level. For one test profile with 11 levels, moving the ground
from 750 to 900 m changed PFT from 148 to 428 GW; with a level every 100 m it changed from 192 to 187. Use all the levels a
data set has (25 to 50 hPa apart in GFS and ERA5), and do not compare absolute PFT between data sets with very different
levels.

### Fires

`fire_pft` takes every sounding within 0.3° of the fire's outline and computes PFT for each with the fire's own elevation.
It averages PFT, wind, Δθ and density, then solves the formula for `z_fc`, so the reported values agree with one another.
A sounding without a PFT is left out of the average.

## The fire day

A fire day runs from 06 to 06 UTC, so that a North American afternoon and evening are not split. `fetch_day` fills it
with the most recent model run available for each hour, and falls back to the run before it if one is missing.

## Parallel runs

- `workers` sets the number of processes, with `PYROCB_MAX_WORKERS` as the default. Results do not depend on it.
- `bounded_map` hands out work only as results return, so memory stays flat for any number of tasks.
- `run_days` downloads the next days while the current one is computed, and retries failed days at the end.
- On macOS and Windows, and in any script that uses more than one process, put the calls under
  `if __name__ == "__main__":`.
- Set `OMP_NUM_THREADS=1` on shared machines. Otherwise each process may start one thread per core.
- A global ERA5 day needs about 6 GB of memory for each day loaded ahead (`prefetch`), and 7 GB of temporary disk.
- Large GRIB files (3 km RRFS) are decoded by several processes; a file that took 16 minutes
  with one process took under 2 with 40.

## Data sources

`pyrocb.list_clients()` lists them. There are three kinds:

| Kind | Call | Returns |
|---|---|---|
| model | `fetch(time, lead_hours, bbox, coarsen)` | pressure-level dataset for `pft_grid` |
| area | `fetch(polygon, start, end)` | time series or fields for an area |
| detections | `fetch_day(day, fires)` | table of satellite values per fire |

To add a model, subclass `pyrocb.clients.base.ModelClient` and write `raw_file(time, lead_hours)`, which returns the path of
a GRIB file. An instance can be passed anywhere a client name is accepted.

### What has been checked

| Checked with real downloads | Written, but not yet run in this version |
|---|---|
| gfs, gfs_historical, fnl, nam, rrfs (13 km), rrfs_local, hrrr, goes_cloud, efire, gridmet, rave, firesmoke (from files on disk), ecoregions, ERA5, incident feeds | ecmwf (server unavailable), esi (server not responding), cems_fire, firms, viirs, modis, land_cover, landfire, rrfs 3 km prototype, hrrr outside the US |

## Analysis

`pyrocb.analysis` works on any daily gridded index, not only PFT. Points to know:

- **Seasonal z-scores** compare a day with all days within 15 calendar days, in all years.
- **`EventStudy`** asks where an event day ranks among ordinary days *at the same cell and time of year*. An AUC of 0.5 means
  no skill. Intervals resample whole fires, because pyroCbs from one fire are not independent.
- **`EventStudy.shuffled`** moves events to random days. The result should be close to 0.5. By default these days stay
  clear of real events.
- **`fdr_mask`** controls the false discovery rate over a map (Benjamini-Hochberg).
- **p-values** of correlations use the effective sample size of autocorrelated series (Bretherton et al. 1999).

The pyroCb inventory of Peterson et al. (2025) is not included. Download it from the journal and pass it to `read_events`.
