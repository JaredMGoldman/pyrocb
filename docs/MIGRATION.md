# From the old scripts to the package

Up to version 0.1.0 this repository was a collection of scripts in `src/`. The committed ones remain in the git
history; many newer ones were never committed.

| Old | New |
|---|---|
| `analysis/daily_pft_processing/`, `analysis/pft_gen_parallel.py`, `analysis/mapping/pft_gen_parallel.py` | `pyrocb.fire_pft`, `fire_pft_batch`, `SoundingCache`, `pyrocb fire-pft` |
| ERA5 PFT/HDW batch runs | `pyrocb.era5.run`, `pyrocb era5` |
| `run_*.sh`, supervisors, watchdogs | `pyrocb.run_days`: retries, resumes, bounded memory |
| `analysis/mapping/active_incident_map*.py` | `pyrocb.active_fires`, `pyrocb.incidents` |
| `analysis/mapping/run_dashboard.py`, `config.py`, `copy_util.py` | `pyrocb map`, `pyrocb.make_dashboard`; settings are now options |
| `analysis/mapping/fire_map_base.py`, `timeslider_choropleth_utc.py`, `mapping_utils.py` | `pyrocb.fire_map` |
| `analysis/realtime_pft/` | `pyrocb map --realtime` |
| `analysis/mapping/canadian_frp_prediction.py` | client `firesmoke`, `pyrocb.analysis.frp.forecast_frp` |
| `data/clients/*_client.py` | `pyrocb.open_client(name)` |
| `data/clients/rrfs_a_inspyre_client.py` | client `rrfs_local`; pass hand-picked files as `overrides` |
| `data/manage_datasets_parallel.py`, `dataset_worker.py` | `pyrocb.analysis.growth.build_feature_table` |
| `compare_frp_sources.py` | `pyrocb.analysis.frp` |
| `ml_training.py`, `models/`, `utils/feature_creation.py` | `pyrocb.analysis.growth` (a random forest; the other models are not included) |
| `analysis/era5_*.py` | `pyrocb.analysis` |
| `pyrometeopy/` | `pyrocb._vendor.pyrometeopy` |
| `utils/constants.py` | `pyrocb.config` and environment variables |

## Results that differ from the old code

- **PFT where humidity is slightly negative.** The fast (numba) routine differed from the reference there. Both now
  give the same result. In one hour of ERA5 over North America this concerned 13 of 11,373 land columns.
- **FRP forecast.** The first day of the old hybrid forecast was one hour out of step with its timestamps. It is now
  matched by time.
- **Elevation grid.** The old lookups used every second point of the 15 arc-second ETOPO grid. The default is now the official
  30 arc-second file, which holds averages (median difference 4 m, 42 m or more at one point in ten). To reproduce old
  results exactly, set `PYROCB_ELEVATION_FILE` to the old `etopo2022_na_30s.npz`.
- **Active fires on past dates.** US reports that were never closed used to count as burning for years. They now count
  for 60 days after discovery (`pyrocb.incidents.MAX_OPEN_DAYS`).
- **PFT layer of the fire map.** It is an image that follows the model grid. The old one was interpolated to larger cells.
- **PFT in the popups of the daily map** uses the fire's own elevation and every model cell near it, like all fire PFT in
  this package. The old popups averaged the values of the map layer.
- **Late GFS runs.** Runs that NCEI does not have yet are now taken from NOAA's copy on AWS (the same data).

## Left out

Profiling and one-off test scripts, progress e-mails, superseded versions of scripts, and the
figure script of a proposal. Research scripts for work in progress are not included either. Credentials are never read from the repository.
