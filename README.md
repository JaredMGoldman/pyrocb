# pyrocb

Tools for studying when the atmosphere lets a wildfire build its own thunderstorm (a pyrocumulonimbus, or pyroCb).

- **PFT**: the PyroCb Firepower Threshold of [Tory & Kepert (2021)](https://doi.org/10.1175/WAF-D-20-0027.1), the
  least fire power (GW) with which a plume can reach free convection and rise past a chosen temperature.
- **HDW**: the Hot-Dry-Windy index of [Srock et al. (2018)](https://doi.org/10.3390/atmos9070279).
- **Built on [pyrometeopy](https://github.com/firelab/pyrometeopy)** by Ryan N. Leach: the PFT and HDW code here is a modified
  copy of it (see [Credits](#credits)).
- **Data**: one interface to 21 weather-model, satellite and land-surface sources, and to ERA5.
- **Scale**: single soundings, every active fire in North America, or decades of global ERA5, on many processes.
- **Analysis**: climatology and trends, EOFs, ENSO, tests against observed pyroCbs, flow analogues, FRP.

## Install

```bash
git clone https://github.com/JaredMGoldman/pyrocb.git
cd pyrocb
conda env create -f environment.yml
conda activate pyrocb
```

Or, in an existing Python 3.10+ environment, `pip install -e ".[models,era5,analysis,plot]"`. The base install computes
PFT and HDW from your own data. The extras are `models`, `era5`, `surface`, `satellite`, `analysis`, `plot` and `all`.

## Quick start

**One sounding.** Pressure in hPa, temperatures in °C, wind in m/s, heights in m above sea level:

```python
import pyrocb

result = pyrocb.pft(pressure=p, temperature=t, dewpoint=td, u=u, v=v, height=z, elevation=1200)
result.pft, result.z_fc          # GW, m
```

**Your own gridded data.** Any xarray dataset with temperature, relative humidity, wind and height on pressure levels.
Common names (`t`/`temperature`, `gh`/`z`, `level`/`isobaricInhPa`, ...) are recognised:

```python
ds = pyrocb.open_client("gfs").fetch("2026-08-01 18:00", lead_hours=0, bbox=(-125, 32, -104, 49))
pft = pyrocb.pft_grid(ds, workers=8)     # dataset on (time, plume_temp, latitude, longitude)
hdw = pyrocb.hdw_grid(ds, workers=8)
pyrocb.plot_map(pft.pft.isel(time=0).sel(plume_temp=-40))
```

**Fires.** PFT for each fire, averaged over the soundings around it:

```python
from pyrocb.forecast import fire_pft_for_day

fires = pyrocb.active_fires("2026-08-01")                          # US and Canadian incident feeds
fires += [pyrocb.Fire.from_point("My fire", 44.5, -120.2)]         # or your own points and polygons
table = fire_pft_for_day(fires, "2026-08-01", client="gfs")        # 06 to 06 UTC
pyrocb.fire_map(fires, table, "map.html")                          # interactive map
```

**The fire map as a routine product.** The fires burning now, their observed and predicted power, and PFT from the newest
forecast, as one web page:

```bash
pyrocb map -o fire_maps                       # next 72 hours, with a PFT layer and a time slider
pyrocb map --realtime -o fire_maps_realtime   # next 10 hours, hourly, with current clouds
```

Add `--publish user@host:/folder` to copy the page to a web server. In Python this is `pyrocb.make_dashboard(...)`. See
[the guide](docs/guide.md#the-fire-map).

**An ERA5 climatology**, one file per day. An interrupted run continues where it stopped:

```python
from pyrocb import era5

if __name__ == "__main__":
    days = era5.season_days(1991, 2020, months=(6, 7, 8), stride=4)
    era5.run(days, "era5_na", index=("pft", "hdw"), hours=(18, 21), bbox=(-170, 15, -50, 75), coarsen=2, workers=48)
```

The same from a shell: `pyrocb clients`, `pyrocb fires`, `pyrocb fire-pft`, `pyrocb map`, `pyrocb point`, `pyrocb era5` (add `--help`).

[`examples/`](examples) has complete scripts, and [`docs/guide.md`](docs/guide.md) explains the choices behind the numbers.

## What is where

| Module | Purpose |
|---|---|
| `pyrocb.plumes` | `pft`, `hdw`, `pft_grid`, `hdw_grid` |
| `pyrocb.fires`, `pyrocb.incidents` | the `Fire` class; reading fires from tables, NGFS files, incident feeds |
| `pyrocb.aggregate`, `pyrocb.forecast` | PFT per fire; a day of forecasts from the freshest model runs |
| `pyrocb.cache` | `SoundingCache`, an SQLite store of soundings searchable by place and time |
| `pyrocb.era5` | long PFT and HDW runs over ERA5 |
| `pyrocb.clients` | data sources: `list_clients()`, `open_client(name)` |
| `pyrocb.parallel` | `bounded_map` and `run_days`, usable for any computation |
| `pyrocb.elevation` | ETOPO 2022 surface heights |
| `pyrocb.analysis` | statistics, EOF, climate, ENSO, validation, flow analogues, FRP, fire growth |
| `pyrocb.plotting` | maps, time series, interactive fire map |
| `pyrocb.dashboard` | the fire map from the newest forecast, ready to publish |

## Settings

Set these in the environment or with `pyrocb.configure(...)`:

| Variable | Meaning | Default |
|---|---|---|
| `PYROCB_DATA_DIR` | downloads and caches | `~/pyrocb_data` |
| `PYROCB_MAX_WORKERS` | processes | CPU count - 1, at most 8 |
| `PYROCB_ELEVATION_FILE` | your own elevation grid | ETOPO 2022, 30 arc-seconds (1.6 GB, downloaded on first use) |
| `PYROCB_CONFIG_DIR` | folder with credential files | `~/.config/pyrocb` |

Most sources are open. FIRMS, LAADS (MODIS), Earthdata (VIIRS, land cover) and Copernicus need a free account. A missing key gives
an error that says where to get one. Keys are read from the environment or from a file outside the repository.

## Tests

```bash
pytest               # offline, seconds
pytest -m network    # small real downloads
```

## Credits

- **pyrocb**: Jared Goldman (maintainer), Laura Thapa and Pablo Saide. Laura Thapa started the project.
- **PFT and HDW code**: [pyrometeopy](https://github.com/firelab/pyrometeopy) by Ryan N. Leach (MIT, © 2020). This repository
  contains a modified copy. [`NOTICE.md`](src/pyrocb/_vendor/pyrometeopy/NOTICE.md) lists the changes, some of which affect
  results.
- **Methods and data**: see [`docs/REFERENCES.md`](docs/REFERENCES.md).

If you publish results, please cite this repository ([`CITATION.cff`](CITATION.cff)), the method papers (Tory & Kepert 2021 for
PFT, Srock et al. 2018 for HDW), pyrometeopy, and the data you used.

## License

[MIT](LICENSE). The copy of pyrometeopy keeps its own [MIT license](src/pyrocb/_vendor/pyrometeopy/LICENSE), © 2020 Ryan N. Leach.
