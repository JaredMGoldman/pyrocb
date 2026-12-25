# References

## Indices and software

- Tory, K. J., & Kepert, J. D. (2021). Pyrocumulonimbus Firepower Threshold: Assessing the Atmospheric Potential for pyroCb.
  *Weather and Forecasting*, 36(2), 439-456. https://doi.org/10.1175/WAF-D-20-0027.1 (**PFT**)
- Tory, K. J., Thurston, W., & Kepert, J. D. (2018). Thermodynamics of Pyrocumulus: A Conceptual Study. *Monthly Weather Review*,
  146(8), 2579-2598. https://doi.org/10.1175/MWR-D-17-0377.1
- Srock, A. F., Charney, J. J., Potter, B. E., & Goodrick, S. L. (2018). The Hot-Dry-Windy Index: A New Fire Weather Index.
  *Atmosphere*, 9(7), 279. https://doi.org/10.3390/atmos9070279 (**HDW**)
- Leach, R. N. pyrometeopy [software]. https://github.com/firelab/pyrometeopy (**the PFT and HDW code**)
- Leach, R. N., & Gibson, C. V. (2021). Assessing the Potential for Pyroconvection and Wildfire Blow Ups. *Journal of Operational
  Meteorology*, 47-61. https://doi.org/10.15191/nwajom.2021.0904

## Statistics (`pyrocb.analysis`)

- Benjamini, Y., & Hochberg, Y. (1995). Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing.
  *Journal of the Royal Statistical Society B*, 57, 289-300. https://doi.org/10.1111/j.2517-6161.1995.tb02031.x (`fdr_mask`)
- Bretherton, C. S., et al. (1999). The Effective Number of Spatial Degrees of Freedom of a Time-Varying Field. *Journal of
  Climate*, 12, 1990-2009. https://doi.org/10.1175/1520-0442(1999)012<1990:TENOSD>2.0.CO;2 (`effective_n`)
- North, G. R., et al. (1982). Sampling Errors in the Estimation of Empirical Orthogonal Functions. *Monthly Weather Review*, 110,
  699-706. https://doi.org/10.1175/1520-0493(1982)110<0699:SEITEO>2.0.CO;2 (`eof`)
- Jézéquel, A., Yiou, P., & Radanovics, S. (2018). Role of circulation in European heatwaves using flow analogues. *Climate
  Dynamics*, 50, 1145-1159. https://doi.org/10.1007/s00382-017-3667-0 (`analogues`)

## Data

Each source has its own terms. Check them, and the provider's preferred citation, before you publish.

- **ERA5**: Hersbach, H., et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society*, 146,
  1999-2049. https://doi.org/10.1002/qj.3803. Obtained through NSF NCAR: https://doi.org/10.5065/BH6N-5N20
- **ETOPO 2022**: NOAA National Centers for Environmental Information (2022). ETOPO 2022 15 Arc-Second Global Relief Model.
  https://doi.org/10.25921/fd45-gt74
- **PyroCb inventory** (not included): Peterson, D. A., et al. (2025). Worldwide inventory reveals the frequency and variability of
  pyrocumulonimbus and stratospheric smoke plumes during 2013-2023. *npj Climate and Atmospheric Science*, 8, 325.
  https://doi.org/10.1038/s41612-025-01188-5
- **Copernicus fire-danger indices** (`cems_fire`): Vitolo, C., et al. (2020). ERA5-based global meteorological wildfire danger maps.
  *Scientific Data*, 7, 216. https://doi.org/10.1038/s41597-020-0554-z
- **Nino-3.4 index**: NOAA Physical Sciences Laboratory, https://psl.noaa.gov/data/timeseries/month/
- **Other sources**: `pyrocb.list_clients()` names the product behind each client.
