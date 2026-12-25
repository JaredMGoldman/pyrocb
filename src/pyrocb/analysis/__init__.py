"""Statistics for PFT, HDW and other fire-weather series.

=====================  ==================================================================
:mod:`.stats`          seasonal z-scores, effective sample size, false discovery rate, trends
:mod:`.eof`            empirical orthogonal functions of seasonal maps
:mod:`.climate`        daily fields from an ERA5 run, seasonal means, high-risk days
:mod:`.inventory`      observed pyroCb events on a model grid
:mod:`.validation`     do pyroCb days stand out? within-cell AUC and related tests
:mod:`.analogues`      how much of an anomaly the circulation explains (flow analogues)
:mod:`.enso`           Nino-3.4 lags, phases and composites
:mod:`.frp`            comparing and forecasting fire radiative power
:mod:`.growth`         predicting day-to-day growth of a fire with machine learning
=====================  ==================================================================

They work on plain arrays and data frames, so any daily gridded index can take the place of PFT.
"""
