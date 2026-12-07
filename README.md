# Space Weather Daily Forecasting Pipeline

[![Daily Space Weather Forecast (6:00 AM PT)](https://github.com/noahrvdata/space-weather-predictions/actions/workflows/daily_prediction.yml/badge.svg)](https://github.com/noahrvdata/space-weather-predictions/actions/workflows/daily_prediction.yml)

![30-Day Space Weather Forecast](Research_Statistics/forecast_chart.png)

![Validation ROC & Calibration](Research_Statistics/validation_diagnostics.png)

- **Automated Run:** Daily at **6:00 AM PT (`14:00 UTC`)** via GitHub Actions.
- **Ensemble & Physics:** Dual-calibrated `HistGradientBoosting` + `ExtraTrees` (`TimeSeriesSplit`) using NASA OMNI2 & NOAA SWPC real-time solar wind, IMF ($B_z$, $B_t$, sustained southward streaks, dynamic pressure shocks, Newell & Akasofu coupling), **Kyoto Dst**, **GOES log X-ray flare, proton & $\ge 2	ext{ MeV}$ electron flux**, **SWPC radio burst events**, **OVATION auroral power**, 1-min & 3-hr $K_p$/$A_p$, $F_{10.7}$, daily sunspots, and **NOAA SWPC G1+ forecast benchmarks**.
- **Live Kaggle Dataset:** [datanoahrv/space-weather-daily-predictions](https://www.kaggle.com/datasets/datanoahrv/space-weather-daily-predictions)
