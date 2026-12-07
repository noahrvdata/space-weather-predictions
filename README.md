# Space Weather Daily Forecasting Pipeline

[![Daily Space Weather Forecast (6:00 AM PT)](https://github.com/noahrvdata/space-weather-predictions/actions/workflows/daily_prediction.yml/badge.svg)](https://github.com/noahrvdata/space-weather-predictions/actions/workflows/daily_prediction.yml)

![30-Day Space Weather Forecast](Research_Statistics/forecast_chart.png)

- **Automated Run:** Daily at **6:00 AM PT (`14:00 UTC`)** via GitHub Actions.
- **Ensemble & Physics:** Calibrated `HistGradientBoosting` + `ExtraTrees` (`TimeSeriesSplit`) using NASA OMNI2 & NOAA SWPC solar wind, shock delta, $B_z$, $B_t$, Newell coupling, $K_p$, $F_{10.7}$, and daily sunspot feeds.
- **Storm Alerts:** Opens a GitHub Issue (and triggers `ALERT_WEBHOOK_URL` if set) on `MODERATE` (>= 11%) or `HIGH` (>= 50%) risk.
- **Live Kaggle Dataset:** [datanoahrv/space-weather-daily-predictions](https://www.kaggle.com/datasets/datanoahrv/space-weather-daily-predictions)
