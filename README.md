# Space Weather Daily Forecasting Pipeline

[![Daily Space Weather Forecast (6:00 AM PT)](https://github.com/noahrvdata/space-weather-predictions/actions/workflows/daily_prediction.yml/badge.svg)](https://github.com/noahrvdata/space-weather-predictions/actions/workflows/daily_prediction.yml)

Automated daily geomagnetic storm probability forecasting pipeline powered by **NASA OMNI2** historical archives and **NOAA SWPC** real-time solar wind, magnetic field ($B_z$), planetary $K_p$, and $F_{10.7}$ solar flux feeds.

## Schedule & Outputs
- **Automated Run:** Daily at **6:00 AM PT (`14:00 UTC`)** via GitHub Actions.
- **Model:** `HistGradientBoostingClassifier` predicting next-day geomagnetic storm probability ($K_p \ge 5.0$).
- **Live Kaggle Dataset:** [datanoahrv/space-weather-daily-predictions](https://www.kaggle.com/datasets/datanoahrv/space-weather-daily-predictions)
- **Repository Artifacts:**
  - `space_weather_dataset.csv` — Rolling daily feature table
  - `Research_Statistics/daily_forecasts_db.csv` — Daily forecast probabilities and risk levels
  - `Research_Statistics/model_metrics_history_db.csv` — Validation ROC-AUC, PR-AUC, and Brier scores
  - `Research_Statistics/space_weather_research.db` — SQLite mirror of observations, forecasts, and metrics
