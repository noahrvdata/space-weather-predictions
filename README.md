# Space Weather Daily Forecasting Pipeline

[![Daily Space Weather Forecast (6:00 AM PT)](https://github.com/noahrvdata/space-weather-predictions/actions/workflows/daily_prediction.yml/badge.svg)](https://github.com/noahrvdata/space-weather-predictions/actions/workflows/daily_prediction.yml)

![30-Day Space Weather Forecast](Research_Statistics/forecast_chart.png)

![Validation ROC & Calibration](Research_Statistics/validation_diagnostics.png)
![Threshold & PR Diagnostics](Research_Statistics/threshold_pr_diagnostics.png)
![Feature Drivers](Research_Statistics/feature_drivers.png)


- **Automated Run:** Daily at **6:00 AM PT (`14:00 UTC`)** via GitHub Actions.
- **Ensemble & Physics:** Brier-optimized 3-model calibrated ensemble (`HistGradientBoosting` + `ExtraTrees` + `LogisticRegression` via `TimeSeriesSplit`) combining **NASA SPDF OMNI2** historical daily archives with **NOAA SWPC** real-time solar wind, **ICME magnetic cloud diagnostics** (plasma beta, proton temperature depression ratio, sustained southward $B_z$, pressure shocks, Newell & Akasofu coupling), **Kyoto Dst**, **GOES log X-ray, proton & >= 2 MeV electron flux**, **SWPC radio bursts**, **OVATION auroral power**, **27-day coronal hole recurrence**, and **NOAA SWPC G1+ benchmarks**.
- **Live Kaggle Dataset:** [datanoahrv/space-weather-daily-predictions](https://www.kaggle.com/datasets/datanoahrv/space-weather-daily-predictions)

<!-- LIVE_FORECAST_START -->
### Latest Operational Forecast (`2026-12-12`)
- **Storm Probability (`Kp >= 5.0`):** `40.55%` (**MODERATE** | Alert Thr: `18.4%`) | **G2+:** `0.55%` | **Exp Kp:** `3.31`
- **Strictly Causal Nested OOF:** ROC-AUC `0.827` | PR-AUC `0.406` | BSS `+0.193` | ECE `0.010`
- **Last Updated (UTC):** `2026-12-11T15:27:49Z`
<!-- LIVE_FORECAST_END -->
