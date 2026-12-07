# Space Weather Daily Forecasting Pipeline

![30-Day Space Weather Forecast](Research_Statistics/forecast_chart.png)

- **Automated Run:** Daily at **6:00 AM PT (`14:00 UTC`)** via GitHub Actions.
- **Physics & Metrics:** Solar wind, $B_z$, $B_t$, Newell coupling, $K_p$, $F_{10.7}$; tracked with ROC-AUC, PR-AUC, Brier Skill Score, and ECE.
- **Storm Alerts:** Opens a GitHub Issue (and triggers `ALERT_WEBHOOK_URL` if set) on `MODERATE` (>= 11%) or `HIGH` (>= 50%) risk.
- **Live Kaggle Dataset:** [datanoahrv/space-weather-daily-predictions](https://www.kaggle.com/datasets/datanoahrv/space-weather-daily-predictions)
