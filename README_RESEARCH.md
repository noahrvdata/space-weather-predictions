# Space Weather Daily Predictions (Research Guide)

- **Target:** Next-day geomagnetic storm (`Kp >= 5.0`, G1+) from NOAA, GFZ Hp30, DONKI & OMNI2.
- **Causal Validation:** 5-fold `TimeSeriesSplit(gap=1)`, causal Platt/weights, 95% CIs, Solar Min/Max, G1/G2+.
- **Baselines:** Persistence, wind/Bz rule (`wind_max >= 500`, `bz_min <= -5`), matched NOAA SWPC G1+.
- **License:** CC0-1.0 | Kaggle: datanoahrv/space-weather-daily-predictions | GitHub: noahrvdata/space-weather-predictions.
