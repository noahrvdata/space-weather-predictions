# Data Dictionary

- `date` / `forecast_date`: UTC `YYYY-MM-DD` (target is `date + 1d`).
- `storm` / `actual_storm`: `1.0` if next-day `Kp >= 5.0` (completed UTC days), `0.0` quiet, `NaN` pending.
- `probability`: Platt-calibrated ensemble probability (`0.0-1.0`) for next-day `Kp >= 5.0`.
- `wind_max` (`km/s`), `bz_min` (`nT`), `kp_max` (`0-9`), `hp30_max` (`0-9`), `solar_flux` (`sfu`).
- `roc_auc`, `avg_precision`, `brier_score`, `brier_skill_score`, `ece`, `optimal_threshold`, `blend_weights`.
