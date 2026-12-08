# Data Dictionary

- `date`: UTC `YYYY-MM-DD` (`target = date + 1d`).
- `storm`: `1.0` if next-day `Kp >= 5.0`, `0.0` quiet, `NaN` pending.
- `probability`: Platt-calibrated ensemble probability (`0.0-1.0`).
