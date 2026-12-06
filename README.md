# Space Weather Prediction Dataset

Cleaned daily solar wind and interplanetary magnetic field features (2014-present) aggregated from NASA SPDF OMNI2 hourly datasets and aligned with real-time NOAA SWPC observations.

## Target Variable & Physical Thresholds
- **Target (`storm`)**: Binary classification label (1 if Tomorrow's maximum Kp >= 5.0, representing a Geomagnetic Storm event, else 0).
- **Kp Index**: Planetary geomagnetic index representing disturbances in Earth's magnetic field on a scale of 0 to 9, scaled to decimal values (e.g., Kp 5.0 corresponds to G1-class minor storm conditions).

## Variable Data Dictionary

| Variable Name | Unit / Type | Description |
| :--- | :--- | :--- |
| `date` | Date (YYYY-MM-DD) | Date of solar wind observations |
| `forecast_date` | Date (YYYY-MM-DD) | Target date for prediction (Day + 1) |
| `kp_max` | Decimal (0.0 - 9.0) | Daily maximum planetary $Kp$ index |
| `kp_mean` | Decimal (0.0 - 9.0) | Daily mean planetary $Kp$ index |
| `wind_mean` | km/s | Mean daily solar wind speed |
| `wind_max` | km/s | Maximum daily solar wind speed |
| `bz_mean` | nT | Mean interplanetary magnetic field $B_z$ component in GSM coordinates |
| `bz_min` | nT | Minimum daily interplanetary magnetic field $B_z$ component (southward direction) |
| `density_mean` | N/cm³ | Mean daily proton density |
| `density_max` | N/cm³ | Maximum daily proton density |
| `pressure_max` | nPa | Maximum daily solar wind flow/dynamic pressure |
| `electric_max` | mV/m | Maximum daily solar wind electric field |
| `coupling_mean` | km/s * nT | Mean daily solar wind energy coupling (Speed * Southward $B_z$) |
| `sunspots` | Integer | Daily mean sunspot number |
| `solar_flux` | sfu | Daily mean 10.7cm solar radio flux (F10.7) |
| `kp_avg_3` | Decimal | 3-day rolling average of daily maximum $Kp$ |
| `kp_avg_7` | Decimal | 7-day rolling average of daily maximum $Kp$ |
| `kp_avg_27` | Decimal | 27-day (solar rotation) rolling average of daily maximum $Kp$ |
| `kp_27_days_ago` | Decimal | Daily maximum $Kp$ index shifted by 27 days |
| `kp_change` | Decimal | Difference between today's maximum $Kp$ and yesterday's maximum $Kp$ |
| `bz_diff_1d` | nT | Rate of change of mean $B_z$ over 1 day |
| `bz_diff_3d` | nT | Rate of change of mean $B_z$ over 3 days |
| `wind_grad_1d` | km/s | Rate of change of max solar wind speed over 1 day |
| `pressure_grad_3d` | nPa | Standard deviation of dynamic pressure over a 3-day rolling window |
| `storm` | Binary (0 or 1) | Target label: 1 if `forecast_date` maximum $Kp \ge 5.0$, else 0 |

## Pipeline Methodology
1. **Hourly Data Gathering**: Concurrent downloading of yearly NASA OMNI2 hourly data files.
2. **Bounded Linear Interpolation**: Patching hourly sensor data gaps (up to 6 consecutive hours) to preserve physical continuity.
3. **2-Stage Cascade Classifier**: High-recall screening filter followed by a precision-focused booster tuned for optimal F0.5-score.
