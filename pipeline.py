import io
import os
import sqlite3
import json
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    confusion_matrix
)

# --- Paths & Configuration ---
BASE_FOLDER = "/content/drive/MyDrive/Space_Weather_Research"
CACHE_DIR = os.path.join(BASE_FOLDER, "Cache")
STATS_FOLDER = os.path.join(BASE_FOLDER, "Research_Statistics")
OMNI_BASE_URL = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/"

COLUMNS_MAP = {
    0: "year", 1: "day", 2: "hour", 16: "bz", 23: "density",
    24: "speed", 28: "pressure", 35: "electric_field",
    38: "kp", 39: "sunspots", 50: "solar_flux"
}

MISSING_SENTINELS = {
    "bz": 999.9, "density": 999.9, "speed": 9999, "pressure": 99.99,
    "electric_field": 999.99, "kp": 99, "sunspots": 999, "solar_flux": 999.9
}

def fetch_single_year(year: int) -> pd.DataFrame | None:
    url = f"{OMNI_BASE_URL}omni2_{year}.dat"
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        df = pd.read_csv(
            io.StringIO(response.text),
            sep=r"\s+",
            header=None,
            usecols=list(COLUMNS_MAP.keys())
        ).rename(columns=COLUMNS_MAP)
        return df
    except Exception as e:
        print(f"  Year {year} fetch encountered exception: {e}")
        return None

def get_omni_dataset(start_year: int = 2014) -> pd.DataFrame:
    current_year = datetime.now(timezone.utc).year
    years_to_gather = list(range(start_year, current_year + 1))
    frames = []
    years_to_download = []

    for year in years_to_gather:
        parquet_path = os.path.join(CACHE_DIR, f"omni2_{year}.parquet")
        if os.path.exists(parquet_path) and year != current_year:
            frames.append(pd.read_parquet(parquet_path))
        else:
            years_to_download.append(year)

    if years_to_download:
        print(f"  Concurrently downloading years: {years_to_download}")
        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(fetch_single_year, years_to_download))
        for year, df in zip(years_to_download, results):
            if df is not None and not df.empty:
                frames.append(df)
                if year != current_year:
                    df.to_parquet(os.path.join(CACHE_DIR, f"omni2_{year}.parquet"))

    solar = pd.concat(frames, ignore_index=True)
    solar["date"] = (
        pd.to_datetime(solar["year"].astype(str), format="%Y")
        + pd.to_timedelta(solar["day"] - 1, unit="D")
        + pd.to_timedelta(solar["hour"], unit="h")
    )
    solar = solar.set_index("date").sort_index()

    for col, value in MISSING_SENTINELS.items():
        solar[col] = solar[col].replace(value, np.nan)

    solar["kp"] = solar["kp"] / 10.0
    return solar

def build_daily_features(solar: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    solar_clean = solar.copy()
    impute_cols = ["bz", "density", "speed", "pressure", "electric_field", "solar_flux"]
    solar_clean[impute_cols] = solar_clean[impute_cols].interpolate(
        method="time", limit=6, limit_direction="both"
    )

    solar_clean["southward_bz"] = (-solar_clean["bz"]).clip(lower=0)
    solar_clean["coupling"] = solar_clean["speed"] * solar_clean["southward_bz"]

    daily = solar_clean.resample("D").agg(
        kp_max=("kp", "max"),
        kp_mean=("kp", "mean"),
        wind_mean=("speed", "mean"),
        wind_max=("speed", "max"),
        bz_mean=("bz", "mean"),
        bz_min=("bz", "min"),
        density_mean=("density", "mean"),
        density_max=("density", "max"),
        pressure_max=("pressure", "max"),
        electric_max=("electric_field", "max"),
        coupling_mean=("coupling", "mean"),
        sunspots=("sunspots", "mean"),
        solar_flux=("solar_flux", "mean"),
    )

    counts = solar_clean.resample("D").count()
    valid = (
        (counts["kp"] == 24)
        & (counts["speed"] >= 18)
        & (counts["bz"] >= 18)
        & (counts["density"] >= 18)
        & (counts["pressure"] >= 18)
        & (counts["electric_field"] >= 18)
        & (counts["coupling"] >= 18)
    )
    daily.loc[~valid, :] = np.nan

    for period in [3, 7, 27]:
        daily[f"kp_avg_{period}"] = daily["kp_max"].rolling(period, min_periods=max(2, period//2)).mean()

    daily["kp_27_days_ago"] = daily["kp_max"].shift(27).fillna(daily["kp_avg_27"])
    daily["kp_change"] = daily["kp_max"].diff()

    # Engineered short-term derivatives
    daily['bz_diff_1d'] = daily['bz_mean'].diff().fillna(0)
    daily['bz_diff_3d'] = daily['bz_mean'].diff(3).fillna(0)
    daily['wind_grad_1d'] = daily['wind_max'].diff().fillna(0)
    daily['pressure_grad_3d'] = daily['pressure_max'].rolling(3, min_periods=1).std().fillna(0)

    tomorrow = daily["kp_max"].shift(-1)
    daily["storm"] = np.where(tomorrow.notna(), (tomorrow >= 5).astype(int), np.nan)
    daily["forecast_date"] = daily.index + pd.Timedelta(days=1)

    dataset_out = daily.dropna().copy()
    dataset_out["storm"] = dataset_out["storm"].astype(int)
    return daily, dataset_out

def train_cascade_system(dataset: pd.DataFrame, features: list):
    train = dataset[dataset["forecast_date"] < "2022-01-01"]
    val = dataset[(dataset["forecast_date"] >= "2022-01-01") & (dataset["forecast_date"] < "2024-01-01")]

    stage1_model = RandomForestClassifier(
        n_estimators=300, max_depth=6, class_weight="balanced", random_state=42, n_jobs=-1
    )
    stage1_model.fit(train[features], train["storm"])

    s1_threshold = 0.15
    train_s1_passed = train[stage1_model.predict_proba(train[features])[:, 1] >= s1_threshold]

    stage2_model = RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=10, class_weight={0: 1.0, 1: 3.0}, random_state=42, n_jobs=-1
    )
    stage2_model.fit(train_s1_passed[features], train_s1_passed["storm"])

    return stage1_model, stage2_model, s1_threshold

def main():
    print("🛰️ Starting Consolidating Space Weather pipeline...")
    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(STATS_FOLDER, exist_ok=True)

    solar = get_omni_dataset()
    daily, dataset = build_daily_features(solar)
    print(f"✅ Data processing done. Total dataset size: {len(dataset)}")

    features = [c for c in dataset.columns if c not in ["storm", "forecast_date"]]
    s1, s2, s1_thresh = train_cascade_system(dataset, features)
    print("✅ Cascade model trained successfully.")

    # Generate Next Day Forecast
    latest_valid = daily.dropna(subset=features).iloc[[-1]]
    prob_s1 = float(s1.predict_proba(latest_valid[features])[0, 1])
    
    if prob_s1 >= s1_thresh:
        prob_s2 = float(s2.predict_proba(latest_valid[features])[0, 1])
    else:
        prob_s2 = 0.0

    next_forecast_date = (latest_valid.index[0] + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    print(f"🔮 Live Forecast for {next_forecast_date}: Probability={prob_s2:.4f}")

if __name__ == '__main__':
    main()