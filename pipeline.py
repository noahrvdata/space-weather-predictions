import os
import json
import sqlite3
import shutil
import subprocess
import urllib.request
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

BASE_DIR = os.environ.get('SPACE_WEATHER_DIR', '/content/drive/MyDrive/Space_Weather_Research')
STATS_DIR = os.path.join(BASE_DIR, 'Research_Statistics')
os.makedirs(STATS_DIR, exist_ok=True)

DB_PATH = os.path.join(STATS_DIR, 'space_weather_research.db')
DATASET_CSV = os.path.join(BASE_DIR, 'space_weather_dataset.csv')
SEED_CSV = os.path.join(BASE_DIR, 'open_source_space_weather_dataset.csv')
FORECASTS_CSV = os.path.join(STATS_DIR, 'daily_forecasts_db.csv')
METRICS_CSV = os.path.join(STATS_DIR, 'model_metrics_history_db.csv')
KAGGLE_STAGE = '/tmp/kaggle_space_weather_publish'

FEATURE_COLS = ['kp_max', 'kp_mean', 'wind_mean', 'wind_max', 'bz_mean', 'bz_min', 'density_mean', 'density_max', 'pressure_max', 'electric_max', 'coupling_mean', 'sunspots', 'solar_flux', 'kp_avg_3', 'kp_avg_7', 'kp_avg_27', 'kp_27_days_ago', 'kp_change']

def fetch_first_available(urls):
    last_err = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'SpaceWeatherResearchPipeline/2.1'})
            with urllib.request.urlopen(req, timeout=30) as resp:
                print('Fetched:', url)
                return json.loads(resp.read().decode('utf-8'))
        except Exception as e:
            print('Fallback skip:', url, e)
            last_err = e
    raise RuntimeError(f'All endpoints failed: {last_err}')

def to_swpc_df(raw, rename_map=None):
    if isinstance(raw, list) and len(raw) > 1 and isinstance(raw[0], list):
        df = pd.DataFrame(raw[1:], columns=raw[0])
    else:
        df = pd.DataFrame(raw)
    if rename_map:
        df = df.rename(columns=rename_map)
    return df

def pull_noaa_realtime():
    kp_raw = fetch_first_available(['https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json'])
    kp_df = to_swpc_df(kp_raw)
    kp_df['time_tag'] = pd.to_datetime(kp_df['time_tag'], utc=True)
    kp_df['date'] = kp_df['time_tag'].dt.strftime('%Y-%m-%d')
    kp_col = 'Kp' if 'Kp' in kp_df.columns else 'kp'
    kp_df['Kp'] = pd.to_numeric(kp_df[kp_col], errors='coerce')
    daily_kp = kp_df.groupby('date').agg(kp_max=('Kp', 'max'), kp_mean=('Kp', 'mean')).reset_index()

    plasma_raw = fetch_first_available(['https://services.swpc.noaa.gov/products/solar-wind/plasma-7-day.json', 'https://services.swpc.noaa.gov/products/solar-wind/plasma-3-day.json', 'https://services.swpc.noaa.gov/products/solar-wind/plasma-1-day.json', 'https://services.swpc.noaa.gov/json/rtsw/rtsw_wind_1m.json'])
    plasma_df = to_swpc_df(plasma_raw, {'proton_density': 'density', 'proton_speed': 'speed'})
    plasma_df['time_tag'] = pd.to_datetime(plasma_df['time_tag'], utc=True)
    plasma_df['date'] = plasma_df['time_tag'].dt.strftime('%Y-%m-%d')
    for col in ['density', 'speed']:
        plasma_df[col] = pd.to_numeric(plasma_df[col], errors='coerce')

    mag_raw = fetch_first_available(['https://services.swpc.noaa.gov/products/solar-wind/mag-7-day.json', 'https://services.swpc.noaa.gov/products/solar-wind/mag-3-day.json', 'https://services.swpc.noaa.gov/products/solar-wind/mag-1-day.json', 'https://services.swpc.noaa.gov/json/rtsw/rtsw_mag_1m.json'])
    mag_df = to_swpc_df(mag_raw)
    mag_df['time_tag'] = pd.to_datetime(mag_df['time_tag'], utc=True)
    mag_df['date'] = mag_df['time_tag'].dt.strftime('%Y-%m-%d')
    mag_df['bz_gsm'] = pd.to_numeric(mag_df['bz_gsm'], errors='coerce')

    sw = pd.merge_asof(plasma_df.sort_values('time_tag'), mag_df[['time_tag', 'bz_gsm']].sort_values('time_tag'), on='time_tag', direction='nearest', tolerance=pd.Timedelta('5min'))
    sw['pressure'] = 1.6726e-6 * sw['density'] * (sw['speed'] ** 2)
    sw['bz_south'] = np.where(sw['bz_gsm'] < 0, -sw['bz_gsm'], 0.0)
    sw['electric'] = sw['speed'] * sw['bz_south'] * 1e-3
    sw['coupling'] = sw['speed'] * (sw['bz_south'] ** 2)

    daily_sw = sw.groupby('date').agg(wind_mean=('speed', 'mean'), wind_max=('speed', 'max'), bz_mean=('bz_gsm', 'mean'), bz_min=('bz_gsm', 'min'), density_mean=('density', 'mean'), density_max=('density', 'max'), pressure_max=('pressure', 'max'), electric_max=('electric', 'max'), coupling_mean=('coupling', 'mean')).reset_index()

    flux_raw = fetch_first_available(['https://services.swpc.noaa.gov/json/f107_cm_flux.json'])
    flux_df = pd.DataFrame(flux_raw)
    flux_df['date'] = pd.to_datetime(flux_df['time_tag']).dt.strftime('%Y-%m-%d')
    flux_df['flux'] = pd.to_numeric(flux_df['flux'], errors='coerce')
    daily_flux = flux_df.groupby('date').agg(solar_flux=('flux', 'mean')).reset_index()

    return daily_kp.merge(daily_sw, on='date', how='left').merge(daily_flux, on='date', how='left')

def update_dataset():
    if os.path.exists(DATASET_CSV):
        hist = pd.read_csv(DATASET_CSV)
    elif os.path.exists(SEED_CSV):
        hist = pd.read_csv(SEED_CSV)
    else:
        hist = pd.DataFrame(columns=['date'] + FEATURE_COLS + ['storm', 'forecast_date'])
    realtime = pull_noaa_realtime()
    hist['date'] = hist['date'].astype(str)
    realtime['date'] = realtime['date'].astype(str)
    combined = pd.concat([hist, realtime], ignore_index=True).sort_values('date').drop_duplicates(subset=['date'], keep='last').reset_index(drop=True)
    for col in ['sunspots', 'solar_flux', 'wind_mean', 'wind_max', 'bz_mean', 'bz_min', 'density_mean', 'density_max', 'pressure_max', 'electric_max', 'coupling_mean']:
        combined[col] = pd.to_numeric(combined[col], errors='coerce').ffill().bfill()
    combined['kp_avg_3'] = combined['kp_max'].rolling(3, min_periods=1).mean()
    combined['kp_avg_7'] = combined['kp_max'].rolling(7, min_periods=1).mean()
    combined['kp_avg_27'] = combined['kp_max'].rolling(27, min_periods=1).mean()
    combined['kp_27_days_ago'] = combined['kp_max'].shift(27).fillna(combined['kp_max'])
    combined['kp_change'] = combined['kp_max'].diff().fillna(0.0)
    combined['next_kp_max'] = combined['kp_max'].shift(-1)
    combined['storm'] = np.where(combined['next_kp_max'].notna(), (combined['next_kp_max'] >= 5.0).astype(float), np.nan)
    combined['forecast_date'] = (pd.to_datetime(combined['date']) + pd.Timedelta(days=1)).dt.strftime('%Y-%m-%d')
    combined = combined.drop(columns=['next_kp_max'])
    combined.to_csv(DATASET_CSV, index=False)
    return combined

def train_and_forecast(df):
    train_df = df.dropna(subset=FEATURE_COLS + ['storm']).copy()
    X = train_df[FEATURE_COLS]
    y = train_df['storm'].astype(int)
    split_idx = int(len(train_df) * 0.85)
    X_train, y_train = X.iloc[:split_idx], y.iloc[:split_idx]
    X_val, y_val = X.iloc[split_idx:], y.iloc[split_idx:]
    val_model = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_depth=5, random_state=42)
    val_model.fit(X_train, y_train)
    val_probs = val_model.predict_proba(X_val)[:, 1]
    metrics = {'run_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), 'train_rows': int(len(train_df)), 'roc_auc': float(roc_auc_score(y_val, val_probs)), 'avg_precision': float(average_precision_score(y_val, val_probs)), 'brier_score': float(brier_score_loss(y_val, val_probs))}
    full_model = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_depth=5, random_state=42)
    full_model.fit(X, y)
    recent_df = df.tail(30).copy()
    probs = full_model.predict_proba(recent_df[FEATURE_COLS])[:, 1]
    now_utc = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    new_forecasts = pd.DataFrame({'forecast_date': recent_df['forecast_date'].values, 'actual_storm': recent_df['storm'].values, 'probability': np.round(probs, 6), 'predicted_storm': (probs >= 0.11).astype(int), 'risk_level': np.where(probs >= 0.50, 'HIGH', np.where(probs >= 0.11, 'MODERATE', 'LOW')), 'updated_utc': now_utc})
    if os.path.exists(FORECASTS_CSV):
        forecasts_all = pd.concat([pd.read_csv(FORECASTS_CSV), new_forecasts], ignore_index=True).sort_values('forecast_date').drop_duplicates(subset=['forecast_date'], keep='last')
    else:
        forecasts_all = new_forecasts
    forecasts_all.to_csv(FORECASTS_CSV, index=False)
    metrics_df = pd.DataFrame([metrics])
    if os.path.exists(METRICS_CSV):
        metrics_df = pd.concat([pd.read_csv(METRICS_CSV), metrics_df], ignore_index=True)
    metrics_df.to_csv(METRICS_CSV, index=False)
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql('daily_observations', conn, if_exists='replace', index=False)
        forecasts_all.to_sql('daily_forecasts', conn, if_exists='replace', index=False)
        metrics_df.to_sql('model_metrics_history', conn, if_exists='replace', index=False)
    latest = forecasts_all.iloc[-1]
    print(f"Latest Forecast ({latest['forecast_date']}): prob={latest['probability']:.4f}, risk={latest['risk_level']}")
    return forecasts_all

def sync_kaggle(forecasts_df):
    user = os.environ.get('KAGGLE_USERNAME', '').strip()
    key = os.environ.get('KAGGLE_KEY', '').strip()
    if not user or not key:
        raise RuntimeError('Missing KAGGLE_USERNAME or KAGGLE_KEY')
    k_dir = os.path.expanduser('~/.kaggle')
    os.makedirs(k_dir, exist_ok=True)
    k_json = os.path.join(k_dir, 'kaggle.json')
    with open(k_json, 'w') as f:
        json.dump({'username': user, 'key': key}, f)
    os.chmod(k_json, 0o600)
    if key.startswith('KGAT_'):
        os.environ['KAGGLE_API_TOKEN'] = key
    os.makedirs(KAGGLE_STAGE, exist_ok=True)
    forecasts_df.to_csv(os.path.join(KAGGLE_STAGE, 'latest_forecasts.csv'), index=False)
    if os.path.exists(DATASET_CSV):
        shutil.copy2(DATASET_CSV, os.path.join(KAGGLE_STAGE, 'space_weather_dataset.csv'))
    meta = {'title': 'Space Weather Daily Predictions', 'id': f'{user}/space-weather-daily-predictions', 'licenses': [{'name': 'CC0-1.0'}]}
    with open(os.path.join(KAGGLE_STAGE, 'dataset-metadata.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    msg = f"Daily forecast update {datetime.now(timezone.utc).strftime('%Y-%m-%d')}"
    res = subprocess.run(['kaggle', 'datasets', 'version', '-p', KAGGLE_STAGE, '-m', msg, '--dir-mode', 'zip'], capture_output=True, text=True)
    print('KAGGLE VERSION STDOUT:', res.stdout)
    print('KAGGLE VERSION STDERR:', res.stderr)
    if res.returncode != 0:
        res2 = subprocess.run(['kaggle', 'datasets', 'create', '-p', KAGGLE_STAGE, '--dir-mode', 'zip'], capture_output=True, text=True)
        print('KAGGLE CREATE STDOUT:', res2.stdout)
        print('KAGGLE CREATE STDERR:', res2.stderr)
        if res2.returncode != 0:
            raise RuntimeError(f'Kaggle sync failed: {res.stderr} | {res2.stderr}')

if __name__ == '__main__':
    df = update_dataset()
    forecasts = train_and_forecast(df)
    sync_kaggle(forecasts)
