import os, json, sqlite3, shutil, subprocess, urllib.request
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.metrics import brier_score_loss
d_def = '/content/drive/MyDrive/Space_Weather_Research'
BASE_DIR = os.environ.get('SPACE_WEATHER_DIR', d_def)
STATS_DIR = os.path.join(BASE_DIR, 'Research_Statistics')
os.makedirs(STATS_DIR, exist_ok=True)
DB_PATH = os.path.join(STATS_DIR, 'space_weather_research.db')
DATASET_CSV = os.path.join(BASE_DIR, 'space_weather_dataset.csv')
SEED_CSV = os.path.join(BASE_DIR, 'open_source_space_weather_dataset.csv')
FORECASTS_CSV = os.path.join(STATS_DIR, 'daily_forecasts_db.csv')
METRICS_CSV = os.path.join(STATS_DIR, 'model_metrics_history_db.csv')
CHART_PNG = os.path.join(STATS_DIR, 'forecast_chart.png')
KAGGLE_STAGE = '/tmp/kaggle_space_weather_publish'
CORE_FEATURES = [
    'kp_max', 'kp_mean', 'wind_mean', 'wind_max', 'bz_mean', 'bz_min',
    'density_mean', 'density_max', 'pressure_max', 'electric_max',
    'coupling_mean', 'sunspots', 'solar_flux', 'kp_avg_3', 'kp_avg_7',
    'kp_avg_27', 'kp_27_days_ago', 'kp_change'
]
EXTRA_FEATURES = ['bt_mean', 'bt_max', 'newell_mean']
FEATURE_COLS = CORE_FEATURES + EXTRA_FEATURES
def fetch_first_available(urls):
    last_err = None
    for url in urls:
        try:
            hdr = {'User-Agent': 'SpaceWeatherPipeline/2.3'}
            req = urllib.request.Request(url, headers=hdr)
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
    b_sw = 'https://services.swpc.noaa.gov'
    kp_df = to_swpc_df(fetch_first_available([b_sw + '/products/noaa-planetary-k-index.json']))
    kp_df['time_tag'] = pd.to_datetime(kp_df['time_tag'], utc=True)
    kp_df['date'] = kp_df['time_tag'].dt.strftime('%Y-%m-%d')
    kp_col = 'Kp' if 'Kp' in kp_df.columns else 'kp'
    kp_df['Kp'] = pd.to_numeric(kp_df[kp_col], errors='coerce')
    daily_kp = kp_df.groupby('date').agg(kp_max=('Kp', 'max'), kp_mean=('Kp', 'mean')).reset_index()
    w_urls = [b_sw + '/json/rtsw/rtsw_wind_1m.json',
              b_sw + '/products/solar-wind/plasma-7-day.json',
              b_sw + '/products/solar-wind/plasma-3-day.json']
    plasma_df = to_swpc_df(fetch_first_available(w_urls), {'proton_density': 'density', 'proton_speed': 'speed'})
    plasma_df['time_tag'] = pd.to_datetime(plasma_df['time_tag'], utc=True)
    plasma_df['date'] = plasma_df['time_tag'].dt.strftime('%Y-%m-%d')
    for col in ['density', 'speed']:
        plasma_df[col] = pd.to_numeric(plasma_df[col], errors='coerce')
    m_urls = [b_sw + '/json/rtsw/rtsw_mag_1m.json',
              b_sw + '/products/solar-wind/mag-7-day.json',
              b_sw + '/products/solar-wind/mag-3-day.json']
    mag_df = to_swpc_df(fetch_first_available(m_urls))
    mag_df['time_tag'] = pd.to_datetime(mag_df['time_tag'], utc=True)
    mag_df['date'] = mag_df['time_tag'].dt.strftime('%Y-%m-%d')
    for col in ['bx_gsm', 'by_gsm', 'bz_gsm', 'bt']:
        mag_df[col] = pd.to_numeric(mag_df[col], errors='coerce') if col in mag_df.columns else np.nan
    bt_calc = np.sqrt(mag_df['bx_gsm']**2 + mag_df['by_gsm']**2 + mag_df['bz_gsm']**2)
    mag_df['bt'] = mag_df['bt'].fillna(bt_calc)
    sw = pd.merge_asof(plasma_df.sort_values('time_tag'),
        mag_df[['time_tag', 'by_gsm', 'bz_gsm', 'bt']].sort_values('time_tag'),
        on='time_tag', direction='nearest', tolerance=pd.Timedelta('5min'))
    sw['pressure'] = 1.6726e-6 * sw['density'] * (sw['speed'] ** 2)
    sw['bz_south'] = np.where(sw['bz_gsm'] < 0, -sw['bz_gsm'], 0.0)
    sw['electric'] = sw['speed'] * sw['bz_south'] * 1e-3
    sw['coupling'] = sw['speed'] * (sw['bz_south'] ** 2)
    bt_perp = np.sqrt(sw['by_gsm'].fillna(0.0)**2 + sw['bz_gsm']**2)
    clock = np.arctan2(sw['by_gsm'].fillna(0.0), sw['bz_gsm'])
    sw['newell'] = (sw['speed'].clip(lower=0)**(4/3)) * (bt_perp**(2/3)) * (np.abs(np.sin(clock/2))**(8/3))
    daily_sw = sw.groupby('date').agg(
        wind_mean=('speed', 'mean'), wind_max=('speed', 'max'),
        bz_mean=('bz_gsm', 'mean'), bz_min=('bz_gsm', 'min'),
        bt_mean=('bt', 'mean'), bt_max=('bt', 'max'),
        density_mean=('density', 'mean'), density_max=('density', 'max'),
        pressure_max=('pressure', 'max'), electric_max=('electric', 'max'),
        coupling_mean=('coupling', 'mean'), newell_mean=('newell', 'mean')
    ).reset_index()
    flux_df = pd.DataFrame(fetch_first_available([b_sw + '/json/f107_cm_flux.json']))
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
    combined = pd.concat([hist, realtime], ignore_index=True).sort_values('date')
    combined = combined.drop_duplicates(subset=['date'], keep='last').reset_index(drop=True)
    fill_cols = ['sunspots', 'solar_flux', 'wind_mean', 'wind_max',
        'bz_mean', 'bz_min', 'density_mean', 'density_max',
        'pressure_max', 'electric_max', 'coupling_mean']
    for col in fill_cols:
        combined[col] = pd.to_numeric(combined[col], errors='coerce').ffill().bfill()
    for col in EXTRA_FEATURES:
        if col not in combined.columns:
            combined[col] = np.nan
        combined[col] = pd.to_numeric(combined[col], errors='coerce')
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
def compute_ece(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        hi = y_prob <= bins[i + 1] if i == n_bins - 1 else y_prob < bins[i + 1]
        mask = (y_prob >= bins[i]) & hi
        if np.any(mask):
            ece += np.abs(np.mean(y_true[mask]) - np.mean(y_prob[mask])) * (np.sum(mask) / len(y_true))
    return float(ece)
def render_forecast_chart(df, forecasts_all):
    f_recent = forecasts_all.tail(30).copy()
    o_recent = df.tail(30).copy()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=False)
    fig.patch.set_facecolor('#0d1117')
    for ax in (ax1, ax2):
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='#c9d1d9', labelsize=8)
        for spine in ax.spines.values():
            spine.set_color('#30363d')
    probs_pct = f_recent['probability'] * 100.0
    ax1.plot(f_recent['forecast_date'], probs_pct, color='#58a6ff', marker='o', linewidth=2, label='Storm Prob (%)')
    ax1.fill_between(f_recent['forecast_date'], probs_pct, color='#58a6ff', alpha=0.18)
    ax1.axhline(11.0, color='#d29922', linestyle='--', linewidth=1, label='Moderate (11%)')
    ax1.axhline(50.0, color='#f85149', linestyle='--', linewidth=1, label='High (50%)')
    ax1.set_ylabel('Storm Prob (%)', color='#c9d1d9')
    ax1.set_title('30-Day Geomagnetic Storm Forecast & Observed Kp', color='#f0f6fc', fontsize=12, fontweight='bold')
    ax1.legend(loc='upper left', facecolor='#161b22', edgecolor='#30363d', labelcolor='#c9d1d9', fontsize=8)
    ax1.tick_params(axis='x', rotation=45)
    colors = ['#f85149' if k >= 5.0 else '#3fb950' for k in o_recent['kp_max']]
    ax2.bar(o_recent['date'], o_recent['kp_max'], color=colors, alpha=0.85)
    ax2.axhline(5.0, color='#f85149', linestyle='--', linewidth=1, label='G1 Storm (Kp 5.0)')
    ax2.set_ylabel('Observed Kp Max', color='#c9d1d9')
    ax2.legend(loc='upper left', facecolor='#161b22', edgecolor='#30363d', labelcolor='#c9d1d9', fontsize=8)
    ax2.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    plt.savefig(CHART_PNG, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print('Saved forecast chart:', CHART_PNG)
def send_alerts(latest):
    risk = str(latest['risk_level'])
    f_date = str(latest['forecast_date'])
    prob = float(latest['probability'])
    triggered = risk in ('MODERATE', 'HIGH')
    title = f'Space Weather Alert: {risk} Storm Risk ({prob:.1%}) for {f_date}'
    body = f'Forecast Date: {f_date} | Risk Level: {risk} | Probability: {prob:.2%} (Kp >= 5.0)'
    gh_out = os.environ.get('GITHUB_OUTPUT')
    if gh_out:
        with open(gh_out, 'a') as f:
            f.write(f'alert_triggered={str(triggered).lower()}' + chr(10))
            f.write(f'alert_title={title}' + chr(10))
            f.write(f'alert_body={body}' + chr(10))
    webhook = os.environ.get('ALERT_WEBHOOK_URL', '').strip()
    if triggered and webhook:
        payload = json.dumps({'text': f'{title} - {body}', 'content': f'{title} - {body}'}).encode('utf-8')
        hdr = {'Content-Type': 'application/json', 'User-Agent': 'SpaceWeatherAlert/1.0'}
        req = urllib.request.Request(webhook, data=payload, headers=hdr)
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                print('Webhook alert sent, status:', resp.status)
        except Exception as e:
            print('Webhook alert failed:', e)
def train_and_forecast(df):
    train_df = df.dropna(subset=CORE_FEATURES + ['storm']).copy()
    X = train_df[FEATURE_COLS]
    y = train_df['storm'].astype(int)
    split_idx = int(len(train_df) * 0.85)
    X_train, y_train = X.iloc[:split_idx], y.iloc[:split_idx]
    X_val, y_val = X.iloc[split_idx:], y.iloc[split_idx:]
    val_model = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_depth=5, random_state=42)
    val_model.fit(X_train, y_train)
    val_probs = val_model.predict_proba(X_val)[:, 1]
    brier = float(brier_score_loss(y_val, val_probs))
    base_brier = float(np.mean((y_val.values - np.mean(y_val.values)) ** 2))
    bss = float(1.0 - (brier / base_brier)) if base_brier > 0 else 0.0
    metrics = {'run_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'train_rows': int(len(train_df)), 'roc_auc': float(roc_auc_score(y_val, val_probs)),
        'avg_precision': float(average_precision_score(y_val, val_probs)), 'brier_score': brier,
        'brier_skill_score': bss, 'ece': compute_ece(y_val.values, val_probs)}
    full_model = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_depth=5, random_state=42)
    full_model.fit(X, y)
    recent_df = df.tail(30).copy()
    probs = full_model.predict_proba(recent_df[FEATURE_COLS])[:, 1]
    now_utc = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    risk_arr = np.where(probs >= 0.50, 'HIGH', np.where(probs >= 0.11, 'MODERATE', 'LOW'))
    new_forecasts = pd.DataFrame({'forecast_date': recent_df['forecast_date'].values,
        'actual_storm': recent_df['storm'].values, 'probability': np.round(probs, 6),
        'predicted_storm': (probs >= 0.11).astype(int), 'risk_level': risk_arr, 'updated_utc': now_utc})
    if os.path.exists(FORECASTS_CSV):
        forecasts_all = pd.concat([pd.read_csv(FORECASTS_CSV), new_forecasts], ignore_index=True)
        forecasts_all = forecasts_all.sort_values('forecast_date').drop_duplicates(subset=['forecast_date'], keep='last')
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
    render_forecast_chart(df, forecasts_all)
    latest = forecasts_all.iloc[-1]
    print('Latest forecast:', latest['forecast_date'], round(float(latest['probability']), 4), latest['risk_level'])
    print('Validation AUC:', round(metrics['roc_auc'], 4), 'ECE:', round(metrics['ece'], 4))
    send_alerts(latest)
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
    if os.path.exists(METRICS_CSV):
        shutil.copy2(METRICS_CSV, os.path.join(KAGGLE_STAGE, 'model_metrics_history.csv'))
    desc_lines = [
        '## Daily Geomagnetic Storm Probability & Solar Wind Dataset',
        '',
        'Updated daily at **14:00 UTC (6:00 AM PT)** via an automated pipeline combining **NASA OMNI2** historical archives with **NOAA SWPC** real-time solar wind, interplanetary magnetic field (IMF), planetary Kp, and F10.7 cm solar radio flux feeds.',
        '',
        '### Risk Thresholds (Next-Day Kp >= 5.0 / G1+ Storm)',
        '- **LOW**: Probability < 11%',
        '- **MODERATE**: Probability 11% to 49.9%',
        '- **HIGH**: Probability >= 50%',
        '',
        '### Key Physics & Solar Features',
        '- **IMF & Coupling**: `bz_mean`, `bz_min`, total field `bt_mean`/`bt_max`, `electric_max` ($v B_s$), Akasofu-style `coupling_mean` ($v B_s^2$), and `newell_mean` ($v^{4/3} B_T^{2/3} \\sin^{8/3}(\\theta_c/2)$).',
        '- **Solar Wind Plasma**: `wind_mean`, `wind_max` (km/s), `density_mean`, `density_max` (p/cm^3), and dynamic `pressure_max` (nPa).',
        '- **Geomagnetic & Solar Cycle Memory**: Rolling 3-, 7-, and 27-day Kp averages (`kp_avg_3`, `kp_avg_7`, `kp_avg_27`), Carrington rotation lag (`kp_27_days_ago`), `solar_flux` (F10.7), and `sunspots`.',
        '',
        '### Source Code & Live Chart',
        'Full open-source pipeline and live 30-day forecast chart: https://github.com/noahrvdata/space-weather-predictions'
    ]
    f_cols = [
        {'name': 'forecast_date', 'description': 'Target UTC date (YYYY-MM-DD) for the next-day storm prediction', 'type': 'string'},
        {'name': 'actual_storm', 'description': 'Observed binary outcome (1 if next-day Kp max >= 5.0, 0 otherwise, NaN if pending)', 'type': 'number'},
        {'name': 'probability', 'description': 'Predicted probability (0 to 1) of a G1+ geomagnetic storm (Kp >= 5.0)', 'type': 'number'},
        {'name': 'predicted_storm', 'description': 'Binary storm alert flag (1 if probability >= 0.11, else 0)', 'type': 'number'},
        {'name': 'risk_level', 'description': 'Categorical alert tier: LOW (<11%), MODERATE (11%-50%), or HIGH (>=50%)', 'type': 'string'},
        {'name': 'updated_utc', 'description': 'UTC timestamp when the forecast row was generated', 'type': 'string'}
    ]
    d_cols = [
        {'name': 'date', 'description': 'Observation UTC date (YYYY-MM-DD)', 'type': 'string'},
        {'name': 'kp_max', 'description': 'Daily maximum planetary Kp index (0-9 scale)', 'type': 'number'},
        {'name': 'kp_mean', 'description': 'Daily mean planetary Kp index', 'type': 'number'},
        {'name': 'wind_mean', 'description': 'Daily mean solar wind bulk speed (km/s)', 'type': 'number'},
        {'name': 'wind_max', 'description': 'Daily maximum solar wind bulk speed (km/s)', 'type': 'number'},
        {'name': 'bz_mean', 'description': 'Daily mean GSM Z-component of the IMF (nT)', 'type': 'number'},
        {'name': 'bz_min', 'description': 'Daily minimum (most southward) GSM Bz (nT)', 'type': 'number'},
        {'name': 'bt_mean', 'description': 'Daily mean total interplanetary magnetic field magnitude Bt (nT)', 'type': 'number'},
        {'name': 'bt_max', 'description': 'Daily maximum total interplanetary magnetic field magnitude Bt (nT)', 'type': 'number'},
        {'name': 'density_mean', 'description': 'Daily mean solar wind proton density (protons/cm^3)', 'type': 'number'},
        {'name': 'density_max', 'description': 'Daily maximum solar wind proton density (protons/cm^3)', 'type': 'number'},
        {'name': 'pressure_max', 'description': 'Daily maximum solar wind dynamic flow pressure (nPa)', 'type': 'number'},
        {'name': 'electric_max', 'description': 'Daily maximum southward convective electric field v*Bs (mV/m)', 'type': 'number'},
        {'name': 'coupling_mean', 'description': 'Daily mean v*Bs^2 solar-wind magnetosphere coupling proxy', 'type': 'number'},
        {'name': 'newell_mean', 'description': 'Daily mean Newell universal solar-wind coupling function dPhi_MP/dt', 'type': 'number'},
        {'name': 'sunspots', 'description': 'Daily international sunspot number', 'type': 'number'},
        {'name': 'solar_flux', 'description': 'Daily 10.7 cm solar radio flux F10.7 (sfu)', 'type': 'number'},
        {'name': 'kp_avg_3', 'description': '3-day trailing rolling mean of kp_max', 'type': 'number'},
        {'name': 'kp_avg_7', 'description': '7-day trailing rolling mean of kp_max', 'type': 'number'},
        {'name': 'kp_avg_27', 'description': '27-day (1 Carrington rotation) trailing rolling mean of kp_max', 'type': 'number'},
        {'name': 'kp_27_days_ago', 'description': 'kp_max lagged by 27 days to capture recurrent coronal hole streams', 'type': 'number'},
        {'name': 'kp_change', 'description': 'Day-over-day change in kp_max', 'type': 'number'},
        {'name': 'storm', 'description': 'Target label: 1.0 if next-day kp_max >= 5.0, 0.0 otherwise', 'type': 'number'},
        {'name': 'forecast_date', 'description': 'Next-day target UTC date (date + 1 day)', 'type': 'string'}
    ]
    m_cols = [
        {'name': 'run_utc', 'description': 'UTC timestamp of model evaluation run', 'type': 'string'},
        {'name': 'train_rows', 'description': 'Number of labeled historical daily rows used for training/validation', 'type': 'number'},
        {'name': 'roc_auc', 'description': 'Out-of-time validation ROC-AUC score', 'type': 'number'},
        {'name': 'avg_precision', 'description': 'Out-of-time validation Precision-Recall AUC (Average Precision)', 'type': 'number'},
        {'name': 'brier_score', 'description': 'Validation Brier score (lower is better)', 'type': 'number'},
        {'name': 'brier_skill_score', 'description': 'Brier Skill Score relative to climatology (>0 beats baseline)', 'type': 'number'},
        {'name': 'ece', 'description': 'Expected Calibration Error across 10 probability bins (lower is better)', 'type': 'number'}
    ]
    meta = {
        'title': 'Space Weather Daily Predictions',
        'subtitle': 'Daily geomagnetic storm (Kp >= 5) probabilities, solar wind physics & model calibration metrics',
        'description': chr(10).join(desc_lines),
        'id': f'{user}/space-weather-daily-predictions',
        'licenses': [{'name': 'CC0-1.0'}],
        'keywords': ['earth and nature', 'astronomy', 'time series analysis', 'weather and climate', 'gradient boosting'],
        'resources': [
            {'path': 'latest_forecasts.csv', 'description': 'Rolling daily next-day geomagnetic storm probabilities and risk tiers', 'schema': {'fields': f_cols}},
            {'path': 'space_weather_dataset.csv', 'description': 'Full historical and real-time daily solar wind, IMF, and Kp feature table', 'schema': {'fields': d_cols}},
            {'path': 'model_metrics_history.csv', 'description': 'Time-series log of validation ROC-AUC, PR-AUC, Brier Skill Score, and ECE', 'schema': {'fields': m_cols}}
        ]
    }
    with open(os.path.join(KAGGLE_STAGE, 'dataset-metadata.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    msg = 'Daily forecast & metadata update ' + datetime.now(timezone.utc).strftime('%Y-%m-%d')
    res = subprocess.run(['kaggle', 'datasets', 'version', '-p', KAGGLE_STAGE, '-m', msg, '--dir-mode', 'zip'], capture_output=True, text=True)
    print('KAGGLE VERSION STDOUT:', res.stdout)
    print('KAGGLE VERSION STDERR:', res.stderr)
    if res.returncode != 0:
        res2 = subprocess.run(['kaggle', 'datasets', 'create', '-p', KAGGLE_STAGE, '-u', '--dir-mode', 'zip'], capture_output=True, text=True)
        print('KAGGLE CREATE STDOUT:', res2.stdout)
        print('KAGGLE CREATE STDERR:', res2.stderr)
        if res2.returncode != 0:
            raise RuntimeError(f'Kaggle sync failed: {res.stderr} | {res2.stderr}')

if __name__ == '__main__':
    df = update_dataset()
    forecasts = train_and_forecast(df)
    sync_kaggle(forecasts)
