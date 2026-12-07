import os, re, json, sqlite3, shutil, subprocess, urllib.request
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, precision_recall_curve, roc_curve
BASE_DIR = os.environ.get('SPACE_WEATHER_DIR', '/content/drive/MyDrive/Space_Weather_Research')
STATS_DIR = os.path.join(BASE_DIR, 'Research_Statistics')
os.makedirs(STATS_DIR, exist_ok=True)
DB_PATH = os.path.join(STATS_DIR, 'space_weather_research.db')
DATASET_CSV = os.path.join(BASE_DIR, 'space_weather_dataset.csv')
SEED_CSV = os.path.join(BASE_DIR, 'open_source_space_weather_dataset.csv')
FORECASTS_CSV = os.path.join(STATS_DIR, 'daily_forecasts_db.csv')
METRICS_CSV = os.path.join(STATS_DIR, 'model_metrics_history_db.csv')
CHART_PNG = os.path.join(STATS_DIR, 'forecast_chart.png')
DIAG_PNG = os.path.join(STATS_DIR, 'validation_diagnostics.png')
KAGGLE_STAGE = '/tmp/kaggle_space_weather_publish'
CORE_FEATURES = ['kp_max', 'kp_mean', 'wind_mean', 'wind_max', 'bz_mean', 'bz_min', 'density_mean', 'density_max', 'pressure_max', 'electric_max', 'coupling_mean', 'sunspots', 'solar_flux', 'kp_avg_3', 'kp_avg_7', 'kp_avg_27', 'kp_27_days_ago', 'kp_change']
EXTRA_FEATURES = ['bt_mean', 'bt_max', 'newell_mean', 'newell_max', 'akasofu_mean', 'bz_south_frac', 'bz_south_int', 'bz_south_streak_mins', 'dp_dt_max', 'wind_change', 'wind_avg_3', 'newell_avg_2', 'density_spike', 'ap_daily', 'kp_std', 'kp_1m_max', 'kp_last_3h_mean', 'dst_min', 'dst_mean', 'dst_change', 'dst_recovery', 'log_xray_max', 'log_xray_mean', 'flare_m_plus_mins', 'log_xray_lag1', 'radio_burst_count', 'log_proton_10mev_max', 'log_electron_2mev_max', 'aurora_hemi_power_gw', 'noaa_g1_prob', 'sin_doy', 'cos_doy', 'kp_2_days_ago']
FEATURE_COLS = CORE_FEATURES + EXTRA_FEATURES
KP_TO_AP = {0: 0, 1: 4, 2: 7, 3: 15, 4: 27, 5: 48, 6: 80, 7: 140, 8: 240, 9: 400}
def fetch_first_available(urls):
    last_err = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'SpaceWeatherResearchPipeline/6.0'})
            with urllib.request.urlopen(req, timeout=30) as resp:
                print('Fetched:', url)
                return json.loads(resp.read().decode('utf-8'))
        except Exception as e:
            print('Fallback skip:', url, e)
            last_err = e
    raise RuntimeError(f'All endpoints failed: {last_err}')
def to_swpc_df(raw, rename_map=None):
    df = pd.DataFrame(raw[1:], columns=raw[0]) if isinstance(raw, list) and len(raw) > 1 and isinstance(raw[0], list) else pd.DataFrame(raw)
    return df.rename(columns=rename_map) if rename_map else df
def pull_noaa_realtime():
    b_sw = 'https://services.swpc.noaa.gov'
    kp_df = to_swpc_df(fetch_first_available([b_sw + '/products/noaa-planetary-k-index.json']))
    kp_df['ts'] = pd.to_datetime(kp_df['time_tag'], utc=True)
    kp_df['date'] = kp_df['ts'].dt.strftime('%Y-%m-%d')
    kp_df['Kp'] = pd.to_numeric(kp_df['Kp' if 'Kp' in kp_df.columns else 'kp'], errors='coerce')
    kp_df['ap_est'] = kp_df['Kp'].round().clip(0, 9).map(KP_TO_AP)
    daily_kp = kp_df.groupby('date').agg(kp_max=('Kp', 'max'), kp_mean=('Kp', 'mean'), kp_std=('Kp', 'std'), ap_daily=('ap_est', 'mean')).reset_index()
    last_3h = kp_df.sort_values('ts').groupby('date')['Kp'].last().reset_index().rename(columns={'Kp': 'kp_last_3h_mean'})
    daily_kp = daily_kp.merge(last_3h, on='date', how='left')
    try:
        kp1m = pd.DataFrame(fetch_first_available([b_sw + '/json/planetary_k_index_1m.json']))
        kp1m['date'] = pd.to_datetime(kp1m['time_tag'], utc=True).dt.strftime('%Y-%m-%d')
        kp1m['est_kp'] = pd.to_numeric(kp1m['estimated_kp' if 'estimated_kp' in kp1m.columns else 'kp'], errors='coerce')
        daily_kp = daily_kp.merge(kp1m.groupby('date').agg(kp_1m_max=('est_kp', 'max')).reset_index(), on='date', how='left')
    except Exception as e: print('1m Kp skip:', e)
    plasma_df = to_swpc_df(fetch_first_available([b_sw + '/json/rtsw/rtsw_wind_1m.json', b_sw + '/products/solar-wind/plasma-7-day.json', b_sw + '/products/solar-wind/plasma-3-day.json']), {'proton_density': 'density', 'proton_speed': 'speed'})
    plasma_df['time_tag'] = pd.to_datetime(plasma_df['time_tag'], utc=True)
    plasma_df['date'] = plasma_df['time_tag'].dt.strftime('%Y-%m-%d')
    for col in ['density', 'speed']: plasma_df[col] = pd.to_numeric(plasma_df[col], errors='coerce')
    plasma_df.loc[(plasma_df['speed'] < 180) | (plasma_df['speed'] > 2500), 'speed'] = np.nan
    plasma_df.loc[(plasma_df['density'] <= 0) | (plasma_df['density'] > 250), 'density'] = np.nan
    mag_df = to_swpc_df(fetch_first_available([b_sw + '/json/rtsw/rtsw_mag_1m.json', b_sw + '/products/solar-wind/mag-7-day.json', b_sw + '/products/solar-wind/mag-3-day.json']))
    mag_df['time_tag'] = pd.to_datetime(mag_df['time_tag'], utc=True)
    mag_df['date'] = mag_df['time_tag'].dt.strftime('%Y-%m-%d')
    for col in ['bx_gsm', 'by_gsm', 'bz_gsm', 'bt']: mag_df[col] = pd.to_numeric(mag_df[col], errors='coerce') if col in mag_df.columns else np.nan
    mag_df.loc[mag_df['bz_gsm'].abs() > 120, 'bz_gsm'] = np.nan
    mag_df['bt'] = mag_df['bt'].fillna(np.sqrt(mag_df['bx_gsm']**2 + mag_df['by_gsm']**2 + mag_df['bz_gsm']**2))
    sw = pd.merge_asof(plasma_df.sort_values('time_tag'), mag_df[['time_tag', 'by_gsm', 'bz_gsm', 'bt']].sort_values('time_tag'), on='time_tag', direction='nearest', tolerance=pd.Timedelta('5min')).sort_values('time_tag')
    valid_mag = sw['bz_gsm'].notna()
    sw['dt_min'] = sw['time_tag'].diff().dt.total_seconds().div(60.0).clip(lower=0.0, upper=15.0).fillna(1.0)
    sw['pressure'] = 1.6726e-6 * sw['density'] * (sw['speed'] ** 2)
    sw['dp_dt'] = sw['pressure'].diff().fillna(0.0) / sw['dt_min'].replace(0.0, 1.0)
    sw['bz_south'] = np.where(sw['bz_gsm'] < 0, -sw['bz_gsm'], 0.0)
    sw['bz_strong_s'] = np.where(valid_mag, (sw['bz_gsm'] <= -5.0).astype(float), np.nan)
    is_south = (sw['bz_gsm'] <= -3.0).fillna(False)
    grp_id = (~is_south).cumsum()
    sw['south_streak'] = np.where(is_south, sw.groupby(grp_id)['dt_min'].cumsum(), 0.0)
    sw['electric'] = sw['speed'] * sw['bz_south'] * 1e-3
    sw['coupling'] = sw['speed'] * (sw['bz_south'] ** 2)
    bt_perp = np.hypot(sw['by_gsm'].fillna(0.0), sw['bz_gsm'].fillna(0.0))
    clock = np.arctan2(sw['by_gsm'].fillna(0.0), sw['bz_gsm'].fillna(0.0))
    sin_half = np.abs(np.sin(clock / 2.0))
    sw['newell'] = np.where(valid_mag & sw['speed'].notna(), (sw['speed'].clip(lower=0)**(4/3)) * (bt_perp**(2/3)) * (sin_half**(8/3)), np.nan)
    sw['akasofu'] = np.where(valid_mag & sw['speed'].notna(), sw['speed'].clip(lower=0) * (sw['bt'].fillna(0.0)**2) * (sin_half**4), np.nan)
    sw['bz_south_dt'] = sw['bz_south'] * sw['dt_min']
    daily_sw = sw.groupby('date').agg(wind_mean=('speed', 'mean'), wind_max=('speed', 'max'), bz_mean=('bz_gsm', 'mean'), bz_min=('bz_gsm', 'min'), bz_south_frac=('bz_strong_s', 'mean'), bz_south_int=('bz_south_dt', 'sum'), bz_south_streak_mins=('south_streak', 'max'), bt_mean=('bt', 'mean'), bt_max=('bt', 'max'), density_mean=('density', 'mean'), density_max=('density', 'max'), pressure_max=('pressure', 'max'), dp_dt_max=('dp_dt', 'max'), electric_max=('electric', 'max'), coupling_mean=('coupling', 'mean'), newell_mean=('newell', 'mean'), newell_max=('newell', 'max'), akasofu_mean=('akasofu', 'mean')).reset_index()
    daily_sw['bz_south_int'] = daily_sw['bz_south_int'] / 60.0
    flux_df = pd.DataFrame(fetch_first_available([b_sw + '/json/f107_cm_flux.json']))
    flux_df['date'] = pd.to_datetime(flux_df['time_tag']).dt.strftime('%Y-%m-%d')
    flux_df['flux'] = pd.to_numeric(flux_df['flux'], errors='coerce')
    daily_flux = flux_df.groupby('date').agg(solar_flux=('flux', 'mean')).reset_index()
    merged = daily_kp.merge(daily_sw, on='date', how='left').merge(daily_flux, on='date', how='left')
    merged['sunspots'] = np.nan
    try:
        reg_df = pd.DataFrame(fetch_first_available([b_sw + '/json/solar_regions.json']))
        if 'observed_date' in reg_df.columns and 'num_spots' in reg_df.columns:
            reg_df['date'] = pd.to_datetime(reg_df['observed_date']).dt.strftime('%Y-%m-%d')
            reg_df['num_spots'] = pd.to_numeric(reg_df['num_spots'], errors='coerce').fillna(0.0)
            merged['sunspots'] = merged['date'].map(reg_df.groupby('date')['num_spots'].sum().to_dict())
    except Exception as e: print('Daily solar regions fallback:', e)
    if merged['sunspots'].isna().any():
        try:
            ssn_df = pd.DataFrame(fetch_first_available([b_sw + '/json/solar-cycle/observed-solar-cycle-indices.json']))
            ssn_df['ym'] = ssn_df['time-tag'].astype(str).str.slice(0, 7)
            ssn_df['ssn'] = pd.to_numeric(ssn_df['ssn'], errors='coerce')
            merged['sunspots'] = merged['sunspots'].fillna(merged['date'].str.slice(0, 7).map(ssn_df.dropna(subset=['ssn']).set_index('ym')['ssn'].to_dict()))
        except Exception as e: print('Monthly SSN fallback:', e)
    try:
        dst_df = to_swpc_df(fetch_first_available([b_sw + '/products/kyoto-dst.json']))
        dst_df['ts'] = pd.to_datetime(dst_df['time_tag'], utc=True)
        dst_df['date'] = dst_df['ts'].dt.strftime('%Y-%m-%d')
        dst_df['dst'] = pd.to_numeric(dst_df['dst'], errors='coerce')
        daily_dst = dst_df.sort_values('ts').groupby('date').agg(dst_min=('dst', 'min'), dst_mean=('dst', 'mean'), dst_last=('dst', 'last')).reset_index()
        daily_dst['dst_recovery'] = daily_dst['dst_last'] - daily_dst['dst_min']
        merged = merged.merge(daily_dst[['date', 'dst_min', 'dst_mean', 'dst_recovery']], on='date', how='left')
    except Exception as e: print('Kyoto Dst fallback:', e)
    try:
        xr_df = pd.DataFrame(fetch_first_available([b_sw + '/json/goes/primary/xrays-7-day.json']))
        if 'energy' in xr_df.columns: xr_df = xr_df[xr_df['energy'].astype(str).str.contains('0.1-0.8')]
        xr_df['ts'] = pd.to_datetime(xr_df['time_tag'], utc=True)
        xr_df['date'] = xr_df['ts'].dt.strftime('%Y-%m-%d')
        xr_df = xr_df.sort_values('ts')
        xr_df['dt_m'] = xr_df['ts'].diff().dt.total_seconds().div(60.0).clip(lower=0.0, upper=10.0).fillna(1.0)
        xr_df['flux'] = pd.to_numeric(xr_df['flux'], errors='coerce').clip(lower=1e-9)
        xr_df['m_mins'] = np.where(xr_df['flux'] >= 1e-5, xr_df['dt_m'], 0.0)
        daily_xr = xr_df.groupby('date').agg(xray_max=('flux', 'max'), xray_mean=('flux', 'mean'), flare_m_plus_mins=('m_mins', 'sum')).reset_index()
        daily_xr['log_xray_max'] = np.log10(daily_xr['xray_max'])
        daily_xr['log_xray_mean'] = np.log10(daily_xr['xray_mean'])
        merged = merged.merge(daily_xr[['date', 'log_xray_max', 'log_xray_mean', 'flare_m_plus_mins']], on='date', how='left')
    except Exception as e: print('GOES X-ray fallback:', e)
    try:
        ev_df = pd.DataFrame(fetch_first_available([b_sw + '/json/edited_events.json']))
        if not ev_df.empty and 'begin_datetime' in ev_df.columns:
            ev_df['date'] = pd.to_datetime(ev_df['begin_datetime'], utc=True, errors='coerce').dt.strftime('%Y-%m-%d')
            ev_df['is_rb'] = ev_df.get('type', pd.Series('', index=ev_df.index)).astype(str).str.contains('RSP|II|IV', case=False, regex=True).astype(float)
            merged = merged.merge(ev_df.groupby('date').agg(radio_burst_count=('is_rb', 'sum')).reset_index(), on='date', how='left')
    except Exception as e: print('SWPC Events fallback:', e)
    try:
        pr_df = pd.DataFrame(fetch_first_available([b_sw + '/json/goes/primary/integral-protons-7-day.json']))
        if 'energy' in pr_df.columns: pr_df = pr_df[pr_df['energy'].astype(str).str.contains(r'10\s*MeV', regex=True)]
        pr_df['date'] = pd.to_datetime(pr_df['time_tag'], utc=True).dt.strftime('%Y-%m-%d')
        pr_df['flux'] = pd.to_numeric(pr_df['flux'], errors='coerce').clip(lower=1e-3)
        daily_pr = pr_df.groupby('date').agg(p_max=('flux', 'max')).reset_index()
        daily_pr['log_proton_10mev_max'] = np.log10(daily_pr['p_max'])
        merged = merged.merge(daily_pr[['date', 'log_proton_10mev_max']], on='date', how='left')
    except Exception as e: print('GOES Proton fallback:', e)
    try:
        el_df = pd.DataFrame(fetch_first_available([b_sw + '/json/goes/primary/integral-electrons-7-day.json']))
        if 'energy' in el_df.columns: el_df = el_df[el_df['energy'].astype(str).str.contains(r'2\s*MeV', regex=True)]
        el_df['date'] = pd.to_datetime(el_df['time_tag'], utc=True).dt.strftime('%Y-%m-%d')
        el_df['flux'] = pd.to_numeric(el_df['flux'], errors='coerce').clip(lower=1e-2)
        daily_el = el_df.groupby('date').agg(e_max=('flux', 'max')).reset_index()
        daily_el['log_electron_2mev_max'] = np.log10(daily_el['e_max'])
        merged = merged.merge(daily_el[['date', 'log_electron_2mev_max']], on='date', how='left')
    except Exception as e: print('GOES Electron fallback:', e)
    try:
        ov_raw = fetch_first_available([b_sw + '/json/ovation_aurora_latest.json'])
        obs_t = str(ov_raw.get('Observation Time', ''))[:10]
        coords = ov_raw.get('coordinates', [])
        if obs_t and coords:
            hemi_gw = float(np.sum([c[2] for c in coords if len(c) >= 3])) * 0.0025
            merged.loc[merged['date'] == obs_t, 'aurora_hemi_power_gw'] = round(hemi_gw, 2)
    except Exception as e: print('OVATION aurora skip:', e)
    return merged
def pull_noaa_benchmarks():
    kp_map, g1_map = {}, {}
    try:
        raw = fetch_first_available(['https://services.swpc.noaa.gov/products/noaa-planetary-k-index-forecast.json'])
        fdf = to_swpc_df(raw)
        fdf['forecast_date'] = pd.to_datetime(fdf['time_tag'], utc=True).dt.strftime('%Y-%m-%d')
        fdf['kp'] = pd.to_numeric(fdf['kp'], errors='coerce')
        kp_map = fdf.groupby('forecast_date')['kp'].max().to_dict()
        for d_str, k_val in kp_map.items():
            if pd.notna(k_val):
                g1_map[d_str] = round(float(np.clip((k_val - 2.5) / 3.5, 0.01, 0.95)), 2)
    except Exception as e: print('NOAA Kp forecast benchmark skip:', e)
    try:
        scales = fetch_first_available(['https://services.swpc.noaa.gov/products/noaa-scales.json'])
        for _, entry in scales.items():
            if isinstance(entry, dict) and 'DateStamp' in entry and 'G' in entry:
                ds = str(entry['DateStamp']).strip()[:10]
                g_block = entry['G']
                p_minor = pd.to_numeric(g_block.get('MinorProb', np.nan), errors='coerce')
                p_major = pd.to_numeric(g_block.get('MajorProb', np.nan), errors='coerce')
                if pd.notna(p_minor) or pd.notna(p_major):
                    g1_map[ds] = round(float(np.nan_to_num(p_minor) + np.nan_to_num(p_major)) / 100.0, 4)
    except Exception as e: print('NOAA scales benchmark skip:', e)
    return kp_map, g1_map
def update_dataset():
    hist = pd.read_csv(DATASET_CSV) if os.path.exists(DATASET_CSV) else (pd.read_csv(SEED_CSV) if os.path.exists(SEED_CSV) else pd.DataFrame(columns=['date'] + FEATURE_COLS + ['storm', 'forecast_date']))
    realtime = pull_noaa_realtime()
    _, g1_map = pull_noaa_benchmarks()
    hist['date'], realtime['date'] = hist['date'].astype(str), realtime['date'].astype(str)
    combined = pd.concat([hist, realtime], ignore_index=True).sort_values('date').drop_duplicates(subset=['date'], keep='last').reset_index(drop=True)
    for col in ['sunspots', 'solar_flux', 'wind_mean', 'wind_max', 'bz_mean', 'bz_min', 'density_mean', 'density_max', 'pressure_max', 'electric_max', 'coupling_mean']:
        combined[col] = pd.to_numeric(combined[col], errors='coerce').ffill()
    for col in EXTRA_FEATURES:
        combined[col] = pd.to_numeric(combined[col], errors='coerce') if col in combined.columns else np.nan
    dt_idx = pd.to_datetime(combined['date'])
    combined['forecast_date'] = (dt_idx + pd.Timedelta(days=1)).dt.strftime('%Y-%m-%d')
    mapped_g1 = combined['forecast_date'].map(g1_map)
    combined['noaa_g1_prob'] = mapped_g1.combine_first(combined['noaa_g1_prob'])
    combined['kp_avg_3'] = combined['kp_max'].rolling(3, min_periods=1).mean()
    combined['kp_avg_7'] = combined['kp_max'].rolling(7, min_periods=1).mean()
    combined['kp_avg_27'] = combined['kp_max'].rolling(27, min_periods=1).mean()
    combined['kp_27_days_ago'] = combined['kp_max'].shift(27).fillna(combined['kp_max'])
    combined['kp_2_days_ago'] = combined['kp_max'].shift(2).fillna(combined['kp_max'])
    combined['kp_change'] = combined['kp_max'].diff().fillna(0.0)
    combined['wind_change'] = combined['wind_max'].diff().fillna(0.0)
    combined['wind_avg_3'] = combined['wind_max'].rolling(3, min_periods=1).mean()
    combined['newell_avg_2'] = combined['newell_mean'].rolling(2, min_periods=1).mean()
    combined['density_spike'] = combined['density_max'] / combined['density_mean'].replace(0.0, np.nan)
    combined['dst_change'] = combined['dst_min'].diff()
    combined['log_xray_lag1'] = combined['log_xray_max'].shift(1)
    doy = dt_idx.dt.dayofyear.astype(float)
    combined['sin_doy'] = np.sin(2.0 * np.pi * doy / 365.25)
    combined['cos_doy'] = np.cos(2.0 * np.pi * doy / 365.25)
    combined['next_kp_max'] = combined['kp_max'].shift(-1)
    combined['storm'] = np.where(combined['next_kp_max'].notna(), (combined['next_kp_max'] >= 5.0).astype(float), np.nan)
    combined = combined.drop(columns=['next_kp_max'])
    combined.to_csv(DATASET_CSV, index=False)
    return combined
def compute_ece(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        hi = y_prob <= bins[i + 1] if i == n_bins - 1 else y_prob < bins[i + 1]
        mask = (y_prob >= bins[i]) & hi
        if np.any(mask): ece += np.abs(np.mean(y_true[mask]) - np.mean(y_prob[mask])) * (np.sum(mask) / len(y_true))
    return float(ece)
def build_models():
    hgb = HistGradientBoostingClassifier(max_iter=350, learning_rate=0.035, max_depth=5, min_samples_leaf=25, l2_regularization=1.0, random_state=42)
    et = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), ExtraTreesClassifier(n_estimators=350, max_depth=10, min_samples_leaf=10, random_state=42, n_jobs=-1))
    return CalibratedClassifierCV(hgb, method='sigmoid', cv=TimeSeriesSplit(n_splits=4)), CalibratedClassifierCV(et, method='isotonic', cv=TimeSeriesSplit(n_splits=4))
def predict_ensemble(cal_hgb, cal_et, X_df):
    return 0.65 * cal_hgb.predict_proba(X_df)[:, 1] + 0.35 * cal_et.predict_proba(X_df)[:, 1]
def render_charts(df, forecasts_all, metrics, y_val, val_probs):
    obs_aligned = df[['forecast_date', 'wind_max', 'bz_min', 'dst_min']].drop_duplicates(subset=['forecast_date'], keep='last').copy()
    obs_actual_kp = df[['date', 'kp_max']].drop_duplicates(subset=['date'], keep='last').rename(columns={'date': 'forecast_date'})
    merged = forecasts_all.sort_values('forecast_date').tail(30).merge(obs_aligned, on='forecast_date', how='left').merge(obs_actual_kp, on='forecast_date', how='left')
    dates = pd.to_datetime(merged['forecast_date'])
    fig, axes = plt.subplots(3, 1, figsize=(12.5, 9.5), sharex=True, gridspec_kw={'hspace': 0.28})
    fig.patch.set_facecolor('#0d1117')
    for ax in axes:
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='#c9d1d9', labelsize=8.5)
        ax.grid(True, linestyle=':', alpha=0.22, color='#8b949e')
        for spine in ax.spines.values(): spine.set_color('#30363d')
    probs_pct = merged['probability'] * 100.0
    axes[0].plot(dates, probs_pct, color='#58a6ff', marker='o', markersize=4.5, linewidth=2, label='Ensemble Storm Prob (%)')
    axes[0].fill_between(dates, probs_pct, color='#58a6ff', alpha=0.18)
    if 'noaa_swpc_g1_prob' in merged.columns and merged['noaa_swpc_g1_prob'].notna().any():
        axes[0].plot(dates, merged['noaa_swpc_g1_prob'] * 100.0, color='#79c0ff', linestyle=':', marker='d', markersize=4, linewidth=1.4, label='NOAA SWPC G1+ Prob (%)')
    axes[0].axhline(11.0, color='#d29922', linestyle='--', linewidth=1, label='Moderate (11%)')
    axes[0].axhline(50.0, color='#f85149', linestyle='--', linewidth=1, label='High (50%)')
    storm_hits = merged[merged['actual_storm'] == 1.0]
    if not storm_hits.empty:
        axes[0].scatter(pd.to_datetime(storm_hits['forecast_date']), storm_hits['probability'] * 100.0, color='#f85149', marker='*', s=135, zorder=5, label='Verified Storm (Kp >= 5)')
    axes[0].set_ylim(0, max(62.0, float(probs_pct.max()) * 1.25))
    latest = merged.iloc[-1]
    sub = f"Latest ({latest['forecast_date']}): {latest['probability']:.1%} [{latest['risk_level']}]  |  OOF AUC: {metrics['roc_auc']:.3f}  |  PR-AUC: {metrics['avg_precision']:.3f}  |  BSS: {metrics['brier_skill_score']:+.3f}  |  ECE: {metrics['ece']:.3f}"
    axes[0].set_title(f'30-Day Geomagnetic Storm Forecast & Solar Wind Drivers\n{sub}', color='#f0f6fc', fontsize=10.5, fontweight='bold', pad=26)
    axes[0].set_ylabel('Storm Prob (%)', color='#c9d1d9')
    axes[0].legend(loc='lower left', bbox_to_anchor=(0.0, 1.01), frameon=False, labelcolor='#c9d1d9', fontsize=8, ncol=5)
    valid_kp = merged[merged['kp_max'].notna()]
    bar_colors = ['#f85149' if k >= 5.0 else '#3fb950' for k in valid_kp['kp_max']]
    axes[1].bar(pd.to_datetime(valid_kp['forecast_date']), valid_kp['kp_max'], color=bar_colors, alpha=0.88, width=0.62, label='Observed Daily Max Kp')
    axes[1].axhline(5.0, color='#f85149', linestyle='--', linewidth=1, label='G1 Storm Threshold (Kp 5.0)')
    axes[1].set_ylim(0, 9.5)
    axes[1].set_ylabel('Observed Kp Max', color='#c9d1d9')
    axes[1].legend(loc='lower left', bbox_to_anchor=(0.0, 1.01), frameon=False, labelcolor='#c9d1d9', fontsize=8, ncol=2)
    l1 = axes[2].plot(dates, merged['wind_max'], color='#a371f7', marker='o', markersize=3.5, linewidth=1.8, label='Prior-Day Max Wind (km/s)')
    axes[2].set_ylabel('Wind Speed (km/s)', color='#a371f7')
    axes[2].set_ylim(250, max(750.0, float(merged['wind_max'].dropna().max()) * 1.12) if merged['wind_max'].notna().any() else 800)
    ax2b = axes[2].twinx()
    ax2b.spines['top'].set_visible(False)
    ax2b.spines['right'].set_color('#ffa657')
    l2 = ax2b.plot(dates, merged['bz_min'], color='#ffa657', linestyle='--', marker='s', markersize=3.5, linewidth=1.6, label='Prior-Day Min Bz (nT)')
    l3 = ax2b.axhline(-5.0, color='#f85149', linestyle=':', linewidth=1.2, label='Southward IMF Trigger (-5 nT)')
    ax2b.fill_between(dates, merged['bz_min'], -5.0, where=(merged['bz_min'] < -5.0), color='#f85149', alpha=0.22)
    bz_low = float(merged['bz_min'].dropna().min()) if merged['bz_min'].notna().any() else -10.0
    ax2b.set_ylim(min(-12.0, bz_low * 1.2), 10.0)
    ax2b.set_ylabel('Min IMF Bz (nT)', color='#ffa657')
    ax2b.tick_params(colors='#ffa657', labelsize=8.5)
    lines = l1 + l2 + [l3]
    axes[2].legend(lines, [ln.get_label() for ln in lines], loc='lower left', bbox_to_anchor=(0.0, 1.01), frameon=False, labelcolor='#c9d1d9', fontsize=8, ncol=3)
    loc = mdates.AutoDateLocator(minticks=6, maxticks=12)
    axes[2].xaxis.set_major_locator(loc)
    axes[2].xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    for ax in axes[:2]: ax.label_outer()
    plt.savefig(CHART_PNG, dpi=160, bbox_inches='tight', pad_inches=0.25, facecolor=fig.get_facecolor())
    plt.close(fig)
    fig2, (ax_r, ax_c) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    fig2.patch.set_facecolor('#0d1117')
    for ax in (ax_r, ax_c):
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='#c9d1d9', labelsize=8.5)
        ax.grid(True, linestyle=':', alpha=0.22, color='#8b949e')
        for spine in ax.spines.values(): spine.set_color('#30363d')
    fpr, tpr, _ = roc_curve(y_val, val_probs)
    ax_r.plot(fpr, tpr, color='#58a6ff', linewidth=2, label=f'OOF ROC Curve (AUC = {metrics["roc_auc"]:.3f})')
    ax_r.plot([0, 1], [0, 1], color='#8b949e', linestyle='--', linewidth=1, label='Random Baseline')
    ax_r.set_title('Expanding-Window OOF ROC Discrimination', color='#f0f6fc', fontsize=10, fontweight='bold')
    ax_r.set_xlabel('False Positive Rate', color='#c9d1d9')
    ax_r.set_ylabel('True Positive Rate', color='#c9d1d9')
    ax_r.legend(loc='lower right', frameon=False, labelcolor='#c9d1d9', fontsize=8.5)
    prob_true, prob_pred = calibration_curve(y_val, val_probs, n_bins=8, strategy='quantile')
    ax_c.plot(prob_pred, prob_true, color='#3fb950', marker='o', linewidth=2, label=f'Calibrated Ensemble (ECE = {metrics["ece"]:.3f})')
    ax_c.plot([0, 1], [0, 1], color='#8b949e', linestyle='--', linewidth=1, label='Perfect Calibration')
    ax_c.set_title('Probability Reliability Curve', color='#f0f6fc', fontsize=10, fontweight='bold')
    ax_c.set_xlabel('Predicted Storm Probability', color='#c9d1d9')
    ax_c.set_ylabel('Observed Storm Frequency', color='#c9d1d9')
    ax_c.legend(loc='upper left', frameon=False, labelcolor='#c9d1d9', fontsize=8.5)
    plt.tight_layout()
    plt.savefig(DIAG_PNG, dpi=160, bbox_inches='tight', pad_inches=0.25, facecolor=fig2.get_facecolor())
    plt.close(fig2)
    print('Saved operational and diagnostic charts:', CHART_PNG, DIAG_PNG)
def send_alerts(latest):
    risk, f_date, prob = str(latest['risk_level']), str(latest['forecast_date']), float(latest['probability'])
    triggered = risk in ('MODERATE', 'HIGH')
    title = f'Space Weather Alert: {risk} Storm Risk ({prob:.1%}) for {f_date}'
    body = f'Forecast Date: {f_date} | Risk Level: {risk} | Probability: {prob:.2%} (Kp >= 5.0)'
    gh_out = os.environ.get('GITHUB_OUTPUT')
    if gh_out:
        with open(gh_out, 'a') as f:
            f.write(f'alert_triggered={str(triggered).lower()}' + chr(10) + f'alert_title={title}' + chr(10) + f'alert_body={body}' + chr(10))
    webhook = os.environ.get('ALERT_WEBHOOK_URL', '').strip()
    if triggered and webhook:
        payload = json.dumps({'text': f'{title} - {body}', 'content': f'{title} - {body}'}).encode('utf-8')
        req = urllib.request.Request(webhook, data=payload, headers={'Content-Type': 'application/json', 'User-Agent': 'SpaceWeatherAlert/1.0'})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp: print('Webhook alert sent, status:', resp.status)
        except Exception as e: print('Webhook alert failed:', e)
def train_and_forecast(df):
    train_df = df.dropna(subset=CORE_FEATURES + ['storm']).copy()
    X, y = train_df[FEATURE_COLS], train_df['storm'].astype(int)
    tscv = TimeSeriesSplit(n_splits=4)
    oof_y, oof_p = [], []
    for tr_idx, va_idx in tscv.split(X):
        m_hgb, m_et = build_models()
        m_hgb.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        m_et.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        oof_y.append(y.iloc[va_idx].values)
        oof_p.append(predict_ensemble(m_hgb, m_et, X.iloc[va_idx]))
    y_val, val_probs = np.concatenate(oof_y), np.concatenate(oof_p)
    brier = float(brier_score_loss(y_val, val_probs))
    base_brier = float(np.mean((y_val - np.mean(y_val)) ** 2))
    bss = float(1.0 - (brier / base_brier)) if base_brier > 0 else 0.0
    prec, rec, thresh = precision_recall_curve(y_val, val_probs)
    f1_scores = np.where((prec[:-1] + rec[:-1]) > 0, 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1]), 0.0)
    best_t = float(round(thresh[int(np.argmax(f1_scores))], 3)) if len(thresh) > 0 else 0.11
    metrics = {'run_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), 'train_rows': int(len(train_df)), 'oof_rows': int(len(y_val)), 'feature_count': int(len(FEATURE_COLS)), 'roc_auc': float(roc_auc_score(y_val, val_probs)), 'avg_precision': float(average_precision_score(y_val, val_probs)), 'brier_score': brier, 'brier_skill_score': bss, 'ece': compute_ece(y_val, val_probs), 'optimal_threshold': best_t}
    full_hgb, full_et = build_models()
    full_hgb.fit(X, y)
    full_et.fit(X, y)
    recent_df = df.tail(30).copy()
    probs = predict_ensemble(full_hgb, full_et, recent_df[FEATURE_COLS])
    now_utc = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    risk_arr = np.where(probs >= 0.50, 'HIGH', np.where(probs >= 0.11, 'MODERATE', 'LOW'))
    noaa_kp_map, noaa_g1_map = pull_noaa_benchmarks()
    noaa_kp_vals = [noaa_kp_map.get(str(d), np.nan) for d in recent_df['forecast_date'].values]
    noaa_g1_vals = [noaa_g1_map.get(str(d), np.nan) for d in recent_df['forecast_date'].values]
    cand = pd.DataFrame({'forecast_date': recent_df['forecast_date'].values, 'actual_storm': recent_df['storm'].values, 'probability': np.round(probs, 6), 'predicted_storm': (probs >= 0.11).astype(int), 'risk_level': risk_arr, 'noaa_swpc_kp_forecast': noaa_kp_vals, 'noaa_swpc_g1_prob': noaa_g1_vals, 'updated_utc': now_utc})
    if os.path.exists(FORECASTS_CSV):
        prev = pd.read_csv(FORECASTS_CSV)
        actual_map = df.dropna(subset=['storm']).set_index('forecast_date')['storm'].to_dict()
        prev['actual_storm'] = prev['forecast_date'].map(actual_map).fillna(prev['actual_storm'])
        for col in ['noaa_swpc_kp_forecast', 'noaa_swpc_g1_prob']:
            if col not in prev.columns: prev[col] = np.nan
        existing_dates = set(prev['forecast_date'].astype(str))
        latest_pending = cand.tail(2)
        brand_new = cand[~cand['forecast_date'].astype(str).isin(existing_dates)]
        forecasts_all = pd.concat([prev, brand_new, latest_pending], ignore_index=True).sort_values('forecast_date')
        for bcol in ['noaa_swpc_kp_forecast', 'noaa_swpc_g1_prob']:
            forecasts_all[bcol] = forecasts_all.groupby('forecast_date')[bcol].transform(lambda s: s.bfill().ffill())
        forecasts_all = forecasts_all.drop_duplicates(subset=['forecast_date'], keep='last')
    else:
        forecasts_all = cand
    forecasts_all.to_csv(FORECASTS_CSV, index=False)
    metrics_df = pd.concat([pd.read_csv(METRICS_CSV), pd.DataFrame([metrics])], ignore_index=True) if os.path.exists(METRICS_CSV) else pd.DataFrame([metrics])
    metrics_df.to_csv(METRICS_CSV, index=False)
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql('daily_observations', conn, if_exists='replace', index=False)
        forecasts_all.to_sql('daily_forecasts', conn, if_exists='replace', index=False)
        metrics_df.to_sql('model_metrics_history', conn, if_exists='replace', index=False)
    render_charts(df, forecasts_all, metrics, y_val, val_probs)
    latest = forecasts_all.iloc[-1]
    print('Latest forecast:', latest['forecast_date'], round(float(latest['probability']), 4), latest['risk_level'])
    print('OOF AUC:', round(metrics['roc_auc'], 4), 'PR-AUC:', round(metrics['avg_precision'], 4), 'BSS:', round(metrics['brier_skill_score'], 4), 'ECE:', round(metrics['ece'], 4))
    send_alerts(latest)
    return forecasts_all
def sync_kaggle(forecasts_df):
    user, key = os.environ.get('KAGGLE_USERNAME', '').strip(), os.environ.get('KAGGLE_KEY', '').strip()
    if not user or not key: raise RuntimeError('Missing KAGGLE_USERNAME or KAGGLE_KEY')
    k_dir = os.path.expanduser('~/.kaggle')
    os.makedirs(k_dir, exist_ok=True)
    k_json = os.path.join(k_dir, 'kaggle.json')
    with open(k_json, 'w') as f: json.dump({'username': user, 'key': key}, f)
    os.chmod(k_json, 0o600)
    if key.startswith('KGAT_'): os.environ['KAGGLE_API_TOKEN'] = key
    os.makedirs(KAGGLE_STAGE, exist_ok=True)
    forecasts_df.to_csv(os.path.join(KAGGLE_STAGE, 'latest_forecasts.csv'), index=False)
    for src, dst in [(DATASET_CSV, 'space_weather_dataset.csv'), (METRICS_CSV, 'model_metrics_history.csv'), (CHART_PNG, 'forecast_chart.png'), (DIAG_PNG, 'validation_diagnostics.png')]:
        if os.path.exists(src): shutil.copy2(src, os.path.join(KAGGLE_STAGE, dst))
    desc = '## Daily Geomagnetic Storm Probability & Solar Wind Dataset' + chr(10)*2 + 'Updated daily at **14:00 UTC (6:00 AM PT)** via a dual-calibrated HistGradientBoosting + ExtraTrees ensemble combining **NASA OMNI2** archives with **NOAA SWPC** real-time solar wind, IMF (Bz, Bt, sustained southward duration, pressure shocks, Newell & Akasofu coupling), Kyoto Dst ring-current index, GOES log X-ray flare, proton & electron flux, OVATION auroral power, 1-min & 3-hr Kp/Ap, F10.7 flux, daily sunspots, and official NOAA G1+ forecast benchmarks.' + chr(10)*2 + '### Risk Tiers (Next-Day Kp >= 5.0)' + chr(10) + '- **LOW**: < 11% | **MODERATE**: 11%-49.9% | **HIGH**: >= 50%' + chr(10)*2 + 'Source code & live charts: https://github.com/noahrvdata/space-weather-predictions'
    f_cols = [{'name': 'forecast_date', 'description': 'Target UTC date (YYYY-MM-DD)', 'type': 'string'}, {'name': 'actual_storm', 'description': 'Observed binary outcome (1 if next-day Kp >= 5.0)', 'type': 'number'}, {'name': 'probability', 'description': 'Calibrated ensemble storm probability (0 to 1)', 'type': 'number'}, {'name': 'predicted_storm', 'description': 'Binary storm alert flag (1 if probability >= 0.11)', 'type': 'number'}, {'name': 'risk_level', 'description': 'LOW (<11%), MODERATE (11%-50%), or HIGH (>=50%)', 'type': 'string'}, {'name': 'noaa_swpc_kp_forecast', 'description': 'Official NOAA SWPC predicted max Kp benchmark', 'type': 'number'}, {'name': 'noaa_swpc_g1_prob', 'description': 'Official NOAA SWPC G1+ storm probability benchmark (0 to 1)', 'type': 'number'}, {'name': 'updated_utc', 'description': 'UTC generation timestamp', 'type': 'string'}]
    meta = {'title': 'Space Weather Daily Predictions', 'subtitle': 'Daily geomagnetic storm (Kp >= 5) probabilities, Dst, X-ray & solar wind data', 'description': desc, 'id': f'{user}/space-weather-daily-predictions', 'licenses': [{'name': 'CC0-1.0'}], 'keywords': ['earth and nature', 'astronomy', 'time series analysis', 'weather and climate', 'gradient boosting'], 'resources': [{'path': 'latest_forecasts.csv', 'description': 'Daily next-day geomagnetic storm probabilities, risk tiers, and NOAA SWPC benchmarks', 'schema': {'fields': f_cols}}, {'path': 'space_weather_dataset.csv', 'description': 'Historical and real-time daily solar wind, IMF, Kyoto Dst, GOES log X-ray/particle, OVATION aurora, sunspot, and Kp features'}, {'path': 'model_metrics_history.csv', 'description': 'Expanding-window OOF ROC-AUC, PR-AUC, Brier Skill Score, ECE, and optimal threshold'}]}
    with open(os.path.join(KAGGLE_STAGE, 'dataset-metadata.json'), 'w') as f: json.dump(meta, f, indent=2)
    msg = 'Add 1m Kp, SWPC G1+ scales, OVATION aurora, radio bursts, log fluxes & OOF validation ' + datetime.now(timezone.utc).strftime('%Y-%m-%d')
    res = subprocess.run(['kaggle', 'datasets', 'version', '-p', KAGGLE_STAGE, '-m', msg, '--dir-mode', 'zip'], capture_output=True, text=True)
    print('KAGGLE VERSION STDOUT:', res.stdout)
    print('KAGGLE VERSION STDERR:', res.stderr)
    if res.returncode != 0:
        res2 = subprocess.run(['kaggle', 'datasets', 'create', '-p', KAGGLE_STAGE, '-u', '--dir-mode', 'zip'], capture_output=True, text=True)
        print('KAGGLE CREATE STDOUT:', res2.stdout)
        print('KAGGLE CREATE STDERR:', res2.stderr)
        if res2.returncode != 0: raise RuntimeError(f'Kaggle sync failed: {res.stdout} {res.stderr} | {res2.stdout} {res2.stderr}')
if __name__ == '__main__':
    df = update_dataset()
    forecasts = train_and_forecast(df)
    sync_kaggle(forecasts)
def pull_noaa_benchmarks():
    kp_map, g1_map = {}, {}
    try:
        raw = fetch_first_available(['https://services.swpc.noaa.gov/products/noaa-planetary-k-index-forecast.json'])
        fdf = to_swpc_df(raw)
        fdf['forecast_date'] = pd.to_datetime(fdf['time_tag'], utc=True).dt.strftime('%Y-%m-%d')
        fdf['kp'] = pd.to_numeric(fdf['kp'], errors='coerce')
        kp_map = fdf.groupby('forecast_date')['kp'].max().to_dict()
    except Exception as e: print('NOAA Kp forecast benchmark skip:', e)
    try:
        scales = fetch_first_available(['https://services.swpc.noaa.gov/products/noaa-scales.json'])
        for _, entry in scales.items():
            if isinstance(entry, dict) and 'DateStamp' in entry and 'G' in entry:
                ds = str(entry['DateStamp'])
                g_block = entry['G']
                p_minor = pd.to_numeric(g_block.get('MinorProb', np.nan), errors='coerce')
                p_major = pd.to_numeric(g_block.get('MajorProb', np.nan), errors='coerce')
                if pd.notna(p_minor) or pd.notna(p_major):
                    g1_map[ds] = float(np.nan_to_num(p_minor) + np.nan_to_num(p_major)) / 100.0
    except Exception as e: print('NOAA scales benchmark skip:', e)
    return kp_map, g1_map
def update_dataset():
    hist = pd.read_csv(DATASET_CSV) if os.path.exists(DATASET_CSV) else (pd.read_csv(SEED_CSV) if os.path.exists(SEED_CSV) else pd.DataFrame(columns=['date'] + FEATURE_COLS + ['storm', 'forecast_date']))
    realtime = pull_noaa_realtime()
    _, g1_map = pull_noaa_benchmarks()
    hist['date'], realtime['date'] = hist['date'].astype(str), realtime['date'].astype(str)
    combined = pd.concat([hist, realtime], ignore_index=True).sort_values('date').drop_duplicates(subset=['date'], keep='last').reset_index(drop=True)
    for col in ['sunspots', 'solar_flux', 'wind_mean', 'wind_max', 'bz_mean', 'bz_min', 'density_mean', 'density_max', 'pressure_max', 'electric_max', 'coupling_mean']:
        combined[col] = pd.to_numeric(combined[col], errors='coerce').ffill()
    for col in EXTRA_FEATURES:
        combined[col] = pd.to_numeric(combined[col], errors='coerce') if col in combined.columns else np.nan
    dt_idx = pd.to_datetime(combined['date'])
    combined['forecast_date'] = (dt_idx + pd.Timedelta(days=1)).dt.strftime('%Y-%m-%d')
    mapped_g1 = combined['forecast_date'].map(g1_map)
    combined['noaa_g1_prob'] = mapped_g1.combine_first(combined['noaa_g1_prob'])
    combined['kp_avg_3'] = combined['kp_max'].rolling(3, min_periods=1).mean()
    combined['kp_avg_7'] = combined['kp_max'].rolling(7, min_periods=1).mean()
    combined['kp_avg_27'] = combined['kp_max'].rolling(27, min_periods=1).mean()
    combined['kp_27_days_ago'] = combined['kp_max'].shift(27).fillna(combined['kp_max'])
    combined['kp_2_days_ago'] = combined['kp_max'].shift(2).fillna(combined['kp_max'])
    combined['kp_change'] = combined['kp_max'].diff().fillna(0.0)
    combined['wind_change'] = combined['wind_max'].diff().fillna(0.0)
    combined['wind_avg_3'] = combined['wind_max'].rolling(3, min_periods=1).mean()
    combined['newell_avg_2'] = combined['newell_mean'].rolling(2, min_periods=1).mean()
    combined['density_spike'] = combined['density_max'] / combined['density_mean'].replace(0.0, np.nan)
    combined['dst_change'] = combined['dst_min'].diff()
    combined['log_xray_lag1'] = combined['log_xray_max'].shift(1)
    doy = dt_idx.dt.dayofyear.astype(float)
    combined['sin_doy'] = np.sin(2.0 * np.pi * doy / 365.25)
    combined['cos_doy'] = np.cos(2.0 * np.pi * doy / 365.25)
    combined['next_kp_max'] = combined['kp_max'].shift(-1)
    combined['storm'] = np.where(combined['next_kp_max'].notna(), (combined['next_kp_max'] >= 5.0).astype(float), np.nan)
    combined = combined.drop(columns=['next_kp_max'])
    combined.to_csv(DATASET_CSV, index=False)
    return combined
def compute_ece(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        hi = y_prob <= bins[i + 1] if i == n_bins - 1 else y_prob < bins[i + 1]
        mask = (y_prob >= bins[i]) & hi
        if np.any(mask): ece += np.abs(np.mean(y_true[mask]) - np.mean(y_prob[mask])) * (np.sum(mask) / len(y_true))
    return float(ece)
def build_models():
    hgb = HistGradientBoostingClassifier(max_iter=350, learning_rate=0.035, max_depth=5, min_samples_leaf=25, l2_regularization=1.0, random_state=42)
    et = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), ExtraTreesClassifier(n_estimators=350, max_depth=10, min_samples_leaf=10, random_state=42, n_jobs=-1))
    return CalibratedClassifierCV(hgb, method='sigmoid', cv=TimeSeriesSplit(n_splits=4)), CalibratedClassifierCV(et, method='isotonic', cv=TimeSeriesSplit(n_splits=4))
def predict_ensemble(cal_hgb, cal_et, X_df):
    return 0.65 * cal_hgb.predict_proba(X_df)[:, 1] + 0.35 * cal_et.predict_proba(X_df)[:, 1]
def render_charts(df, forecasts_all, metrics, y_val, val_probs):
    obs_aligned = df[['forecast_date', 'wind_max', 'bz_min', 'dst_min']].drop_duplicates(subset=['forecast_date'], keep='last').copy()
    obs_actual_kp = df[['date', 'kp_max']].drop_duplicates(subset=['date'], keep='last').rename(columns={'date': 'forecast_date'})
    merged = forecasts_all.sort_values('forecast_date').tail(30).merge(obs_aligned, on='forecast_date', how='left').merge(obs_actual_kp, on='forecast_date', how='left')
    dates = pd.to_datetime(merged['forecast_date'])
    fig, axes = plt.subplots(3, 1, figsize=(12.5, 9.5), sharex=True, gridspec_kw={'hspace': 0.28})
    fig.patch.set_facecolor('#0d1117')
    for ax in axes:
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='#c9d1d9', labelsize=8.5)
        ax.grid(True, linestyle=':', alpha=0.22, color='#8b949e')
        for spine in ax.spines.values(): spine.set_color('#30363d')
    probs_pct = merged['probability'] * 100.0
    axes[0].plot(dates, probs_pct, color='#58a6ff', marker='o', markersize=4.5, linewidth=2, label='Ensemble Storm Prob (%)')
    axes[0].fill_between(dates, probs_pct, color='#58a6ff', alpha=0.18)
    if 'noaa_swpc_g1_prob' in merged.columns and merged['noaa_swpc_g1_prob'].notna().any():
        axes[0].plot(dates, merged['noaa_swpc_g1_prob'] * 100.0, color='#79c0ff', linestyle=':', marker='d', markersize=4, linewidth=1.4, label='NOAA SWPC G1+ Prob (%)')
    axes[0].axhline(11.0, color='#d29922', linestyle='--', linewidth=1, label='Moderate (11%)')
    axes[0].axhline(50.0, color='#f85149', linestyle='--', linewidth=1, label='High (50%)')
    storm_hits = merged[merged['actual_storm'] == 1.0]
    if not storm_hits.empty:
        axes[0].scatter(pd.to_datetime(storm_hits['forecast_date']), storm_hits['probability'] * 100.0, color='#f85149', marker='*', s=135, zorder=5, label='Verified Storm (Kp >= 5)')
    axes[0].set_ylim(0, max(62.0, float(probs_pct.max()) * 1.25))
    latest = merged.iloc[-1]
    sub = f"Latest ({latest['forecast_date']}): {latest['probability']:.1%} [{latest['risk_level']}]  |  OOF AUC: {metrics['roc_auc']:.3f}  |  PR-AUC: {metrics['avg_precision']:.3f}  |  BSS: {metrics['brier_skill_score']:+.3f}  |  ECE: {metrics['ece']:.3f}"
    axes[0].set_title(f'30-Day Geomagnetic Storm Forecast & Solar Wind Drivers\n{sub}', color='#f0f6fc', fontsize=10.5, fontweight='bold', pad=26)
    axes[0].set_ylabel('Storm Prob (%)', color='#c9d1d9')
    axes[0].legend(loc='lower left', bbox_to_anchor=(0.0, 1.01), frameon=False, labelcolor='#c9d1d9', fontsize=8, ncol=5)
    valid_kp = merged[merged['kp_max'].notna()]
    bar_colors = ['#f85149' if k >= 5.0 else '#3fb950' for k in valid_kp['kp_max']]
    axes[1].bar(pd.to_datetime(valid_kp['forecast_date']), valid_kp['kp_max'], color=bar_colors, alpha=0.88, width=0.62, label='Observed Daily Max Kp')
    axes[1].axhline(5.0, color='#f85149', linestyle='--', linewidth=1, label='G1 Storm Threshold (Kp 5.0)')
    axes[1].set_ylim(0, 9.5)
    axes[1].set_ylabel('Observed Kp Max', color='#c9d1d9')
    axes[1].legend(loc='lower left', bbox_to_anchor=(0.0, 1.01), frameon=False, labelcolor='#c9d1d9', fontsize=8, ncol=2)
    l1 = axes[2].plot(dates, merged['wind_max'], color='#a371f7', marker='o', markersize=3.5, linewidth=1.8, label='Prior-Day Max Wind (km/s)')
    axes[2].set_ylabel('Wind Speed (km/s)', color='#a371f7')
    axes[2].set_ylim(250, max(750.0, float(merged['wind_max'].dropna().max()) * 1.12) if merged['wind_max'].notna().any() else 800)
    ax2b = axes[2].twinx()
    ax2b.spines['top'].set_visible(False)
    ax2b.spines['right'].set_color('#ffa657')
    l2 = ax2b.plot(dates, merged['bz_min'], color='#ffa657', linestyle='--', marker='s', markersize=3.5, linewidth=1.6, label='Prior-Day Min Bz (nT)')
    l3 = ax2b.axhline(-5.0, color='#f85149', linestyle=':', linewidth=1.2, label='Southward IMF Trigger (-5 nT)')
    ax2b.fill_between(dates, merged['bz_min'], -5.0, where=(merged['bz_min'] < -5.0), color='#f85149', alpha=0.22)
    bz_low = float(merged['bz_min'].dropna().min()) if merged['bz_min'].notna().any() else -10.0
    ax2b.set_ylim(min(-12.0, bz_low * 1.2), 10.0)
    ax2b.set_ylabel('Min IMF Bz (nT)', color='#ffa657')
    ax2b.tick_params(colors='#ffa657', labelsize=8.5)
    lines = l1 + l2 + [l3]
    axes[2].legend(lines, [ln.get_label() for ln in lines], loc='lower left', bbox_to_anchor=(0.0, 1.01), frameon=False, labelcolor='#c9d1d9', fontsize=8, ncol=3)
    loc = mdates.AutoDateLocator(minticks=6, maxticks=12)
    axes[2].xaxis.set_major_locator(loc)
    axes[2].xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    for ax in axes[:2]: ax.label_outer()
    plt.savefig(CHART_PNG, dpi=160, bbox_inches='tight', pad_inches=0.25, facecolor=fig.get_facecolor())
    plt.close(fig)
    fig2, (ax_r, ax_c) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    fig2.patch.set_facecolor('#0d1117')
    for ax in (ax_r, ax_c):
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='#c9d1d9', labelsize=8.5)
        ax.grid(True, linestyle=':', alpha=0.22, color='#8b949e')
        for spine in ax.spines.values(): spine.set_color('#30363d')
    fpr, tpr, _ = roc_curve(y_val, val_probs)
    ax_r.plot(fpr, tpr, color='#58a6ff', linewidth=2, label=f'OOF ROC Curve (AUC = {metrics["roc_auc"]:.3f})')
    ax_r.plot([0, 1], [0, 1], color='#8b949e', linestyle='--', linewidth=1, label='Random Baseline')
    ax_r.set_title('Expanding-Window OOF ROC Discrimination', color='#f0f6fc', fontsize=10, fontweight='bold')
    ax_r.set_xlabel('False Positive Rate', color='#c9d1d9')
    ax_r.set_ylabel('True Positive Rate', color='#c9d1d9')
    ax_r.legend(loc='lower right', frameon=False, labelcolor='#c9d1d9', fontsize=8.5)
    prob_true, prob_pred = calibration_curve(y_val, val_probs, n_bins=8, strategy='quantile')
    ax_c.plot(prob_pred, prob_true, color='#3fb950', marker='o', linewidth=2, label=f'Calibrated Ensemble (ECE = {metrics["ece"]:.3f})')
    ax_c.plot([0, 1], [0, 1], color='#8b949e', linestyle='--', linewidth=1, label='Perfect Calibration')
    ax_c.set_title('Probability Reliability Curve', color='#f0f6fc', fontsize=10, fontweight='bold')
    ax_c.set_xlabel('Predicted Storm Probability', color='#c9d1d9')
    ax_c.set_ylabel('Observed Storm Frequency', color='#c9d1d9')
    ax_c.legend(loc='upper left', frameon=False, labelcolor='#c9d1d9', fontsize=8.5)
    plt.tight_layout()
    plt.savefig(DIAG_PNG, dpi=160, bbox_inches='tight', pad_inches=0.25, facecolor=fig2.get_facecolor())
    plt.close(fig2)
    print('Saved operational and diagnostic charts:', CHART_PNG, DIAG_PNG)
