import os, re, json, sqlite3, shutil, subprocess, urllib.request
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from concurrent.futures import ThreadPoolExecutor
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.base import BaseEstimator, TransformerMixin
try:
    import requests
    from requests.adapters import HTTPAdapter
    _SESSION = requests.Session()
    PIPELINE_VERSION = "10.6"
    _SESSION.headers.update({"User-Agent": f"SpaceWeatherResearchPipeline/{PIPELINE_VERSION}"})
    _ADAPTER = HTTPAdapter(pool_connections=12, pool_maxsize=12, max_retries=2)
    _SESSION.mount("https://", _ADAPTER)
    _SESSION.mount("http://", _ADAPTER)
except Exception:
    _SESSION = None

from sklearn.preprocessing import RobustScaler
from sklearn.calibration import calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, precision_recall_curve, roc_curve
_def_dir = '/content/drive/MyDrive/Space_Weather_Research' if os.path.exists('/content/drive/MyDrive') else os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.environ.get('SPACE_WEATHER_DIR') or _def_dir
STATS_DIR = os.path.join(BASE_DIR, 'Research_Statistics')
os.makedirs(STATS_DIR, exist_ok=True)
DB_PATH = os.path.join(STATS_DIR, 'space_weather_research.db')
DATASET_CSV = os.path.join(BASE_DIR, 'space_weather_dataset.csv')
SEED_CSV = os.path.join(BASE_DIR, 'open_source_space_weather_dataset.csv')
FORECASTS_CSV = os.path.join(STATS_DIR, 'daily_forecasts_db.csv')
METRICS_CSV = os.path.join(STATS_DIR, 'model_metrics_history_db.csv')
CHART_PNG = os.path.join(STATS_DIR, 'forecast_chart.png')
DIAG_PNG = os.path.join(STATS_DIR, 'validation_diagnostics.png')
PR_PNG = os.path.join(STATS_DIR, 'threshold_pr_diagnostics.png')
DRV_PNG = os.path.join(STATS_DIR, 'feature_drivers.png')
KAGGLE_STAGE = '/tmp/kaggle_space_weather_publish'
CORE_FEATURES = ['kp_max', 'kp_mean', 'wind_mean', 'wind_max', 'bz_mean', 'bz_min', 'density_mean', 'density_max', 'pressure_max', 'electric_max', 'coupling_mean', 'sunspots', 'solar_flux', 'kp_avg_3', 'kp_avg_7', 'kp_avg_27', 'kp_27_days_ago', 'kp_change']
NEW_GROUPS = {"omni_rtsw_physics": ["imf_sigma_b_mean", "alfven_mach_min", "alfven_mach_mean"], "gfz_hp30": ["hp30_max", "hp30_last_3h_max", "hp30_ramp_6h"], "nasa_donki": ["donki_cme_arrival_prob", "donki_cme_max_speed", "donki_enlil_kp_max"]}
EXTRA_FEATURES = ["bt_mean", "bt_max", "newell_mean", "newell_max", "newell_sum_3d", "akasofu_mean", "bz_south_frac", "bz_south_int", "bz_south_int_2d", "bz_south_streak_mins", "dp_dt_max", "proton_temp_mean", "temp_ratio_exp", "plasma_beta_min", "wind_change", "wind_avg_3", "wind_27_days_ago", "bz_27_days_ago", "kp_rec_max_26_28", "newell_avg_2", "coupling_trend", "density_spike", "ap_daily", "kp_std", "kp_1m_max", "kp_last_3h_mean", "storm_streak_days", "days_since_last_storm", "dst_min", "dst_mean", "dst_change", "dst_recovery", "log_xray_max", "log_xray_mean", "flare_m_plus_mins", "log_xray_lag1", "radio_burst_count", "log_proton_10mev_max", "log_electron_2mev_max", "aurora_hemi_power_gw", "noaa_g1_prob", "sin_doy", "cos_doy", "semiannual_rm", "kp_2_days_ago", "cme_transit_hours", "fast_wind_hours", "shock_proxy", "bz_min_2d", "alfven_shock_idx", "clock_sin2_mean", "kp_momentum_3d", "dst_min_2d", "flare_m_prob", "flare_x_prob"] + [c for g in NEW_GROUPS.values() for c in g]
EXTRA_FEATURES = EXTRA_FEATURES + [c for c in ['wind_rec_max_26_28','newell_rec_max_26_28','kp_rec_max_53_55','wind_rec_max_53_55','flux_x_wind','flux_x_bz'] if c not in EXTRA_FEATURES]
FEATURE_COLS = CORE_FEATURES + EXTRA_FEATURES
KP_TO_AP = {0: 0, 1: 4, 2: 7, 3: 15, 4: 27, 5: 48, 6: 80, 7: 140, 8: 240, 9: 400}
def fetch_first_available(urls):
    last_err = None
    for url in urls:
        try:
            if _SESSION is not None:
                r = _SESSION.get(url, timeout=25); r.raise_for_status(); print("Fetched:", url); return r.json()
            req = urllib.request.Request(url, headers={"User-Agent": "SpaceWeatherResearchPipeline/10.4"})
            with urllib.request.urlopen(req, timeout=25) as resp: print("Fetched:", url); return json.loads(resp.read().decode("utf-8"))
        except Exception as e: last_err = e
    raise RuntimeError(f"All endpoints failed: {last_err}")

def fetch_optional(urls, label):
    try: return fetch_first_available(urls)
    except Exception as e: print(f"{label} skip:", e); return None

def to_swpc_df(raw, rename_map=None):
    df = pd.DataFrame(raw[1:], columns=raw[0]) if isinstance(raw, list) and len(raw) > 1 and isinstance(raw[0], list) else pd.DataFrame(raw)
    return df.rename(columns=rename_map) if rename_map else df
def _fetch_omni_bytes(url):
    import time, subprocess, urllib.request
    err = None
    for i in range(2):
        try:
            c = ['curl','-4','-fsSL','--connect-timeout','15','--max-time','45',url]
            return subprocess.check_output(c, stderr=subprocess.DEVNULL)
        except Exception as e: err = e
        try:
            req = urllib.request.Request(url, headers={'User-Agent':'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=25) as r: return r.read()
        except Exception as e: err = e
        time.sleep(3)
    raise err
def _fetch_omni_year(yr):
    url = f"https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{yr}.dat"
    try:
        import io, urllib.request; raw = pd.read_csv(io.BytesIO(_fetch_omni_bytes(url)), sep=r"\s+", header=None, usecols=[0, 1, 8, 15, 16, 18, 22, 23, 24, 39, 40, 50], names=["yr", "doy", "bt", "by", "bz", "sb", "ptemp", "dens", "spd", "ap", "dst", "p10"], encoding="latin-1")
        for c, lim in [("bt", 900), ("sb", 900), ("ptemp", 9999990), ("dens", 900), ("spd", 9000), ("ap", 900), ("p10", 90000)]: raw.loc[raw[c] >= lim, c] = np.nan
        for c, lim in [("by", 900), ("bz", 900), ("dst", 9000)]: raw.loc[raw[c].abs() >= lim, c] = np.nan
        raw["date"] = (pd.to_datetime(raw["yr"].astype(str) + "-01-01") + pd.to_timedelta(raw["doy"] - 1, unit="D")).dt.strftime("%Y-%m-%d")
        valid_bz = raw["bz"].notna(); raw["bz_s5"] = np.where(valid_bz, (raw["bz"] <= -5.0).astype(float), np.nan); raw["bz_si"] = np.where(valid_bz, np.maximum(-raw["bz"], 0.0), np.nan)
        bt_p = np.hypot(raw["by"].fillna(0.0), raw["bz"].fillna(0.0)); sh = np.abs(np.sin(np.arctan2(raw["by"].fillna(0.0), raw["bz"].fillna(0.0)) / 2.0))
        raw["nw"] = np.where(valid_bz & raw["spd"].notna(), (raw["spd"].clip(lower=0)**(4/3)) * (bt_p**(2/3)) * (sh**(8/3)), np.nan); raw["ak"] = np.where(raw["bt"].notna() & raw["spd"].notna(), raw["spd"].clip(lower=0) * (raw["bt"]**2) * (sh**4), np.nan)
        raw["fwh"] = np.where(raw["spd"].notna(), (raw["spd"] >= 500.0).astype(float), np.nan); raw["prs"] = 1.6726e-6 * raw["dens"] * (raw["spd"] ** 2); raw["elc"] = raw["spd"] * raw["bz_si"] * 1e-3; raw["cpl"] = raw["spd"] * (raw["bz_si"] ** 2); raw["cs2"] = np.where(valid_bz, sh ** 2, np.nan)
        p_mag = ((raw["bt"] * 1e-9) ** 2) / (2.0 * 1.256637e-6); p_th = (raw["dens"] * 1e6) * 1.380649e-23 * raw["ptemp"]; raw["beta"] = np.where((p_mag > 0) & p_th.notna(), p_th / p_mag, np.nan)
        raw["ma"] = np.where((raw["bt"] > 0.1) & raw["dens"].notna() & raw["spd"].notna(), (raw["spd"] * np.sqrt(raw["dens"].clip(lower=0.0))) / (21.812 * raw["bt"]), np.nan).clip(0.1, 100.0)
        g = raw.groupby("date", as_index=False).agg(w_m=("spd","mean"), w_x=("spd","max"), bz_m=("bz","mean"), bz_n=("bz","min"), d_m=("dens","mean"), d_x=("dens","max"), cpl_m=("cpl","mean"), bt_m=("bt", "mean"), bt_x=("bt", "max"), bz_sf=("bz_s5", "mean"), bz_si=("bz_si", lambda s: s.sum(min_count=1)), nw_m=("nw", "mean"), nw_x=("nw", "max"), ak_m=("ak", "mean"), pt_m=("ptemp", "mean"), beta_min=("beta", "min"), ap_m=("ap", "mean"), dst_x=("dst", "min"), dst_m=("dst", "mean"), dst_last=("dst", "last"), p10_max=("p10", "max"), fwh_s=("fwh", lambda s: s.sum(min_count=1)), prs_x=("prs", "max"), elc_x=("elc", "max"), cs2_m=("cs2", "mean"), sb_m=("sb", "mean"), ma_min=("ma", "min"), ma_m=("ma", "mean"))
        g["dst_r"] = g["dst_last"] - g["dst_x"]; g["lp10"] = np.where(g["p10_max"].notna(), np.log10(g["p10_max"].clip(lower=1e-3)), np.nan)
        return g.drop(columns=["dst_last", "p10_max"])
    except Exception as ye: print("OMNI2 year skip:", yr, ye); return pd.DataFrame()
def backfill_gfz_kp_daily(hist_df):
    import urllib.request
    try:
        d = pd.to_datetime(hist_df['date'], errors='coerce').dropna().sort_values()
        gap = int(d.diff().dt.days.max()) if len(d) > 1 else 0
        tod = pd.Timestamp(datetime.now(timezone.utc).date())
        ok = gap <= 1 and len(d) and (tod - d.max()).days <= 2
        if ok and 'kp_max' in hist_df and hist_df['kp_max'].isna().sum() == 0:
            return hist_df
        lo = d.min().strftime('%Y-%m-%d') if len(d) else '2017-01-01'
        hi = tod.strftime('%Y-%m-%d')
        u = 'https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt'
        raw = urllib.request.urlopen(u, timeout=15).read().decode('utf-8', 'ignore')
        rows = []
        for ln in raw.splitlines():
            if not ln or ln.startswith('#'): continue
            p = ln.split()
            if len(p) < 27: continue
            ds = f'{int(p[0]):04d}-{int(p[1]):02d}-{int(p[2]):02d}'
            if ds < lo or ds > hi: continue
            kps = [float(x) for x in p[7:15] if float(x) >= 0]
            if not kps: continue
            aps = [float(x) for x in p[15:23] if float(x) >= 0]
            ap_v = float(p[23]) if float(p[23]) >= 0 else (float(np.mean(aps)) if aps else np.nan)
            sn_v = float(p[24]) if float(p[24]) >= 0 else np.nan
            f107 = float(p[25]) if float(p[25]) > 0 else np.nan
            kstd = float(np.std(kps, ddof=1)) if len(kps) > 1 else 0.0
            rows.append({'date': ds, 'kp_max': max(kps), 'kp_mean': float(np.mean(kps)),
                'kp_std': kstd, 'kp_last_3h_mean': kps[-1], 'ap_daily': ap_v,
                'sunspots': sn_v, 'solar_flux': f107})
        if not rows: return hist_df
        gfz = pd.DataFrame(rows).drop_duplicates('date', keep='last').set_index('date')
        base = hist_df.drop_duplicates('date', keep='last').set_index('date')
        out = base.combine_first(gfz).reset_index().sort_values('date').reset_index(drop=True)
        print('Backfilled GFZ daily Kp/Ap/SN/F10.7 across', len(out), 'rows')
        return out
    except Exception as e: print('GFZ Kp backfill skip:', e); return hist_df
def backfill_omni2_daily(hist_df):
    hist_df = backfill_gfz_kp_daily(hist_df)
    try:
        yrs = pd.to_datetime(hist_df['date'], errors='coerce').dt.year
        m = pd.Series(False, index=hist_df.index)
        for c in ['wind_max','clock_sin2_mean','imf_sigma_b_mean','alfven_mach_min']:
            m |= (hist_df[c].isna() if c in hist_df.columns else True)
        max_yr = datetime.now(timezone.utc).year
        vc = yrs[m].value_counts().items()
        need = sorted(int(y) for y, n in vc if pd.notna(y) and 1995<=int(y)<=max_yr and (n>5 or int(y)>=2025))
        if not need: return hist_df
        parts = [d for d in (_fetch_omni_year(y) for y in need) if not d.empty]
        if not parts: return hist_df
        omni_df = pd.concat(parts, ignore_index=True).drop_duplicates('date')
        out = hist_df.merge(omni_df, on='date', how='left')
        pairs = [('wind_mean','w_m'),('wind_max','w_x'),('bz_mean','bz_m'),
            ('bz_min','bz_n'),('density_mean','d_m'),('density_max','d_x'),
            ('coupling_mean','cpl_m'),('bt_mean','bt_m'),('bt_max','bt_x'),
            ('bz_south_frac','bz_sf'),('bz_south_int','bz_si'),('newell_mean','nw_m'),
            ('newell_max','nw_x'),('akasofu_mean','ak_m'),('proton_temp_mean','pt_m'),
            ('plasma_beta_min','beta_min'),('ap_daily','ap_m'),('dst_min','dst_x'),
            ('dst_mean','dst_m'),('dst_recovery','dst_r'),('log_proton_10mev_max','lp10'),
            ('fast_wind_hours','fwh_s'),('pressure_max','prs_x'),('electric_max','elc_x'),
            ('clock_sin2_mean','cs2_m'),('imf_sigma_b_mean','sb_m'),
            ('alfven_mach_min','ma_min'),('alfven_mach_mean','ma_m')]
        for tgt, src_c in pairs:
            if tgt not in out.columns: out[tgt] = np.nan
            out[tgt] = pd.to_numeric(out[tgt], errors='coerce').combine_first(out[src_c])
        out = out.drop(columns=[s for _, s in pairs])
        print('Backfilled OMNI2 across', int(out['imf_sigma_b_mean'].notna().sum()), 'rows')
        return out
    except Exception as e: print('OMNI2 daily backfill skip:', e); return hist_df

def merge_gfz_hp30(df):
    for c in ["hp30_max", "hp30_last_3h_max", "hp30_ramp_6h"]:
        if c not in df.columns: df[c] = np.nan
    def _agg_hp(h_df):
        h_df = h_df.dropna(subset=["date", "hp"]).sort_values(["date", "ts"]); h_df = h_df[h_df["hp"] >= 0]
        if h_df.empty: return pd.DataFrame()
        rk = h_df.groupby("date").cumcount(ascending=False); l3 = h_df[rk < 6].groupby("date")["hp"].max().rename("hp30_l3")
        g = h_df.groupby("date").agg(hp30_x=("hp", "max"), hp30_m=("hp", "mean")).join(l3, how="left").reset_index(); g["hp30_r"] = g["hp30_l3"] - g["hp30_m"]; return g[["date", "hp30_x", "hp30_l3", "hp30_r"]]
    parts = []
    if int(pd.to_numeric(df["hp30_max"], errors="coerce").isna().sum()) > 20:
        try:
            raw = pd.read_csv("https://kp.gfz.de/app/files/Hp30_ap30_complete_series.txt", sep=r"\s+", comment="#", header=None, usecols=[0, 1, 2, 3, 7], names=["yr", "mo", "dy", "ts", "hp"])
            raw["date"] = raw["yr"].astype(int).astype(str) + "-" + raw["mo"].astype(int).astype(str).str.zfill(2) + "-" + raw["dy"].astype(int).astype(str).str.zfill(2); parts.append(_agg_hp(raw))
        except Exception as e: print("GFZ Hp30 archive skip:", e)
    now_d = pd.Timestamp.now(tz="UTC"); d14 = (now_d - pd.Timedelta(days=14)).strftime("%Y-%m-%d"); d0 = now_d.strftime("%Y-%m-%d")
    j = fetch_optional([f"https://kp.gfz.de/app/json/?start={d14}T00:00:00Z&end={d0}T23:59:59Z&index=Hp30"], "GFZ Hp30 live")
    if isinstance(j, dict) and "datetime" in j:
        hk = "Hp30" if "Hp30" in j else "hp30"
        if hk in j: lv = pd.DataFrame({"ts": pd.to_datetime(j["datetime"], utc=True, errors="coerce"), "hp": pd.to_numeric(j[hk], errors="coerce")}); lv["date"] = lv["ts"].dt.strftime("%Y-%m-%d"); parts.append(_agg_hp(lv))
    if not parts: return df
    hp_all = pd.concat(parts, ignore_index=True).drop_duplicates("date", keep="last"); out = df.merge(hp_all, on="date", how="left")
    for tgt, sc in [("hp30_max", "hp30_x"), ("hp30_last_3h_max", "hp30_l3"), ("hp30_ramp_6h", "hp30_r")]: out[tgt] = pd.to_numeric(out[sc], errors="coerce").combine_first(pd.to_numeric(out[tgt], errors="coerce"))
    print("Merged GFZ Hp30 across", int(out["hp30_max"].notna().sum()), "rows"); return out.drop(columns=["hp30_x", "hp30_l3", "hp30_r"])

def merge_nasa_donki(df):
    for c in ["donki_cme_arrival_prob", "donki_cme_max_speed", "donki_enlil_kp_max"]:
        if c not in df.columns: df[c] = np.nan
    now_d = pd.Timestamp.now(tz="UTC").normalize().tz_localize(None)
    need_full = int(pd.to_numeric(df["donki_cme_arrival_prob"], errors="coerce").isna().sum()) > 20
    q_start = max(pd.Timestamp("2010-01-01"), pd.to_datetime(df["date"].min())) if need_full else (now_d - pd.Timedelta(days=14))
    cur, wins = q_start, []
    while cur <= now_d: nxt = min(cur + pd.Timedelta(days=60), now_d); wins.append((cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d"))); cur = nxt + pd.Timedelta(days=1)
    def _get_w(w):
        r = fetch_optional([f"https://ccmc.gsfc.nasa.gov/DONKI-API/get/WSAEnlilSimulations?startDate={w[0]}&endDate={w[1]}"], f"DONKI {w[0]}")
        return (True, r) if isinstance(r, list) else (False, [])
    with ThreadPoolExecutor(max_workers=6) as ex: res_list = list(ex.map(_get_w, wins))
    if not any(ok for ok, _ in res_list): return df
    d_p, d_s, d_k = {}, {}, {}
    for _, sims in res_list:
        for s in sims:
            if not isinstance(s, dict): continue
            mc_ts = pd.to_datetime(s.get("modelCompletionTime"), utc=True, errors="coerce"); mc = mc_ts.strftime("%Y-%m-%d") if pd.notna(mc_ts) else ""
            if len(mc) < 10: continue
            spd = max([float(c["speed"]) for c in (s.get("cmeInputs") or []) if isinstance(c, dict) and c.get("speed") is not None], default=0.0)
            ekp = max([float(s[k]) for k in ["kp_18", "kp_90", "kp_135", "kp_180"] if s.get(k) is not None], default=0.0)
            arrs = []
            if s.get("estimatedShockArrivalTime"): arrs.append((str(s["estimatedShockArrivalTime"])[:10], bool(s.get("isEarthGB"))))
            for imp in (s.get("impactList") or []):
                if isinstance(imp, dict) and "earth" in str(imp.get("location", "")).lower() and imp.get("arrivalTime"): arrs.append((str(imp["arrivalTime"])[:10], bool(imp.get("isGlancingBlow"))))
            for a_str, is_gb in arrs:
                a_dt = pd.to_datetime(a_str, errors="coerce")
                if pd.isna(a_dt): continue
                for off in (-1, 0, 1):
                    obs_str = (a_dt + pd.Timedelta(days=off - 1)).strftime("%Y-%m-%d")
                    if pd.notna(mc_ts) and mc_ts <= pd.Timestamp(obs_str + "T23:59:59Z"):
                        pr = 0.5 if (is_gb or off != 0) else 1.0
                        d_p[obs_str] = max(d_p.get(obs_str, 0.0), pr); d_s[obs_str] = max(d_s.get(obs_str, 0.0), spd); d_k[obs_str] = max(d_k.get(obs_str, 0.0), ekp)
    w_s = q_start if need_full else (now_d - pd.Timedelta(days=10)); m_q = df["date"] >= w_s.strftime("%Y-%m-%d")
    for col, mp in [("donki_cme_arrival_prob", d_p), ("donki_cme_max_speed", d_s), ("donki_enlil_kp_max", d_k)]: df.loc[m_q, col] = df.loc[m_q, "date"].map(mp).fillna(0.0)
    print(f"Merged NASA DONKI WSA-Enlil ({sum(ok for ok, _ in res_list)}/{len(wins)} wins) across", int(df["donki_cme_arrival_prob"].notna().sum()), "rows"); return df
def pull_noaa_realtime():
    b = "https://services.swpc.noaa.gov"
    req_urls = {"kp": [b+"/products/noaa-planetary-k-index.json"], "plasma": [b+"/json/rtsw/rtsw_wind_1m.json", b+"/products/solar-wind/plasma-7-day.json", b+"/products/solar-wind/plasma-3-day.json", b+"/products/solar-wind/plasma-2-hour.json"], "mag": [b+"/json/rtsw/rtsw_mag_1m.json", b+"/products/solar-wind/mag-7-day.json", b+"/products/solar-wind/mag-3-day.json", b+"/products/solar-wind/mag-2-hour.json"], "flux": [b+"/json/f107_cm_flux.json"]}
    opt_urls = {"kp1m": ([b+"/json/planetary_k_index_1m.json"], "1m Kp"), "reg": ([b+"/json/solar_regions.json"], "Daily solar regions"), "ssn": ([b+"/json/solar-cycle/observed-solar-cycle-indices.json"], "Monthly SSN"), "dst": ([b+"/products/kyoto-dst.json"], "Kyoto Dst"), "xr": ([b+"/json/goes/primary/xrays-7-day.json", b+"/json/goes/primary/xrays-1-day.json"], "GOES X-ray"), "ev": ([b+"/json/edited_events.json"], "SWPC Events"), "pr": ([b+"/json/goes/primary/integral-protons-7-day.json"], "GOES Proton"), "el": ([b+"/json/goes/primary/integral-electrons-7-day.json"], "GOES Electron"), "ov": ([b+"/json/ovation_aurora_latest.json"], "OVATION aurora"), "fp": ([b+"/json/solar_probabilities.json"], "Solar probabilities")}
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = {k: ex.submit(fetch_first_available, u) for k, u in req_urls.items()}
        futs.update({k: ex.submit(fetch_optional, u, lbl) for k, (u, lbl) in opt_urls.items()})
        res = {k: f.result() for k, f in futs.items()}
    kp_df = to_swpc_df(res["kp"])
    kp_df["ts"] = pd.to_datetime(kp_df["time_tag"], utc=True); kp_df["date"] = kp_df["ts"].dt.strftime("%Y-%m-%d"); kp_df["Kp"] = pd.to_numeric(kp_df["Kp" if "Kp" in kp_df.columns else "kp"], errors="coerce"); kp_df["ap_est"] = kp_df["Kp"].round().clip(0, 9).map(KP_TO_AP)
    daily_kp = kp_df.groupby("date").agg(kp_max=("Kp", "max"), kp_mean=("Kp", "mean"), kp_std=("Kp", "std"), ap_daily=("ap_est", "mean")).reset_index().merge(kp_df.sort_values("ts").groupby("date")["Kp"].last().reset_index().rename(columns={"Kp": "kp_last_3h_mean"}), on="date", how="left")
    if res["kp1m"]:
        kp1m = pd.DataFrame(res["kp1m"]); kp1m["date"] = pd.to_datetime(kp1m["time_tag"], utc=True).dt.strftime("%Y-%m-%d"); kp1m["est_kp"] = pd.to_numeric(kp1m["estimated_kp" if "estimated_kp" in kp1m.columns else "kp"], errors="coerce"); daily_kp = daily_kp.merge(kp1m.groupby("date").agg(kp_1m_max=("est_kp", "max")).reset_index(), on="date", how="left")
    plasma_df = to_swpc_df(res["plasma"], {"proton_density": "density", "proton_speed": "speed", "proton_temperature": "temperature"})
    plasma_df["time_tag"] = pd.to_datetime(plasma_df["time_tag"], utc=True); plasma_df["date"] = plasma_df["time_tag"].dt.strftime("%Y-%m-%d")
    for col in ["density", "speed", "temperature"]: plasma_df[col] = pd.to_numeric(plasma_df[col], errors="coerce") if col in plasma_df.columns else np.nan
    plasma_df.loc[(plasma_df["speed"] < 180) | (plasma_df["speed"] > 2500), "speed"] = np.nan; plasma_df.loc[(plasma_df["density"] <= 0) | (plasma_df["density"] > 250), "density"] = np.nan; plasma_df.loc[(plasma_df["temperature"] <= 0) | (plasma_df["temperature"] > 1e7), "temperature"] = np.nan
    mag_df = to_swpc_df(res["mag"])
    mag_df["time_tag"] = pd.to_datetime(mag_df["time_tag"], utc=True); mag_df["date"] = mag_df["time_tag"].dt.strftime("%Y-%m-%d")
    for col in ["bx_gsm", "by_gsm", "bz_gsm", "bt"]: mag_df[col] = pd.to_numeric(mag_df[col], errors="coerce") if col in mag_df.columns else np.nan
    mag_df.loc[mag_df["bz_gsm"].abs() > 120, "bz_gsm"] = np.nan; mag_df["bt"] = mag_df["bt"].fillna(np.sqrt(mag_df["bx_gsm"]**2 + mag_df["by_gsm"]**2 + mag_df["bz_gsm"]**2))
    _ts = pd.DataFrame({"time_tag": pd.concat([plasma_df["time_tag"], mag_df["time_tag"]]).dropna().drop_duplicates().sort_values()}); _p = plasma_df.sort_values("time_tag"); _m = mag_df[["time_tag", "bx_gsm", "by_gsm", "bz_gsm", "bt"]].sort_values("time_tag"); sw = pd.merge_asof(pd.merge_asof(_ts, _p, on="time_tag", direction="nearest", tolerance=pd.Timedelta("5min")), _m, on="time_tag", direction="nearest", tolerance=pd.Timedelta("5min")).sort_values("time_tag"); sw["date"] = sw["time_tag"].dt.strftime("%Y-%m-%d")
    valid_mag = sw["bz_gsm"].notna(); sw["dt_min"] = sw["time_tag"].diff().dt.total_seconds().div(60.0).clip(lower=0.0, upper=15.0).fillna(1.0); sw["pressure"] = 1.6726e-6 * sw["density"] * (sw["speed"] ** 2); sw["dp_dt"] = sw["pressure"].diff().fillna(0.0) / sw["dt_min"].replace(0.0, 1.0)
    p_mag = ((sw["bt"] * 1e-9) ** 2) / (2.0 * 1.256637e-6); p_th = (sw["density"] * 1e6) * 1.380649e-23 * sw["temperature"]; sw["plasma_beta"] = np.where((p_mag > 0) & p_th.notna(), p_th / p_mag, np.nan)
    sw["bz_south"] = np.where(sw["bz_gsm"] < 0, -sw["bz_gsm"], 0.0); sw["bz_strong_s"] = np.where(valid_mag, (sw["bz_gsm"] <= -5.0).astype(float), np.nan)
    is_s = (sw["bz_gsm"] <= -3.0).fillna(False).to_numpy(); cs = np.cumsum(np.where(is_s, sw["dt_min"].to_numpy(), 0.0)); sw["south_streak"] = np.where(is_s, cs - np.maximum.accumulate(np.where(is_s, 0.0, cs)), 0.0)
    sw["electric"] = sw["speed"] * sw["bz_south"] * 1e-3; sw["coupling"] = sw["speed"] * (sw["bz_south"] ** 2); bt_perp = np.hypot(sw["by_gsm"].fillna(0.0), sw["bz_gsm"].fillna(0.0)); sin_h = np.abs(np.sin(np.arctan2(sw["by_gsm"].fillna(0.0), sw["bz_gsm"].fillna(0.0)) / 2.0)); sw["clock_s2"] = np.where(valid_mag, sin_h ** 2, np.nan)
    sw["newell"] = np.where(valid_mag & sw["speed"].notna(), (sw["speed"].clip(lower=0)**(4/3)) * (bt_perp**(2/3)) * (sin_h**(8/3)), np.nan); sw["akasofu"] = np.where(valid_mag & sw["speed"].notna(), sw["speed"].clip(lower=0) * (sw["bt"].fillna(0.0)**2) * (sin_h**4), np.nan); sw["bz_south_dt"] = sw["bz_south"] * sw["dt_min"]; sw["fast_wind_dt"] = np.where(sw["speed"] >= 500.0, sw["dt_min"], 0.0); sw["ma"] = np.where((sw["bt"] > 0.1) & sw["density"].notna() & sw["speed"].notna(), (sw["speed"] * np.sqrt(sw["density"].clip(lower=0.0))) / (21.812 * sw["bt"]), np.nan).clip(0.1, 100.0); sw["hr"] = sw["time_tag"].dt.floor("h"); hr_sd = sw.groupby(["date", "hr"])[["bx_gsm", "by_gsm", "bz_gsm"]].std(); hr_sb = np.sqrt((hr_sd**2).sum(axis=1, min_count=3)).groupby(level=0).mean().rename("imf_sigma_b_mean").reset_index()
    daily_sw = sw.groupby("date").agg(wind_mean=("speed", "mean"), wind_max=("speed", "max"), bz_mean=("bz_gsm", "mean"), bz_min=("bz_gsm", "min"), bz_south_frac=("bz_strong_s", "mean"), bz_south_int=("bz_south_dt", "sum"), bz_south_streak_mins=("south_streak", "max"), bt_mean=("bt", "mean"), bt_max=("bt", "max"), density_mean=("density", "mean"), density_max=("density", "max"), pressure_max=("pressure", "max"), dp_dt_max=("dp_dt", "max"), proton_temp_mean=("temperature", "mean"), plasma_beta_min=("plasma_beta", "min"), electric_max=("electric", "max"), coupling_mean=("coupling", "mean"), newell_mean=("newell", "mean"), newell_max=("newell", "max"), akasofu_mean=("akasofu", "mean"), fast_wind_hours=("fast_wind_dt", "sum"), clock_sin2_mean=("clock_s2", "mean"), alfven_mach_min=("ma", "min"), alfven_mach_mean=("ma", "mean")).reset_index().merge(hr_sb, on="date", how="left")
    daily_sw["fast_wind_hours"] /= 60.0; daily_sw["bz_south_int"] /= 60.0; _oh=daily_sw["date"].map(sw.groupby("date")["dt_min"].sum().div(60.0)); _sc=np.where((_oh>=6.0)&(_oh<22.0),24.0/_oh.clip(lower=6.0),1.0); daily_sw["fast_wind_hours"]=(daily_sw["fast_wind_hours"]*_sc).clip(upper=24.0); daily_sw["bz_south_int"]*=_sc
    flux_df = pd.DataFrame(res["flux"]); flux_df["date"] = pd.to_datetime(flux_df["time_tag"]).dt.strftime("%Y-%m-%d"); flux_df["flux"] = pd.to_numeric(flux_df["flux"], errors="coerce"); merged = daily_kp.merge(daily_sw, on="date", how="left").merge(flux_df.groupby("date").agg(solar_flux=("flux", "mean")).reset_index(), on="date", how="left"); merged["sunspots"] = np.nan
    if res["reg"]:
        reg_df = pd.DataFrame(res["reg"])
        if "observed_date" in reg_df.columns and "num_spots" in reg_df.columns: reg_df["date"] = pd.to_datetime(reg_df["observed_date"]).dt.strftime("%Y-%m-%d"); reg_df["num_spots"] = pd.to_numeric(reg_df["num_spots"], errors="coerce").fillna(0.0); merged["sunspots"] = merged["date"].map(reg_df.groupby("date")["num_spots"].sum().to_dict())
    if merged["sunspots"].isna().any() and res["ssn"]:
        ssn_df = pd.DataFrame(res["ssn"]); ssn_df["ym"] = ssn_df["time-tag"].astype(str).str.slice(0, 7); ssn_df["ssn"] = pd.to_numeric(ssn_df["ssn"], errors="coerce"); merged["sunspots"] = merged["sunspots"].fillna(merged["date"].str.slice(0, 7).map(ssn_df.dropna(subset=["ssn"]).set_index("ym")["ssn"].to_dict()))
    if res["dst"]:
        dst_df = to_swpc_df(res["dst"]); dst_df["ts"] = pd.to_datetime(dst_df["time_tag"], utc=True); dst_df["date"] = dst_df["ts"].dt.strftime("%Y-%m-%d"); dst_df["dst"] = pd.to_numeric(dst_df["dst"], errors="coerce"); d_dst = dst_df.sort_values("ts").groupby("date").agg(dst_min=("dst", "min"), dst_mean=("dst", "mean"), dst_last=("dst", "last")).reset_index(); d_dst["dst_recovery"] = d_dst["dst_last"] - d_dst["dst_min"]; merged = merged.merge(d_dst[["date", "dst_min", "dst_mean", "dst_recovery"]], on="date", how="left")
    if res["xr"]:
        xr_df = pd.DataFrame(res["xr"]); xr_df = xr_df[xr_df["energy"].astype(str).str.contains("0.1-0.8")] if "energy" in xr_df.columns else xr_df; xr_df["ts"] = pd.to_datetime(xr_df["time_tag"], utc=True); xr_df["date"] = xr_df["ts"].dt.strftime("%Y-%m-%d"); xr_df = xr_df.sort_values("ts"); xr_df["dt_m"] = xr_df["ts"].diff().dt.total_seconds().div(60.0).clip(lower=0.0, upper=10.0).fillna(1.0); xr_df["flux"] = pd.to_numeric(xr_df["flux"], errors="coerce").clip(lower=1e-9); xr_df["m_mins"] = np.where(xr_df["flux"] >= 1e-5, xr_df["dt_m"], 0.0); d_xr = xr_df.groupby("date").agg(xray_max=("flux", "max"), xray_mean=("flux", "mean"), flare_m_plus_mins=("m_mins", "sum")).reset_index(); d_xr["log_xray_max"] = np.log10(d_xr["xray_max"]); d_xr["log_xray_mean"] = np.log10(d_xr["xray_mean"]); merged = merged.merge(d_xr[["date", "log_xray_max", "log_xray_mean", "flare_m_plus_mins"]], on="date", how="left")
    if res["ev"]:
        ev_df = pd.DataFrame(res["ev"])
        if not ev_df.empty and "begin_datetime" in ev_df.columns: ev_df["date"] = pd.to_datetime(ev_df["begin_datetime"], utc=True, errors="coerce").dt.strftime("%Y-%m-%d"); ev_df["is_rb"] = ev_df.get("type", pd.Series("", index=ev_df.index)).astype(str).str.contains("RSP|II|IV", case=False, regex=True).astype(float); merged = merged.merge(ev_df.groupby("date").agg(radio_burst_count=("is_rb", "sum")).reset_index(), on="date", how="left")
    if res["pr"]:
        pr_df = pd.DataFrame(res["pr"]); pr_df = pr_df[pr_df["energy"].astype(str).str.contains("10 MeV|10MeV", regex=True)] if "energy" in pr_df.columns else pr_df; pr_df["date"] = pd.to_datetime(pr_df["time_tag"], utc=True).dt.strftime("%Y-%m-%d"); pr_df["flux"] = pd.to_numeric(pr_df["flux"], errors="coerce").clip(lower=1e-3); d_pr = pr_df.groupby("date").agg(p_max=("flux", "max")).reset_index(); d_pr["log_proton_10mev_max"] = np.log10(d_pr["p_max"]); merged = merged.merge(d_pr[["date", "log_proton_10mev_max"]], on="date", how="left")
    if res["el"]:
        el_df = pd.DataFrame(res["el"]); el_df = el_df[el_df["energy"].astype(str).str.contains("2 MeV|2MeV", regex=True)] if "energy" in el_df.columns else el_df; el_df["date"] = pd.to_datetime(el_df["time_tag"], utc=True).dt.strftime("%Y-%m-%d"); el_df["flux"] = pd.to_numeric(el_df["flux"], errors="coerce").clip(lower=1e-2); d_el = el_df.groupby("date").agg(e_max=("flux", "max")).reset_index(); d_el["log_electron_2mev_max"] = np.log10(d_el["e_max"]); merged = merged.merge(d_el[["date", "log_electron_2mev_max"]], on="date", how="left")
    if isinstance(res["ov"], dict):
        obs_t, coords = str(res["ov"].get("Observation Time", ""))[:10], res["ov"].get("coordinates", [])
        if obs_t and coords: merged.loc[merged["date"] == obs_t, "aurora_hemi_power_gw"] = round(float(np.sum([c[2] for c in coords if len(c) >= 3])) * 0.0025, 2)
    if res["fp"]:
        fp = pd.DataFrame(res["fp"])
        if not fp.empty and "date" in fp.columns: fp["date"] = pd.to_datetime(fp["date"]).dt.strftime("%Y-%m-%d"); fp["flare_m_prob"] = pd.to_numeric(fp.get("m_class_1_day", np.nan), errors="coerce") / 100.0; fp["flare_x_prob"] = pd.to_numeric(fp.get("x_class_1_day", np.nan), errors="coerce") / 100.0; merged = merged.merge(fp[["date", "flare_m_prob", "flare_x_prob"]].drop_duplicates("date"), on="date", how="left")
    return merged
def pull_noaa_benchmarks():
    kp_map, g1_map = {}, {}
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_kp = ex.submit(fetch_optional, ["https://services.swpc.noaa.gov/products/noaa-planetary-k-index-forecast.json"], "NOAA Kp forecast benchmark")
        f_sc = ex.submit(fetch_optional, ["https://services.swpc.noaa.gov/products/noaa-scales.json"], "NOAA scales benchmark")
        raw_kp, scales = f_kp.result(), f_sc.result()
    if raw_kp:
        fdf = to_swpc_df(raw_kp); fdf["forecast_date"] = pd.to_datetime(fdf["time_tag"], utc=True).dt.strftime("%Y-%m-%d"); fdf["kp"] = pd.to_numeric(fdf["kp"], errors="coerce"); kp_map = fdf.groupby("forecast_date")["kp"].max().to_dict()
        for d_str, k_val in kp_map.items():
            if pd.notna(k_val): g1_map[d_str] = round(float(np.clip((k_val - 2.5) / 3.5, 0.01, 0.95)), 2)
    if isinstance(scales, dict):
        for _, entry in scales.items():
            if isinstance(entry, dict) and "DateStamp" in entry and "G" in entry:
                ds_dt = pd.to_datetime(str(entry["DateStamp"]).strip(), errors="coerce"); ds = ds_dt.strftime("%Y-%m-%d") if pd.notna(ds_dt) else str(entry["DateStamp"]).strip()[:10]; g_b = entry["G"]; pm = pd.to_numeric(g_b.get("MinorProb", np.nan), errors="coerce"); pj = pd.to_numeric(g_b.get("MajorProb", np.nan), errors="coerce")
                if pd.notna(pm) or pd.notna(pj): g1_map[ds] = round(float(np.nan_to_num(pm) + np.nan_to_num(pj)) / 100.0, 4)
    return kp_map, g1_map
def update_dataset():
    hist = pd.read_csv(DATASET_CSV) if os.path.exists(DATASET_CSV) else (pd.read_csv(SEED_CSV) if os.path.exists(SEED_CSV) else pd.DataFrame(columns=['date'] + FEATURE_COLS + ['storm', 'forecast_date']))
    hist['date'] = hist['date'].astype(str)
    hist = backfill_omni2_daily(hist)
    realtime = pull_noaa_realtime()
    kp_map, g1_map = pull_noaa_benchmarks()
    realtime['date'] = realtime['date'].astype(str)
    combined = realtime.drop_duplicates('date', keep='last').set_index('date').combine_first(hist.drop_duplicates('date', keep='last').set_index('date')).reset_index().sort_values('date').reset_index(drop=True)
    for col in ["sunspots", "solar_flux"]: combined[col] = pd.to_numeric(combined[col], errors="coerce").ffill()
    for col in ["wind_mean", "wind_max", "bz_mean", "bz_min", "density_mean", "density_max", "pressure_max", "electric_max", "coupling_mean"]: combined[col] = pd.to_numeric(combined[col], errors="coerce")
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
    combined['kp_rec_max_26_28'] = combined['kp_max'].shift(26).rolling(3, min_periods=1).max().fillna(combined['kp_27_days_ago'])
    combined['kp_change'] = combined['kp_max'].diff().fillna(0.0)
    is_st = (combined['kp_max'] >= 5.0).astype(int)
    combined['storm_streak_days'] = is_st.groupby((is_st == 0).cumsum()).cumsum()
    st_idx = np.where(is_st == 1, np.arange(len(combined)), np.nan)
    last_st = pd.Series(st_idx).ffill()
    combined['days_since_last_storm'] = (np.arange(len(combined)) - last_st).fillna(30.0).clip(upper=60.0)
    combined['wind_change'] = combined['wind_max'].diff().fillna(0.0)
    combined['wind_avg_3'] = combined['wind_max'].rolling(3, min_periods=1).mean()
    combined['wind_27_days_ago'] = combined['wind_max'].shift(27).fillna(combined['wind_max'])
    combined['bz_27_days_ago'] = combined['bz_min'].shift(27).fillna(combined['bz_min'])
    t_exp = np.where(combined['wind_mean'] < 500.0, (0.031 * combined['wind_mean'] - 5.1) ** 2 * 1e3, (0.51 * combined['wind_mean'] - 142.0) * 1e3)
    combined['temp_ratio_exp'] = combined['proton_temp_mean'] / np.clip(t_exp, 1e4, None)
    combined['newell_avg_2'] = combined['newell_mean'].rolling(2, min_periods=1).mean()
    combined['newell_sum_3d'] = combined['newell_mean'].rolling(3, min_periods=1).sum()
    combined['bz_south_int_2d'] = combined['bz_south_int'].rolling(2, min_periods=1).sum()
    combined['coupling_trend'] = combined['coupling_mean'] - combined['coupling_mean'].rolling(3, min_periods=1).mean()
    combined['density_spike'] = combined['density_max'] / combined['density_mean'].replace(0.0, np.nan)
    combined['dst_change'] = combined['dst_min'].diff()
    combined['log_xray_lag1'] = combined['log_xray_max'].shift(1)
    doy = dt_idx.dt.day_of_year.astype(float)
    combined['sin_doy'] = np.sin(2.0 * np.pi * doy / 365.25)
    combined['cos_doy'] = np.cos(2.0 * np.pi * doy / 365.25)
    combined['semiannual_rm'] = np.cos(4.0 * np.pi * (doy - 80.0) / 365.25)
    combined['cme_transit_hours'] = 1.5e8 / (combined['wind_max'].clip(lower=200.0) * 3600.0)
    combined['shock_proxy'] = (combined['wind_max'] - combined['wind_mean']).clip(lower=0.0) * combined['density_spike'].fillna(1.0)
    combined['bz_min_2d'] = combined['bz_min'].rolling(2, min_periods=1).min()
    combined['alfven_shock_idx'] = combined['wind_change'].clip(lower=0.0) * np.sqrt(combined['density_max'].clip(lower=0.1))
    combined['kp_momentum_3d'] = combined['kp_max'] - combined['kp_avg_7']
    combined['dst_min_2d'] = combined['dst_min'].rolling(2, min_periods=1).min()
    combined['next_kp_max'] = combined['kp_max'].shift(-1)
    td_u = datetime.now(timezone.utc).strftime('%Y-%m-%d'); combined['storm'] = np.where((combined['forecast_date'].astype(str) < td_u) & combined['next_kp_max'].notna(), (combined['next_kp_max'] >= 5.0).astype(float), np.nan)
    combined = merge_nasa_donki(merge_gfz_hp30(combined.drop(columns=['next_kp_max', 'bz_south_2d_sum', 'newell_2d_sum'], errors='ignore')))
    for zc in ['donki_cme_arrival_prob','donki_cme_max_speed','donki_enlil_kp_max']:
      if zc in combined.columns: combined[zc] = pd.to_numeric(combined[zc], errors='coerce').fillna(0.0)
    combined['wind_rec_max_26_28'] = combined['wind_max'].shift(26).rolling(3, min_periods=1).max().fillna(combined['wind_27_days_ago'])
    combined['newell_rec_max_26_28'] = combined['newell_mean'].shift(26).rolling(3, min_periods=1).max().fillna(combined['newell_mean'])
    combined['kp_rec_max_53_55'] = combined['kp_max'].shift(53).rolling(3, min_periods=1).max().fillna(combined['kp_rec_max_26_28'])
    combined['wind_rec_max_53_55'] = combined['wind_max'].shift(53).rolling(3, min_periods=1).max().fillna(combined['wind_rec_max_26_28'])
    combined['flux_x_wind'] = combined['solar_flux'] * combined['wind_max'] / 1000.0
    combined['flux_x_bz'] = combined['solar_flux'] * combined['bz_min'] / 100.0
    feat_only = [c for c in FEATURE_COLS if c in combined.columns]
    na_s = combined[feat_only].isna().sum().sort_values(ascending=False)
    high_na = [f'{k}({v/len(combined):.0%})' for k, v in na_s.items() if v / len(combined) > 0.40] or 'none'
    top_s = ', '.join(f'{k}:{int(v)}' for k, v in na_s.head(5).items() if v > 0) or 'none'
    print(f'[NaN AUDIT] Feature NaNs: {int(na_s.sum())} | Top: {top_s} | >40% NaN: {high_na}')
    stale = [c for c in ['wind_max','bz_min'] if c in combined.columns and len(combined) >= 3 and combined[c].tail(3).nunique(dropna=False) == 1]
    if stale: print(f'[STALE FEED] 3+ identical recent days in: {stale}')
    combined.to_csv(DATASET_CSV, index=False)
    return combined, (kp_map, g1_map)
def compute_ece(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        hi = y_prob <= bins[i + 1] if i == n_bins - 1 else y_prob < bins[i + 1]
        mask = (y_prob >= bins[i]) & hi
        if np.any(mask): ece += np.abs(np.mean(y_true[mask]) - np.mean(y_prob[mask])) * (np.sum(mask) / len(y_true))
    return float(ece)
class DropEmpty(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        X = X if hasattr(X, 'columns') else pd.DataFrame(X)
        self.cols_ = [c for c in X.columns if pd.to_numeric(X[c], errors='coerce').notna().sum() >= 10 and pd.to_numeric(X[c], errors='coerce').nunique(dropna=True) >= 3]
        return self
    def transform(self, X):
        X = X if hasattr(X, 'columns') else pd.DataFrame(X)
        return X[self.cols_] if self.cols_ else X.iloc[:, :1].fillna(0.0)

def fit_fold_models(X_tr, y_tr, X_va, et_jobs=-1):
    m_hgb = make_pipeline(DropEmpty(), HistGradientBoostingClassifier(max_iter=300, learning_rate=0.02, max_leaf_nodes=10, min_samples_leaf=50, l2_regularization=10.0, max_features=0.6, random_state=42))
    m_hgb.fit(X_tr, y_tr); p_h = m_hgb.predict_proba(X_va)[:, 1]
    imp = SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=True); X_tr_i = imp.fit_transform(X_tr); X_va_i = imp.transform(X_va)
    m_et = ExtraTreesClassifier(n_estimators=350, max_depth=12, min_samples_leaf=6, max_features=0.35, random_state=42, n_jobs=et_jobs); m_et.fit(X_tr_i, y_tr); p_e = m_et.predict_proba(X_va_i)[:, 1]
    m_lr = make_pipeline(RobustScaler(quantile_range=(5.0, 95.0)), LogisticRegression(C=0.05, max_iter=1000, random_state=42)); m_lr.fit(X_tr_i, y_tr); p_l = m_lr.predict_proba(X_va_i)[:, 1]
    return (m_hgb, imp, m_et, m_lr), (p_h, p_e, p_l)
def optimize_blend_weights(y_true, p_list):
    P = np.column_stack(p_list)
    def loss(w):
        w = w / np.sum(w)
        return brier_score_loss(y_true, P @ w)
    res = minimize(loss, np.array([0.34, 0.33, 0.33]), bounds=[(0.01, 1.0), (0.01, 1.0), (0.01, 1.0)])
    w = res.x / np.sum(res.x)
    return tuple(float(round(x, 4)) for x in w)
def render_charts(df, forecasts_all, metrics, y_val, val_probs, oof_series=None):
    obs_aligned = df[['forecast_date', 'wind_max', 'bz_min', 'dst_min']].drop_duplicates(subset=['forecast_date'], keep='last').copy()
    obs_actual_kp = df[['date', 'kp_max']].drop_duplicates(subset=['date'], keep='last').rename(columns={'date': 'forecast_date'})
    _end = pd.to_datetime(forecasts_all['forecast_date']).max(); _today_utc = pd.Timestamp.now('UTC').strftime('%Y-%m-%d'); _prosp = forecasts_all[forecasts_all['probability'].notna() & (forecasts_all['forecast_date'].astype(str) >= _today_utc)]; _n_fc = int(len(_prosp)); _win_days = max(14, min(30, _n_fc * 7 + 7)); _cal = pd.DataFrame({'forecast_date': pd.date_range(_end - pd.Timedelta(days=_win_days - 1), _end, freq='D').strftime('%Y-%m-%d')}); merged = _cal.merge(forecasts_all.drop_duplicates('forecast_date', keep='last'), on='forecast_date', how='left').merge(obs_aligned, on='forecast_date', how='left').merge(obs_actual_kp, on='forecast_date', how='left')
    if oof_series is not None:
        merged['oof_prob'] = merged['forecast_date'].map(oof_series)
    dates = pd.to_datetime(merged['forecast_date'])
    fig, axes = plt.subplots(3, 1, figsize=(12.8, 10.6), sharex=True, gridspec_kw={'hspace': 0.46})
    fig.patch.set_facecolor('#0d1117')
    for ax in axes:
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='#c9d1d9', labelsize=8.5)
        ax.grid(True, linestyle=':', alpha=0.22, color='#8b949e')
        for spine in ax.spines.values(): spine.set_color('#30363d')
    probs_pct = merged['probability'] * 100.0
    mod_thr = float(metrics.get('optimal_threshold', 0.15)) * 100.0
    if 'oof_prob' in merged.columns and merged['oof_prob'].notna().any():
        axes[0].plot(dates, pd.to_numeric(merged['oof_prob'], errors='coerce') * 100.0, color='#d2a8ff', linestyle='--', marker='s', markersize=4, linewidth=1.8, alpha=0.82, zorder=2, label='Causal OOF Prob (%)')
    axes[0].plot(dates, probs_pct, color='#58a6ff', marker='o', markersize=5.5, linewidth=2, zorder=3, label='Ensemble Storm Prob (%)')
    axes[0].fill_between(dates, probs_pct, color='#58a6ff', alpha=0.18)
    if 'noaa_swpc_g1_prob' in merged.columns and merged['noaa_swpc_g1_prob'].notna().any():
        axes[0].plot(dates, merged['noaa_swpc_g1_prob'] * 100.0, color='#79c0ff', linestyle=':', marker='d', markersize=4, linewidth=1.4, label='NOAA SWPC G1+ Prob (%)')
    axes[0].axhline(mod_thr, color='#d29922', linestyle='--', linewidth=1, label=f'Alert Thr ({mod_thr:.1f}%)')
    axes[0].axhline(50.0, color='#f85149', linestyle='--', linewidth=1, label='High (50%)')
    storm_hits = merged[merged['actual_storm'] == 1.0]
    if not storm_hits.empty:
        axes[0].scatter(pd.to_datetime(storm_hits['forecast_date']), storm_hits['probability'] * 100.0, color='#f85149', marker='*', s=135, zorder=5, label='Verified Storm (Kp >= 5)')
    axes[0].set_ylim(0, min(105.0, max(25.0, float(probs_pct.max()) * 1.25)))
    latest = merged.dropna(subset=['probability']).iloc[-1]
    sub = f"Latest ({latest['forecast_date']}): {latest['probability']:.1%} [{latest['risk_level']}]  |  OOF AUC: {metrics['roc_auc']:.3f}  |  PR-AUC: {metrics['avg_precision']:.3f}  |  BSS: {metrics['brier_skill_score']:+.3f}  |  ECE: {metrics['ece']:.3f}"
    axes[0].set_title(f'{_win_days}-Day Geomagnetic Storm Forecast & Solar Wind Drivers\n{sub}', color='#f0f6fc', fontsize=10.5, fontweight='bold', pad=26)
    axes[0].set_ylabel('Storm Prob (%)', color='#c9d1d9'); axes[0].text(0.99, 0.94, 'Target: Next-Day Kp >= 5.0 (G1+)', transform=axes[0].transAxes, ha='right', va='top', color='#8b949e', fontsize=8)
    axes[0].legend(loc='lower left', bbox_to_anchor=(0.0, 1.01), frameon=False, labelcolor='#c9d1d9', fontsize=8, ncol=5)
    valid_kp = merged[merged['kp_max'].notna()]
    bar_colors = ['#f85149' if k >= 5.0 else '#3fb950' for k in valid_kp['kp_max']]
    axes[1].bar(pd.to_datetime(valid_kp['forecast_date']), valid_kp['kp_max'], color=bar_colors, alpha=0.88, width=0.62, label='Observed Daily Max Kp')
    axes[1].axhline(5.0, color='#f85149', linestyle='--', linewidth=1, label='G1 Storm Threshold (Kp 5.0)')
    axes[1].set_ylim(0, 9.5)
    axes[1].set_ylabel('Observed Kp Max (0-9)', color='#c9d1d9'); axes[1].set_title('Observed Daily Max Planetary K-Index (Kp, 0-9 Scale)', color='#f0f6fc', fontsize=9.2, fontweight='bold', loc='left', pad=20)
    axes[1].legend(loc='lower left', bbox_to_anchor=(0.0, 1.01), frameon=False, labelcolor='#c9d1d9', fontsize=8, ncol=2)
    l1 = axes[2].plot(dates, merged['wind_max'], color='#a371f7', marker='o', markersize=4.5, linewidth=1.8, label='Prior-Day Max Wind (km/s)')
    axes[2].set_ylabel('Max Wind Speed (km/s)', color='#a371f7'); axes[2].set_xlabel('Forecast Target Date (UTC)', color='#c9d1d9'); axes[2].set_title('Prior-Day Solar Wind Speed (km/s) & Min IMF Bz (nT)', color='#f0f6fc', fontsize=9.2, fontweight='bold', loc='left', pad=20)
    axes[2].set_ylim(250, max(750.0, float(merged['wind_max'].dropna().max()) * 1.12) if merged['wind_max'].notna().any() else 800)
    ax2b = axes[2].twinx()
    ax2b.spines['top'].set_visible(False)
    ax2b.spines['right'].set_color('#ffa657')
    l2 = ax2b.plot(dates, merged['bz_min'], color='#ffa657', linestyle='--', marker='s', markersize=4.5, linewidth=1.6, label='Prior-Day Min Bz (nT)')
    l3 = ax2b.axhline(-5.0, color='#f85149', linestyle=':', linewidth=1.2, label='Southward IMF Trigger (-5 nT)')
    ax2b.fill_between(dates, merged['bz_min'], -5.0, where=(merged['bz_min'] < -5.0), color='#f85149', alpha=0.22)
    bz_low = float(merged['bz_min'].dropna().min()) if merged['bz_min'].notna().any() else -10.0
    ax2b.set_ylim(min(-12.0, bz_low * 1.2), 10.0)
    ax2b.set_ylabel('Min IMF Bz (nT, <0=South)', color='#ffa657')
    ax2b.tick_params(colors='#ffa657', labelsize=8.5)
    lines = l1 + l2 + [l3]
    axes[2].legend(lines, [ln.get_label() for ln in lines], loc='lower left', bbox_to_anchor=(0.0, 1.01), frameon=False, labelcolor='#c9d1d9', fontsize=8, ncol=3)
    loc = mdates.AutoDateLocator(minticks=6, maxticks=12)
    axes[2].xaxis.set_major_locator(loc)
    axes[2].xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    for ax in axes[:2]: ax.label_outer()
    fig.text(0.5, 0.01, f'What this shows: Daily ensemble G1+ storm odds (Kp>=5.0), observed Kp (0-9), and prior-day wind (km/s) & Bz (nT).\nBands: LOW (<{mod_thr:.1f}%), MODERATE ({mod_thr:.1f}%-49.9%), HIGH (>=50%). Wind >500 km/s + Bz <-5 nT raises risk.', ha='center', va='bottom', color='#8b949e', fontsize=8.2); fig.subplots_adjust(bottom=0.11); fig.savefig(CHART_PNG, dpi=200, bbox_inches='tight', pad_inches=0.25, facecolor=fig.get_facecolor())
    plt.close(fig)
    fig2, (ax_r, ax_c) = plt.subplots(1, 2, figsize=(12.2, 5.6))
    fig2.patch.set_facecolor('#0d1117')
    for ax in (ax_r, ax_c):
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='#c9d1d9', labelsize=8.5)
        ax.grid(True, linestyle=':', alpha=0.22, color='#8b949e')
        for spine in ax.spines.values(): spine.set_color('#30363d')
    fpr, tpr, _ = roc_curve(y_val, val_probs)
    _aud = _LAST_AUDIT.get('summary', {}); _aci = _aud.get('roc_auc_ci95'); _bci = _aud.get('bss_ci95'); _at = f' [{_aci[0]:.3f}-{_aci[1]:.3f}]' if _aci and _aci[0] is not None else ''; _bt = f' [{_bci[0]:+.3f},{_bci[1]:+.3f}]' if _bci and _bci[0] is not None else ''; ax_r.plot(fpr, tpr, color='#58a6ff', linewidth=2, label=f'Causal OOF ROC (AUC={metrics["roc_auc"]:.3f}{_at})')
    ax_r.plot([0, 1], [0, 1], color='#8b949e', linestyle='--', linewidth=1, label='Random Baseline')
    ax_r.set_title('Causal Nested OOF ROC (gap=1d, 95% CI)', color='#f0f6fc', fontsize=10, fontweight='bold')
    ax_r.set_xlabel('False Positive Rate (0-1, unitless)', color='#c9d1d9')
    ax_r.set_ylabel('True Positive Rate / Recall (0-1)', color='#c9d1d9')
    ax_r.legend(loc='lower right', frameon=False, labelcolor='#c9d1d9', fontsize=8.5)
    n_b = min(8, max(2, len(np.unique(val_probs))))
    prob_true, prob_pred = calibration_curve(y_val, val_probs, n_bins=n_b, strategy='uniform')
    ax_c.plot(prob_pred * 100.0, prob_true * 100.0, color='#3fb950', marker='o', linewidth=2, label=f'Causal Ensemble (ECE={metrics["ece"]:.3f}, BSS={metrics["brier_skill_score"]:+.3f}{_bt})')
    ax_c.plot([0, 100], [0, 100], color='#8b949e', linestyle='--', linewidth=1, label='Perfect Calibration (y=x)')
    ax_c.set_title('Probability Reliability Curve', color='#f0f6fc', fontsize=10, fontweight='bold')
    ax_c.set_xlabel('Mean Predicted Storm Probability (%)', color='#c9d1d9'); ax_c.set_xlim(0, 100)
    ax_c.set_ylabel('Observed Storm Frequency (%)', color='#c9d1d9'); ax_c.set_ylim(0, 100)
    ax_c.legend(loc='lower right', frameon=False, labelcolor='#c9d1d9', fontsize=8.2)
    plt.tight_layout()
    fig2.text(0.5, 0.01, 'What this shows: Out-of-fold validation (Kp>=5.0). Left: storm vs. quiet separation (higher ROC-AUC = stronger ranking).\nRight: calibration accuracy; points near diagonal mean predicted % matches actual storm rate (lower ECE better; BSS>0 beats climatology).', ha='center', va='bottom', color='#8b949e', fontsize=8.2); fig2.subplots_adjust(bottom=0.22); fig2.savefig(DIAG_PNG, dpi=200, bbox_inches='tight', pad_inches=0.25, facecolor=fig2.get_facecolor())
    plt.close(fig2)
    print('Saved operational and diagnostic charts:', CHART_PNG, DIAG_PNG)


def render_extra_charts(df, metrics, y_val, val_probs, active_cols=None, X_fit=None, y_fit=None):
    yt = np.asarray(y_val, dtype=int)
    yp = np.asarray(val_probs, dtype=float)
    pr, rc, th = precision_recall_curve(yt, yp)
    dn = pr[:-1] + rc[:-1]
    f1 = np.where(dn > 0, 2 * pr[:-1] * rc[:-1] / dn, 0.0)
    thr = float(metrics.get("optimal_threshold", 0.15))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.2, 5.6))
    fig.patch.set_facecolor("#0d1117")
    for ax in (a1, a2):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9", labelsize=8.5)
        ax.grid(True, ls=":", alpha=0.22, color="#8b949e")
        for sp in ax.spines.values(): sp.set_color("#30363d")
    pa = metrics.get("avg_precision", 0.0)
    a1.plot(rc * 100.0, pr * 100.0, color="#58a6ff", lw=2, label=f"PR-AUC = {pa:.3f}"); a1.axhline(float(yt.mean()) * 100.0, color="#8b949e", ls="--", lw=1, label=f"Base Rate ({yt.mean()*100:.1f}%)")
    a1.set_title("Precision-Recall Curve (Kp >= 5.0)", color="#f0f6fc", fontsize=10, fontweight="bold")
    a1.set_xlabel("Recall / Storms Caught (%)", color="#c9d1d9"); a1.set_ylabel("Precision / True-Alarm Rate (%)", color="#c9d1d9")
    a1.set_xlim(0, 100); a1.set_ylim(0, 100)
    a1.legend(loc="upper right", frameon=False, labelcolor="#c9d1d9", fontsize=8.5)
    if len(th) > 0:
        a2.plot(th * 100.0, f1, color="#3fb950", lw=2)
        a2.axvline(thr * 100.0, color="#d29922", ls="--", lw=1.2, label=f"Alert Thr ({thr*100:.1f}%)")
        a2.axvline(50.0, color="#f85149", ls="--", lw=1.2, label="High Risk (50%)")
        if len(f1) > 0:
            bi = int(np.nanargmax(f1))
            a2.scatter([th[bi] * 100.0], [f1[bi]], color="#ffd33d", s=45, zorder=5, label=f"Best F1={f1[bi]:.2f} @ {th[bi]*100:.1f}%")
            a2.legend(loc="upper right", frameon=False, labelcolor="#c9d1d9", fontsize=8.5)
        a2.set_title("F1 vs. Probability Threshold", color="#f0f6fc", fontsize=10, fontweight="bold")
        a2.set_xlabel("Alert Probability Cutoff (%)", color="#c9d1d9"); a2.set_ylabel("F1 Score (0-1, unitless)", color="#c9d1d9")
        a2.set_xlim(0, 80)
    fig.tight_layout()
    fig.text(0.5, 0.01, "What this shows: Left compares storms caught (Recall %) vs. true-alarm rate (Precision %) against base rate.\nRight plots F1 (0-1) across cutoffs (%): gold = active MODERATE alert cutoff, red = HIGH risk (>=50%).", ha="center", va="bottom", color="#8b949e", fontsize=8.2); fig.subplots_adjust(bottom=0.22); fig.savefig(PR_PNG, dpi=200, bbox_inches='tight', pad_inches=0.25, facecolor=fig.get_facecolor())
    plt.close(fig)
    cols = [c for c in (active_cols or []) if c in df.columns]
    if X_fit is not None and y_fit is not None and len(cols) > 0:
        if _LAST_AUDIT.get("last_models") is not None and len(_LAST_AUDIT.get("last_va", [])) > 0:
            mh, mi, me, ml = _LAST_AUDIT["last_models"]; me.n_jobs = -1
            vi, lw, lc = _LAST_AUDIT["last_va"], _LAST_AUDIT["last_w"], _LAST_AUDIT["last_cal"]
            Xv, yv = X_fit[cols].iloc[vi].copy(), np.asarray(y_fit, dtype=int)[vi]
            def _pe(Z): Zi = mi.transform(Z); return apply_platt_logit(lc, lw[0]*mh.predict_proba(Z)[:,1] + lw[1]*me.predict_proba(Zi)[:,1] + lw[2]*ml.predict_proba(Zi)[:,1])
            b0, rng, imps = float(brier_score_loss(yv, _pe(Xv))), np.random.default_rng(42), {}
            for c in cols:
                ds = []
                for _ in range(2): Xp = Xv.copy(); Xp[c] = rng.permutation(Xp[c].to_numpy()); ds.append(float(brier_score_loss(yv, _pe(Xp))) - b0)
                imps[c] = max(0.0, float(np.mean(ds))) * 1000.0
            sc, imp_lbl = pd.Series(imps).sort_values().tail(15), "Out-of-Sample Perm dBrier (x1e-3)"
            _fi = pd.DataFrame({"run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "feature": sc.index[::-1], "perm_dbrier_1e3": sc.values[::-1]}); _fip = os.path.join(STATS_DIR, "feature_importance_history_db.csv"); _fi.to_csv(_fip, mode="a", header=not os.path.exists(_fip), index=False)
        else:
            imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(X_fit[cols])
            et = ExtraTreesClassifier(n_estimators=200, max_depth=12, min_samples_leaf=6, max_features=0.35, random_state=42, n_jobs=1).fit(imp.transform(X_fit[cols]), np.asarray(y_fit, dtype=int))
            sc, imp_lbl = pd.Series(et.feature_importances_, index=cols).sort_values().tail(15) * 100.0, "Split Importance (% of Total)"
        fig2, (b1, b2) = plt.subplots(1, 2, figsize=(13.4, 6.2), gridspec_kw={"width_ratios": [1.2, 1]})
        fig2.patch.set_facecolor("#0d1117")
        for ax in (b1, b2):
            ax.set_facecolor("#161b22")
            ax.tick_params(colors="#c9d1d9", labelsize=8.5)
            for sp in ax.spines.values(): sp.set_color("#30363d")
        b1.grid(True, ls=":", alpha=0.22, color="#8b949e")
        b1.barh([c + ' [' + next((u for k,u in (('frac','0-1'),('mins','min'),('hours','h'),('days','days'),('pressure','nPa'),('electric','mV/m'),('prob','%'),('speed','km/s'),('wind','km/s'),('bz','nT'),('bt','nT'),('dst','nT'),('kp','0-9'),('hp30','0-9'),('f107','sfu'),('flux','sfu'),('xray','W/m2'),('temp','K'),('proton','pfu'),('electron','efu'),('aurora','GW'),('dens','p/cm3'),('cme','km/s')) if k in c.lower()), 'idx') + ']' for c in sc.index], sc.values, color='#58a6ff'); b1.set_xlabel(imp_lbl, color='#c9d1d9')
        b1.set_title("Top 15 Ensemble Drivers (Out-of-Sample)", color="#f0f6fc", fontsize=10, fontweight="bold")
        hm_c = ["kp_max", "wind_max", "bz_min", "hp30_max"]
        hm_c = [c for c in hm_c if c in df.columns]
        rec = df.sort_values("date").tail(14).copy()
        if len(hm_c) > 0 and not rec.empty:
            hist_m = df[hm_c].apply(pd.to_numeric, errors="coerce"); raw_m = rec[hm_c].apply(pd.to_numeric, errors="coerce")
            if "bz_min" in raw_m: hist_m["bz_min"] = (-hist_m["bz_min"]).clip(lower=0.0); raw_m["bz_min"] = (-raw_m["bz_min"]).clip(lower=0.0)
            q95 = hist_m.quantile(0.95).replace(0.0, np.nan).fillna(1.0)
            norm_v = (raw_m / q95).clip(0.0, 1.5).to_numpy().T
            im = b2.imshow(norm_v, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=1.2)
            b2.set_yticks(range(len(hm_c)))
            b2.set_yticklabels([{'kp_max':'Max Kp (0-9)','wind_max':'Max Wind (km/s)','bz_min':'South Bz (-nT)','hp30_max':'Max Hp30 (0-9)'}.get(c, c) for c in hm_c]); b2.set_xlabel('Date (MM-DD, UTC)', color='#c9d1d9')
            xt = list(range(len(rec)))
            xl = [str(x)[5:] for x in rec["date"]]
            b2.set_xticks(xt[::2])
            b2.set_xticklabels([xl[i] for i in xt[::2]], rotation=35, ha="right")
            for r_i in range(norm_v.shape[0]):
                for c_i in range(norm_v.shape[1]):
                    b2.text(c_i, r_i, f"{norm_v[r_i, c_i]:.1f}" if np.isfinite(norm_v[r_i, c_i]) else "N/A", ha="center", va="center", color="#0d1117" if (np.isfinite(norm_v[r_i, c_i]) and norm_v[r_i, c_i] <= 0.65) else "#f0f6fc", fontsize=6.5, fontweight="bold")
            b2.set_title("14-Day Intensity (x All-Time 95th Pct)", color="#f0f6fc", fontsize=10, fontweight="bold")
            cb = fig2.colorbar(im, ax=b2, fraction=0.046, pad=0.03); cb.set_label('Intensity (x 95th Pct)', color='#c9d1d9', fontsize=8.5); cb.ax.tick_params(colors='#c9d1d9', labelsize=8)
        plt.tight_layout()
        fig2.text(0.5, 0.01, 'What this shows: Left ranks top 15 ensemble drivers by out-of-sample permutation dBrier (x1e-3) with units.\nRight shows 14-day driver intensity scaled to all-time 95th pct (1.0 = top 5%; South Bz inverted to +nT).', ha='center', va='bottom', color='#8b949e', fontsize=8.2); fig2.subplots_adjust(bottom=0.19); fig2.savefig(DRV_PNG, dpi=200, bbox_inches="tight", pad_inches=0.25, facecolor=fig2.get_facecolor())
        plt.close(fig2)
    print("Saved extra charts:", PR_PNG, DRV_PNG)


def update_readme(latest, metrics, thr):
    rd_path = os.path.join(BASE_DIR,"README.md")
    if not os.path.exists(rd_path): return
    txt = open(rd_path,encoding="utf-8").read()
    f_d = str(latest["forecast_date"])
    pr = float(latest["probability"])
    g2 = float(latest.get("g2_probability", 0.0)); ekp = float(latest.get("expected_kp_max", 0.0))
    rk = str(latest["risk_level"])
    upd = str(latest.get("updated_utc", datetime.now(timezone.utc) .strftime("%Y-%m-%dT%H:%M:%SZ")))
    live_s = ""
    if os.path.exists(FORECASTS_CSV):
        try:
            fc = pd.read_csv(FORECASTS_CSV)
            _ut = pd.to_datetime(fc.get("updated_utc"), utc=True, errors="coerce"); _ft = pd.to_datetime(fc["forecast_date"], utc=True, errors="coerce"); v = fc[_ut < _ft].dropna(subset=["actual_storm", "probability", "noaa_swpc_g1_prob"])
            if len(v) >= 30:
                bm = brier_score_loss( v["actual_storm"],v["probability"])
                bn = brier_score_loss( v["actual_storm"],v["noaa_swpc_g1_prob"])
                live_s = f"\n- **Live Head-to-Head ({len(v)}d Brier):** Model `{bm:.4f}` vs. NOAA SWPC `{bn:.4f}`"
        except Exception: pass
    block = f"<!-- LIVE_FORECAST_START -->\n### Latest Operational Forecast (`{f_d}`)\n- **Storm Probability (`Kp >= 5.0`):** `{pr:.2%}` (**{rk}** | Alert Thr: `{thr:.1%}`) | **G2+:** `{g2:.2%}` | **Exp Kp:** `{ekp:.2f}`\n- **Strictly Causal Nested OOF:** ROC-AUC `{metrics['roc_auc']:.3f}` | PR-AUC `{metrics['avg_precision']:.3f}` | BSS `{metrics['brier_skill_score']:+.3f}` | ECE `{metrics['ece']:.3f}`{live_s}\n- **Last Updated (UTC):** `{upd}`\n<!-- LIVE_FORECAST_END -->"
    s_t = "<!-- LIVE_FORECAST_START -->"
    e_t = "<!-- LIVE_FORECAST_END -->"
    if s_t in txt and e_t in txt:
        txt=re.sub(s_t+".*?"+e_t,block,txt,flags=re.S)
    else: txt = txt.rstrip()+"\n\n"+block+"\n"
    open(rd_path,"w",encoding="utf-8").write(txt)

def send_alerts(latest, thr):
    rk = str(latest["risk_level"])
    f_d = str(latest["forecast_date"])
    pr = float(latest["probability"])
    g2 = float(latest.get("g2_probability", 0.0)); ekp = float(latest.get("expected_kp_max", 0.0))
    ng = latest.get("noaa_swpc_g1_prob",np.nan)
    nt = f" | NOAA G1+: {float(ng):.1%}" if pd.notna(ng) else ""
    trig = (pr>=thr) or (rk in ("MODERATE","HIGH"))
    ti = f"Space Weather Alert: {rk} Storm Risk ({pr:.1%}) for {f_d}"
    bd = f"Forecast Date: {f_d} | Risk: {rk} | Ensemble Prob: {pr:.2%} (Thr: {thr:.1%}, Kp >= 5.0) | G2+: {g2:.2%} | ExpKp: {ekp:.2f}{nt}"
    gh = os.environ.get("GITHUB_OUTPUT")
    if gh:
        with open(gh,"a") as f:
            f.write(f"alert_triggered={str(trig).lower()}"+chr(10)+f"alert_title={ti}"+chr(10)+f"alert_body={bd}"+chr(10))
    wh=os.environ.get("ALERT_WEBHOOK_URL","").strip()
    if trig and wh:
        st_p=os.path.join(STATS_DIR,"last_alert.json")
        rnk={"LOW":0,"MODERATE":1,"HIGH":2}
        if os.path.exists(st_p):
            try:
                pv=json.load(open(st_p,encoding="utf-8"))
                if pv.get("forecast_date")==f_d and rnk.get(rk,0)<=rnk.get(pv.get("risk_level"),0):
                    print("Alert already sent:",f_d,rk); return
            except Exception: pass
        if "ntfy.sh" in wh or "/ntfy" in wh:
            po="urgent" if rk=="HIGH" else "high"
            tg="rotating_light,zap" if rk=="HIGH" else "warning,sunny"
            hd={"Title":ti,"Priority":po,"Tags":tg,"Click":"https://github.com/noahrvdata/space-weather-predictions","User-Agent":"SpaceWeatherAlert/2.0"}
            pl = bd.encode("utf-8")
        else:
            cl = 16273737 if rk=="HIGH" else 13801762
            hd={"Content-Type":"application/json","User-Agent":"SpaceWeatherAlert/2.0"}
            pl=json.dumps({"text":f"**{ti}**"+chr(10)+bd,"content":f"**{ti}**","embeds":[{"title":ti,"description":bd,"color":cl}]}).encode("utf-8")
        req = urllib.request.Request(wh,pl,hd)
        try:
            with urllib.request.urlopen(req,timeout=15) as r:
                print("Push/webhook alert sent, status:",r.status)
                json.dump({"forecast_date":f_d, "risk_level":rk},open(st_p,"w",encoding="utf-8"))
        except Exception as e: print("Alert failed:",e)
def _logit_vec(p):
    pc=np.clip(np.asarray(p,float),1e-6,1-1e-6)
    return np.log(pc/(1-pc)).reshape(-1,1)

def fit_platt_logit(p, y):
    ya = np.asarray(y, dtype=int)
    if len(np.unique(ya))<2: return None
    return LogisticRegression(C=10.0,max_iter=1000).fit(_logit_vec(p),ya)

def apply_platt_logit(cal, p):
    if cal is None or float(cal.coef_[0,0])<=0.0: return np.clip(np.asarray(p,float),1e-6,1-1e-6)
    return cal.predict_proba(_logit_vec(p))[:,1]

_LAST_AUDIT = {}
def _eval_oof_cols(train_df, cols, return_cal=False):
    X, y = train_df[cols], train_df["storm"].astype(int)
    splits = list(TimeSeriesSplit(n_splits=5, gap=1).split(X))
    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as ex: fall = list(ex.map(lambda sp: fit_fold_models(X.iloc[sp[0]], y.iloc[sp[0]], X.iloc[sp[1]], et_jobs=1), splits))
    fy, fP = [y.iloc[va].values for _, va in splits], [np.column_stack(r[1]) for r in fall]
    vp_l, wl, cl = [], (0.34, 0.33, 0.33), None
    for i in range(1, len(splits)):
        pP, py = np.vstack(fP[:i]), np.concatenate(fy[:i])
        wi = optimize_blend_weights(py, [pP[:, 0], pP[:, 1], pP[:, 2]])
        ci = fit_platt_logit(pP @ np.array(wi), py)
        vp_l.append(apply_platt_logit(ci, fP[i] @ np.array(wi))); wl, cl = wi, ci
    y_val, vp = np.concatenate(fy[1:]), np.concatenate(vp_l)
    ay, aP = np.concatenate(fy), np.vstack(fP)
    weights = optimize_blend_weights(ay, [aP[:, 0], aP[:, 1], aP[:, 2]])
    cal_full = fit_platt_logit(aP @ np.array(weights), ay)
    brier, bb = float(brier_score_loss(y_val, vp)), float(np.mean((y_val - y_val.mean()) ** 2))
    bss, auc_v, ap_v, ece_v = (float(1.0 - brier / bb) if bb > 0 else 0.0), float(roc_auc_score(y_val, vp)), float(average_precision_score(y_val, vp)), compute_ece(y_val, vp)
    if return_cal:
        ev_i = np.concatenate([va for _, va in splits[1:]])
        _LAST_AUDIT.clear(); _LAST_AUDIT.update({"last_models": fall[-1][0], "last_va": splits[-1][1], "last_w": wl, "last_cal": cl})
        rng, n, ba, bp, bs, be = np.random.default_rng(42), len(y_val), [], [], [], []
        for _ in range(400):
            ix = rng.integers(0, n, n); yb, pb = y_val[ix], vp[ix]
            if len(np.unique(yb)) < 2: continue
            br, b0 = float(brier_score_loss(yb, pb)), float(np.mean((yb - yb.mean()) ** 2))
            ba.append(float(roc_auc_score(yb, pb))); bp.append(float(average_precision_score(yb, pb))); bs.append(float(1.0 - br / b0) if b0 > 0 else 0.0); be.append(compute_ece(yb, pb))
        q = lambda a: [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)] if a else [None, None]
        a_ci, p_ci, b_ci, e_ci = q(ba), q(bp), q(bs), q(be); ev = train_df.iloc[ev_i]
        pers = (pd.to_numeric(ev["kp_max"], errors="coerce").fillna(0.0) >= 5.0).astype(float).to_numpy()
        p_bss = float(1.0 - brier_score_loss(y_val, pers) / bb) if bb > 0 else 0.0
        sf = pd.to_numeric(ev["solar_flux"], errors="coerce").to_numpy() if "solar_flux" in ev.columns else np.full(n, np.nan); reg = {}
        for nm, msk in (("solar_min", sf < 100.0), ("solar_max", sf >= 100.0)):
            if np.sum(msk) >= 50 and len(np.unique(y_val[msk])) == 2:
                bm, b0m = float(brier_score_loss(y_val[msk], vp[msk])), float(np.mean((y_val[msk] - y_val[msk].mean()) ** 2))
                reg[nm] = {"n": int(np.sum(msk)), "auc": round(float(roc_auc_score(y_val[msk], vp[msk])), 4), "bss": round(float(1.0 - bm / b0m), 4) if b0m > 0 else 0.0}
        aud = {"validation": "causal_nested_5fold_gap1", "oof_rows": int(n), "roc_auc_ci95": a_ci, "pr_auc_ci95": p_ci, "bss_ci95": b_ci, "ece_ci95": e_ci, "persistence_bss": round(p_bss, 4), "regimes": reg}
        _LAST_AUDIT["summary"] = aud; json.dump(aud, open(os.path.join(STATS_DIR, "scientific_audit.json"), "w", encoding="utf-8"), indent=2)
        print(f"[AUDIT] Causal OOF (n={n}, gap=1): AUC CI={a_ci} | BSS CI={b_ci} | ECE CI={e_ci} | Pers BSS={p_bss:+.3f} | {reg}")
        # G1_G2_EXTRAS_V1
        w = pd.to_numeric(ev.get("wind_max", 0.0), errors="coerce").fillna(0.0).to_numpy()
        b = pd.to_numeric(ev.get("bz_min", 0.0), errors="coerce").fillna(0.0).to_numpy()
        rp = np.where((w >= 500.0) & (b <= -5.0), 0.65, np.where((w >= 450.0) | (b <= -5.0), 0.25, 0.05))
        rbss = round(float(1.0 - brier_score_loss(y_val, rp) / bb), 4) if bb > 0 else 0.0
        kv = pd.to_numeric(ev["next_kp_max"], errors="coerce").to_numpy() if "next_kp_max" in ev.columns else (pd.to_numeric(ev["kp_max"].shift(-1), errors="coerce").to_numpy() if "kp_max" in ev.columns else np.full(n, np.nan))
        g1 = (kv >= 5.0) & (kv < 6.0); g2 = kv >= 6.0
        _pr, _rc, _th = precision_recall_curve(y_val, vp); _f1 = np.where((_pr[:-1] + _rc[:-1]) > 0, 2 * _pr[:-1] * _rc[:-1] / (_pr[:-1] + _rc[:-1]), 0.0); opt_t = float(np.clip(round(_th[int(np.argmax(_f1))], 3), 0.10, 0.35)) if len(_th) > 0 else 0.15; sev = {k: {"events": int(np.sum(msk)), "mean_pred_prob": round(float(np.mean(vp[msk])), 4), "recall_at_thr": round(float(np.mean(vp[msk] >= opt_t)), 4), "threshold": opt_t} for k, msk in (("g1_5_to_5_9", g1), ("g2_plus_6_plus", g2)) if int(np.sum(msk)) > 0}
        ng = pd.to_numeric(ev.get("noaa_g1_prob", np.nan), errors="coerce").to_numpy(); mg = np.isfinite(ng); ng_ok = int(np.sum(mg)) >= 20 and len(np.unique(y_val[mg])) == 2; kp_px = np.clip((pd.to_numeric(ev.get("kp_max", 0.0), errors="coerce").to_numpy() - 2.5) / 3.5, 0.01, 0.95); mkp = np.isfinite(kp_px) & (len(np.unique(y_val)) == 2); aud["baselines"] = {"persistence_bss": round(p_bss, 4), "wind_bz_rule_bss": rbss, "kp_linear_proxy": {"n": int(np.sum(mkp)), "auc": round(float(roc_auc_score(y_val[mkp], kp_px[mkp])), 4), "brier": round(float(brier_score_loss(y_val[mkp], kp_px[mkp])), 4)} if int(np.sum(mkp)) >= 20 else None, "noaa_swpc_g1": {"n": int(np.sum(mg)), "auc": round(float(roc_auc_score(y_val[mg], ng[mg])), 4), "brier": round(float(brier_score_loss(y_val[mg], ng[mg])), 4)} if ng_ok else None}
        aud["severity"] = sev
        json.dump(aud, open(os.path.join(STATS_DIR, "scientific_audit.json"), "w"), indent=2)
        print(f"[EXTRAS] Rule BSS={rbss:+.3f} | Sev={sev}")
    out = (y_val, vp, weights, brier, bss, auc_v, ap_v, ece_v)
    return (*out, cal_full) if return_cal else out


def select_gated_features(train_df):
    gate_p = os.path.join(STATS_DIR, "active_features.json"); new_all = {c for g in NEW_GROUPS.values() for c in g}
    base_cols = [c for c in FEATURE_COLS if c not in new_all and c in train_df.columns and int(train_df[c].notna().sum()) >= 180 and int((train_df[c].notna() & (train_df["storm"] == 1)).sum()) >= 15]; avail = {k: int(train_df[cols].notna().any(axis=1).sum() >= 200) for k, cols in NEW_GROUPS.items()}
    if os.path.exists(gate_p):
        try:
            cfg = json.load(open(gate_p, "r", encoding="utf-8")); age_d = (pd.Timestamp.now(tz="UTC") - pd.to_datetime(cfg.get("checked_utc"), utc=True)).total_seconds() / 86400.0
            if age_d < 30.0 and cfg.get("avail") == avail and set(base_cols).issubset(set(cfg.get("active_cols", []))) and all(c in train_df.columns for c in cfg.get("active_cols", [])): return cfg["active_cols"]
        except Exception: pass
    _, _, _, _, b_bss, b_auc, b_ap, b_ece = _eval_oof_cols(train_df, base_cols)
    print(f"[GATE] Baseline ({len(base_cols)}f): AUC={b_auc:.4f} PR-AUC={b_ap:.4f} BSS={b_bss:+.4f} ECE={b_ece:.4f}")
    active, best_bss, best_ap, best_ece, rep = list(base_cols), b_bss, b_ap, b_ece, {}
    for gname, gcols in NEW_GROUPS.items():
        if not avail[gname]: rep[gname] = "SKIP_LOW_ROWS"; continue
        cand = active + gcols; _, _, _, _, c_bss, c_auc, c_ap, c_ece = _eval_oof_cols(train_df, cand)
        keep = (c_bss >= best_bss - 0.0005 and c_ece <= best_ece + 0.005) and (c_bss > best_bss or c_ap > best_ap + 0.001)
        status = "KEPT" if keep else "DROPPED"
        print(f"[GATE] +{gname}: AUC={c_auc:.4f} PR-AUC={c_ap:.4f} BSS={c_bss:+.4f} ECE={c_ece:.4f} -> {status}")
        rep[gname] = {"status": status, "auc": round(c_auc, 4), "pr_auc": round(c_ap, 4), "bss": round(c_bss, 4), "ece": round(c_ece, 4)}
        if keep: active, best_bss, best_ap, best_ece = cand, c_bss, c_ap, c_ece
    json.dump({"checked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "avail": avail, "active_cols": active, "report": rep}, open(gate_p, "w", encoding="utf-8"), indent=2)
    return active

def train_and_forecast(df, benchmarks=None):
    train_df = df.dropna(subset=CORE_FEATURES + ["storm"]).copy(); train_df["next_kp_max"] = train_df["forecast_date"].map(df.drop_duplicates("date", keep="last").set_index("date")["kp_max"]); active_cols = select_gated_features(train_df)
    active_cols = [c for c in active_cols if c in train_df.columns and int(train_df[c].notna().sum()) >= 180 and int((train_df[c].notna() & (train_df['storm'] == 1)).sum()) >= 15]
    print(f'[GATE-COV] Active cols (>=180 non-null, >=15 storms): {len(active_cols)} / {len(FEATURE_COLS)}')
    X, y = train_df[active_cols], train_df["storm"].astype(int)
    y_val, val_probs, weights, brier, bss, auc_s, ap_s, ece_s, cal_full = _eval_oof_cols(train_df, active_cols, return_cal=True)
    prec, rec, thresh = precision_recall_curve(y_val, val_probs); f1_scores = np.where((prec[:-1] + rec[:-1]) > 0, 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1]), 0.0)
    best_t = float(np.clip(round(thresh[int(np.argmax(f1_scores))], 3), 0.10, 0.35)) if len(thresh) > 0 else 0.15
    metrics = {"run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "train_rows": int(len(train_df)), "oof_rows": int(len(y_val)), "feature_count": int(len(active_cols)), "roc_auc": auc_s, "avg_precision": ap_s, "brier_score": brier, "brier_skill_score": bss, "ece": ece_s, "optimal_threshold": best_t, "blend_weights": str(weights)}
    recent_df = df.tail(30).copy(); _, (fh, fe, fl) = fit_fold_models(X, y, recent_df[active_cols]); probs = apply_platt_logit(cal_full, weights[0] * fh + weights[1] * fe + weights[2] * fl)
    from sklearn.ensemble import HistGradientBoostingClassifier as _HGBC, HistGradientBoostingRegressor as _HGBR
    _nkp = df["kp_max"].shift(-1).reindex(train_df.index); _km = _nkp.notna(); _Xs, _ykp = X.loc[_km], _nkp.loc[_km].astype(float)
    g2_probs = np.minimum(probs, _HGBC(max_depth=4, learning_rate=0.05, max_iter=150, min_samples_leaf=20, random_state=42).fit(_Xs, (_ykp >= 6.0).astype(int)).predict_proba(recent_df[active_cols])[:, 1])
    exp_kp = np.clip(_HGBR(max_depth=4, learning_rate=0.05, max_iter=150, min_samples_leaf=20, random_state=42).fit(_Xs, _ykp).predict(recent_df[active_cols]), 0.0, 9.0)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"); risk_arr = np.where(probs >= 0.50, "HIGH", np.where(probs >= best_t, "MODERATE", "LOW"))
    noaa_kp_map, noaa_g1_map = benchmarks if benchmarks is not None else pull_noaa_benchmarks()
    cand = pd.DataFrame({"forecast_date": recent_df["forecast_date"].values, "actual_storm": recent_df["storm"].values, "probability": np.round(probs, 6), "g2_probability": np.round(g2_probs, 6), "expected_kp_max": np.round(exp_kp, 2), "predicted_storm": (probs >= best_t).astype(int), "risk_level": risk_arr, "noaa_swpc_kp_forecast": [noaa_kp_map.get(str(d), np.nan) for d in recent_df["forecast_date"].values], "noaa_swpc_g1_prob": [noaa_g1_map.get(str(d), np.nan) for d in recent_df["forecast_date"].values], "updated_utc": now_utc})
    if os.path.exists(FORECASTS_CSV):
        td_u = datetime.now(timezone.utc).strftime("%Y-%m-%d"); prev = pd.read_csv(FORECASTS_CSV); prev.loc[prev["forecast_date"].astype(str) >= td_u, "actual_storm"] = np.nan; actual_map = df.dropna(subset=["storm"]).set_index("forecast_date")["storm"].to_dict(); prev["actual_storm"] = prev["forecast_date"].map(actual_map).fillna(prev["actual_storm"])
        for col in ["noaa_swpc_kp_forecast", "noaa_swpc_g1_prob", "g2_probability", "expected_kp_max"]:
            if col not in prev.columns: prev[col] = np.nan
        existing_dates = set(prev["forecast_date"].astype(str)); f_d_s = cand["forecast_date"].astype(str); add_c = cand[(f_d_s > td_u) | ((f_d_s == td_u) & (~f_d_s.isin(existing_dates)))]; forecasts_all = pd.concat([prev, add_c], ignore_index=True).sort_values("forecast_date")
        for bcol in ["noaa_swpc_kp_forecast", "noaa_swpc_g1_prob"]: forecasts_all[bcol] = forecasts_all.groupby("forecast_date")[bcol].transform(lambda s: s.bfill().ffill())
        forecasts_all = forecasts_all.drop_duplicates(subset=["forecast_date"], keep="last")
    else: forecasts_all = cand
    _ut = pd.to_datetime(forecasts_all.get("updated_utc"), utc=True, errors="coerce"); _ft = pd.to_datetime(forecasts_all["forecast_date"], utc=True, errors="coerce"); _ev30 = forecasts_all[(_ut < _ft) & forecasts_all["actual_storm"].notna() & forecasts_all["probability"].notna()].tail(30)
    metrics["live_30d_n"] = int(len(_ev30))
    metrics["live_30d_brier"] = round(float(np.mean((_ev30["probability"].astype(float) - _ev30["actual_storm"].astype(float)) ** 2)), 6) if len(_ev30) > 0 else np.nan
    metrics["live_30d_hit_rate"] = round(float(np.mean(_ev30["predicted_storm"].astype(int) == _ev30["actual_storm"].astype(int))), 4) if len(_ev30) > 0 else np.nan
    print("[LIVE-30D] n=", metrics["live_30d_n"], "| Brier=", metrics["live_30d_brier"], "| HitRate=", metrics["live_30d_hit_rate"])
    forecasts_all.to_csv(FORECASTS_CSV, index=False); metrics_df = pd.concat([pd.read_csv(METRICS_CSV), pd.DataFrame([metrics])], ignore_index=True) if os.path.exists(METRICS_CSV) else pd.DataFrame([metrics]); metrics_df.to_csv(METRICS_CSV, index=False)
    with sqlite3.connect(DB_PATH) as conn: df.to_sql("daily_observations", conn, if_exists="replace", index=False); df.to_csv(__import__("pathlib").Path(CHART_PNG).parent/"daily_observations_db.csv", index=False); forecasts_all.to_sql("daily_forecasts", conn, if_exists="replace", index=False); metrics_df.to_sql("model_metrics_history", conn, if_exists="replace", index=False)
    _oof_fd = train_df.iloc[np.concatenate([va for _, va in TimeSeriesSplit(n_splits=5, gap=1).split(X)][1:])]['forecast_date'].astype(str).to_numpy(); _oof_s = pd.Series(val_probs, index=_oof_fd).groupby(level=0).last(); render_charts(df, forecasts_all, metrics, y_val, val_probs, oof_series=_oof_s); render_extra_charts(df, metrics, y_val, val_probs, active_cols, X, y); latest = forecasts_all.iloc[-1]
    print("Latest forecast:", latest["forecast_date"], round(float(latest["probability"]), 4), latest["risk_level"], "G2+:", round(float(latest.get("g2_probability", 0.0)), 4), "ExpKp:", round(float(latest.get("expected_kp_max", 0.0)), 2), "thr:", best_t, "weights:", weights)
    print("OOF AUC:", round(auc_s, 4), "PR-AUC:", round(ap_s, 4), "BSS:", round(bss, 4), "ECE:", round(ece_s, 4), "Platt:", (f"a={cal_full.coef_[0,0]:.3f},b={cal_full.intercept_[0]:+.3f}" if cal_full is not None else "raw"), "Active features:", len(active_cols))
    update_readme(latest, metrics, best_t); send_alerts(latest, best_t); return forecasts_all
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
    for src, dst in [(DATASET_CSV, 'space_weather_dataset.csv'), (METRICS_CSV, 'model_metrics_history.csv'), (CHART_PNG, 'forecast_chart.png'), (DIAG_PNG, 'validation_diagnostics.png'), (PR_PNG, 'threshold_pr_diagnostics.png'), (DRV_PNG, 'feature_drivers.png')]:
        if os.path.exists(src): shutil.copy2(src, os.path.join(KAGGLE_STAGE, dst))
    desc = '## Daily Geomagnetic Storm Probability & Solar Wind Dataset' + chr(10)*2 + 'Updated daily at **14:00 UTC (6:00 AM PT)** via a Brier-optimized 3-model calibrated ensemble (HistGradientBoosting + ExtraTrees + LogisticRegression) combining **NASA SPDF OMNI2** historical daily archives with **NOAA SWPC** real-time solar wind, ICME magnetic cloud diagnostics (plasma beta, proton temperature ratio, Newell & Akasofu coupling), Kyoto Dst, GOES log X-ray/particle flux, OVATION auroral power, 27-day coronal hole recurrence, and GFZ Hp30, NASA DONKI WSA-Enlil CME arrivals, IMF sigmaB/Alfven Mach, Platt-Logit calibration, and NOAA SWPC G1+ benchmarks.' + chr(10)*2 + '### Risk Tiers (Next-Day Kp >= 5.0)' + chr(10) + '- **LOW**: < Optimal OOF Threshold | **MODERATE**: >= Optimal Threshold & < 50% | **HIGH**: >= 50%' + chr(10)*2 + '### Validation & Data Provenance\n- **Strictly Causal Nested OOF (5-fold, 1-day embargo):** Blend weights and Platt calibration for each fold are fit exclusively on earlier folds, with 95% bootstrap CIs and Solar Min/Max stratification.\n- **Prospective Integrity:** Storm outcomes are labeled only after UTC day completion, and issued daily probabilities are locked once the target UTC day starts.\n- **Data Provenance:** Historical training records use NASA SPDF OMNI2 definitive archives; live updates use operational NOAA SWPC, GFZ Hp30, and NASA DONKI quick-look telemetry.\n\nSource code & live charts: https://github.com/noahrvdata/space-weather-predictions'
    f_cols = [{'name': 'forecast_date', 'description': 'Target UTC date (YYYY-MM-DD)', 'type': 'string'}, {'name': 'actual_storm', 'description': 'Observed binary outcome (1 if next-day Kp >= 5.0)', 'type': 'number'}, {'name': 'probability', 'description': 'Calibrated ensemble storm probability (0 to 1)', 'type': 'number'}, {'name': 'predicted_storm', 'description': 'Binary storm alert flag using optimal OOF F1 threshold', 'type': 'number'}, {'name': 'risk_level', 'description': 'LOW, MODERATE, or HIGH (>=50%)', 'type': 'string'}, {'name': 'g2_probability', 'description': 'Next-day G2+ storm (Kp >= 6.0) probability (0 to 1)', 'type': 'number'}, {'name': 'expected_kp_max', 'description': 'Predicted next-day daily max Kp (0 to 9)', 'type': 'number'}, {'name': 'noaa_swpc_kp_forecast', 'description': 'Official NOAA SWPC predicted max Kp benchmark', 'type': 'number'}, {'name': 'noaa_swpc_g1_prob', 'description': 'Official NOAA SWPC G1+ storm probability benchmark (0 to 1)', 'type': 'number'}, {'name': 'updated_utc', 'description': 'UTC generation timestamp', 'type': 'string'}]
    meta = {'title': 'Space Weather Daily Predictions', 'subtitle': 'Daily geomagnetic storm (Kp >= 5) probabilities, Dst, ICME & solar wind data', 'description': desc, 'id': f'{user}/space-weather-daily-predictions', 'licenses': [{'name': 'CC0-1.0'}], 'keywords': ['earth and nature', 'astronomy', 'time series analysis', 'weather and climate', 'gradient boosting'], 'resources': [{'path': 'latest_forecasts.csv', 'description': 'Daily next-day geomagnetic storm probabilities, risk tiers, and NOAA SWPC benchmarks', 'schema': {'fields': f_cols}}, {'path': 'space_weather_dataset.csv', 'description': 'Historical OMNI2-backfilled and real-time daily solar wind, ICME plasma beta/temp, Kyoto Dst, GOES X-ray/particle, OVATION aurora, and Kp features'}, {'path': 'model_metrics_history.csv', 'description': 'Strictly causal nested OOF ROC-AUC, PR-AUC, Brier Skill Score, ECE, optimal threshold & blend weights'}, {'path': 'forecast_chart.png', 'description': '30-day next-day G1+ storm probabilities (%) vs. NOAA SWPC benchmarks, observed daily max Kp (0-9), and prior-day solar wind speed (km/s) & min IMF Bz (nT).'}, {'path': 'validation_diagnostics.png', 'description': 'Strictly causal nested OOF validation (gap=1 day): ROC discrimination (AUC with 95% CI) and reliability curve (ECE & BSS with 95% CI).'}, {'path': 'threshold_pr_diagnostics.png', 'description': 'Precision-Recall trade-off (%) vs. historical storm base rate and F1 score (0-1) across alert probability cutoffs.'}, {'path': 'feature_drivers.png', 'description': 'Top 15 ensemble drivers by out-of-sample permutation dBrier (x1e-3) with physical units, plus 14-day driver intensity scaled to all-time 95th percentiles.'}]}
    with open(os.path.join(KAGGLE_STAGE, 'dataset-metadata.json'), 'w') as f: json.dump(meta, f, indent=2)
    msg = 'v10.5: causal nested calibration, ensemble permutation drivers & UTC lock ' + datetime.now(timezone.utc).strftime('%Y-%m-%d')
    res = subprocess.run(['kaggle', 'datasets', 'version', '-p', KAGGLE_STAGE, '-m', msg, '--dir-mode', 'zip'], capture_output=True, text=True)
    print('KAGGLE VERSION STDOUT:', res.stdout)
    print('KAGGLE VERSION STDERR:', res.stderr)
    if res.returncode != 0:
        res2 = subprocess.run(['kaggle', 'datasets', 'create', '-p', KAGGLE_STAGE, '-u', '--dir-mode', 'zip'], capture_output=True, text=True)
        print('KAGGLE CREATE STDOUT:', res2.stdout)
        print('KAGGLE CREATE STDERR:', res2.stderr)
        if res2.returncode != 0: raise RuntimeError(f'Kaggle sync failed: {res.stdout} {res.stderr} | {res2.stdout} {res2.stderr}')
if __name__ == '__main__':
    df, benchmarks = update_dataset()
    forecasts = train_and_forecast(df, benchmarks)
    sync_kaggle(forecasts)
