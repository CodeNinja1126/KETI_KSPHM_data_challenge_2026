"""Shared utilities for RUL prediction experiments.

Notebooks import from this module to avoid duplicating feature extraction,
LOTO CV, PHM score, and plotting logic. Only metric surfaced is PHM Accuracy Score.
"""
import glob
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from nptdms import TdmsFile
from scipy.stats import kurtosis
from scipy.signal import welch
from sklearn.ensemble import RandomForestRegressor

# ─── Constants ─────────────────────────────────────────────────────────
DATA_ROOT         = 'data/Train'
TRAIN_IDS         = [1, 2, 3, 4]
FILE_INTERVAL_SEC = 600
FILE_DURATION_SEC = 60
FS                = 25600.0
BASES             = {'BPFI': 140.0, 'BSF': 55.0, 'BPFO': 93.0}  # Hz @ 1000 RPM
HARMONICS         = [1, 2, 3]

VIB_COLS = [f'CH{c}_{s}' for c in (1, 2, 3, 4) for s in ('RMS', 'Peak', 'Kurt')]
OP_COLS  = ['mean_RPM', 'mean_Torque', 'mean_TC_Front', 'mean_TC_Rear']
FFT_COLS = [f'CH{c}_{f}_{h}x' for c in (1, 2, 3, 4) for f in BASES for h in HARMONICS]

# Output paths
OUTPUTS_DIR   = 'outputs'
CACHE_PATH    = f'{OUTPUTS_DIR}/cache/baseline_features_fft.pkl'
WELCH_CACHE_PATH    = f'{OUTPUTS_DIR}/cache/baseline_features_welch.pkl'
WINDOWED_CACHE_PATH = f'{OUTPUTS_DIR}/cache/features_windowed_10s.pkl'
SUMMARIES_DIR = f'{OUTPUTS_DIR}/summaries'
PLOTS_DIR     = f'{OUTPUTS_DIR}/plots'

# Welch's method parameters (Experiment 5)
WELCH_NPERSEG  = 8192       # samples per segment (≈0.32 s @ 25.6 kHz, ~3.13 Hz bin width)
WELCH_NOVERLAP = 4096       # 50% overlap

# Sub-window sampling (Experiment 4: 60s vs 10s unit comparison)
WINDOW_DURATION      = 10                           # seconds
WINDOW_SIZE          = int(FS * WINDOW_DURATION)    # 256,000 samples per window
N_WINDOWS_PER_FILE   = 6                            # 60s / 10s = 6 non-overlapping windows


# ─── Feature extraction ────────────────────────────────────────────────
def load_tdms(path):
    tdms = TdmsFile.read(path)
    chs = tdms.groups()[0].channels()
    return np.stack([ch[:] for ch in chs[:4]], axis=1)


def extract_features(x4ch, rpm_m, trq_m, tcf_m, tcr_m, include_fft=True, fft_method='single'):
    """Extract vib time-domain + op + (optionally) FFT band energy features.

    fft_method:
      'single' — single |FFT| over full signal (default, baseline).
      'welch'  — Welch PSD via overlapping Hann-windowed segments (scipy.signal.welch).
                 Same 36 FFT_COLS names reused; values are band-integrated PSD.
    """
    feat = {}
    for ci in range(4):
        x = x4ch[:, ci]
        feat[f'CH{ci+1}_RMS']  = float(np.sqrt(np.mean(x**2)))
        feat[f'CH{ci+1}_Peak'] = float(np.max(np.abs(x)))
        feat[f'CH{ci+1}_Kurt'] = float(kurtosis(x))
    feat['mean_RPM']      = float(rpm_m)
    feat['mean_Torque']   = float(trq_m)
    feat['mean_TC_Front'] = float(tcf_m)
    feat['mean_TC_Rear']  = float(tcr_m)
    if include_fft:
        ratio = max(rpm_m / 1000.0, 1e-6)
        for ci in range(4):
            x = x4ch[:, ci]
            if fft_method == 'welch':
                xf, yf = welch(x, fs=FS, nperseg=WELCH_NPERSEG,
                               noverlap=WELCH_NOVERLAP, window='hann',
                               scaling='density', detrend=False)
            else:
                N = len(x)
                yf = np.abs(np.fft.rfft(x))
                xf = np.fft.rfftfreq(N, 1.0 / FS)
            for fault, fbase in BASES.items():
                for har in HARMONICS:
                    target = fbase * ratio * har
                    mask = (xf >= target - 5.0) & (xf <= target + 5.0)
                    raw = float(yf[mask].sum())
                    feat[f'CH{ci+1}_{fault}_{har}x'] = raw / (ratio ** 2 + 1e-8)
    return feat


def _series_mean(arr, mask, fallback_idx):
    return float(arr[mask].mean()) if mask.sum() > 0 else float(arr[fallback_idx])


def build_dataset(include_fft=True, fft_method='single'):
    rows, y, groups = [], [], []
    for tid in TRAIN_IDS:
        tdms_dir = f'{DATA_ROOT}/Train{tid}_Vibration'
        op_csv   = f'{DATA_ROOT}/Train{tid}_Operation.csv'
        files = sorted(glob.glob(f'{tdms_dir}/*.tdms'))
        N = len(files)
        op = pd.read_csv(op_csv, encoding='cp949')
        op.columns = op.columns.str.strip()
        t_op = op['Time[sec]'].values
        rpm  = op['Motor speed[rpm]'].values
        trq  = op['Torque[Nm]'].values
        tcf  = op['TC SP Front[℃]'].values
        tcr  = op['TC SP Rear[℃]'].values
        for k, f in enumerate(files):
            t0 = k * FILE_INTERVAL_SEC
            t1 = t0 + FILE_DURATION_SEC
            mask = (t_op >= t0) & (t_op <= t1)
            nearest = int(np.argmin(np.abs(t_op - t0)))
            rpm_m = _series_mean(rpm, mask, nearest)
            trq_m = _series_mean(trq, mask, nearest)
            tcf_m = _series_mean(tcf, mask, nearest)
            tcr_m = _series_mean(tcr, mask, nearest)
            x4 = load_tdms(f)
            rows.append(extract_features(x4, rpm_m, trq_m, tcf_m, tcr_m,
                                         include_fft=include_fft, fft_method=fft_method))
            y.append(1.0 - k / (N - 1))
            groups.append(tid)
        print(f'Train{tid}: {N} files done')
    return pd.DataFrame(rows), np.array(y), np.array(groups)


def load_or_build(cache_path=CACHE_PATH, include_fft=True, fft_method='single'):
    """Load cached 52-feature dataset, or build from TDMS if missing (~15 min).

    For Welch PSD features pass cache_path=WELCH_CACHE_PATH, fft_method='welch'.
    """
    if os.path.exists(cache_path):
        with open(cache_path, 'rb') as f:
            X, y, groups = pickle.load(f)
        print(f'[cache] loaded: {cache_path}  X={X.shape}')
        return X, y, groups
    print(f'[cache] missing — extracting features ({fft_method}, ~15 min)')
    X, y, groups = build_dataset(include_fft=include_fft, fft_method=fft_method)
    os.makedirs(os.path.dirname(cache_path) or '.', exist_ok=True)
    with open(cache_path, 'wb') as f:
        pickle.dump((X, y, groups), f)
    print(f'[cache] saved: {cache_path}  X={X.shape}')
    return X, y, groups


def build_dataset_windowed(include_fft=True):
    """Build dataset where each TDMS file is split into N_WINDOWS_PER_FILE non-overlapping
    sub-windows (default: 60s → 6×10s). Each sub-window becomes an independent sample.
    RUL label is interpolated per sub-window: y(k,j) = 1 − (k·M + j)/(N·M − 1) where
    M = N_WINDOWS_PER_FILE. Group = Train ID (all sub-windows of a file share a group).
    """
    rows, y, groups = [], [], []
    for tid in TRAIN_IDS:
        tdms_dir = f'{DATA_ROOT}/Train{tid}_Vibration'
        op_csv   = f'{DATA_ROOT}/Train{tid}_Operation.csv'
        files = sorted(glob.glob(f'{tdms_dir}/*.tdms'))
        N = len(files)
        total_subwindows = N * N_WINDOWS_PER_FILE
        op = pd.read_csv(op_csv, encoding='cp949')
        op.columns = op.columns.str.strip()
        t_op = op['Time[sec]'].values
        rpm  = op['Motor speed[rpm]'].values
        trq  = op['Torque[Nm]'].values
        tcf  = op['TC SP Front[℃]'].values
        tcr  = op['TC SP Rear[℃]'].values
        for k, f in enumerate(files):
            x4_full = load_tdms(f)  # (1_536_000, 4)
            for j in range(N_WINDOWS_PER_FILE):
                start = j * WINDOW_SIZE
                end   = start + WINDOW_SIZE
                x4    = x4_full[start:end]  # (256_000, 4)
                sw_t0 = k * FILE_INTERVAL_SEC + j * WINDOW_DURATION
                sw_t1 = sw_t0 + WINDOW_DURATION
                mask  = (t_op >= sw_t0) & (t_op <= sw_t1)
                nearest = int(np.argmin(np.abs(t_op - sw_t0)))
                rpm_m = _series_mean(rpm, mask, nearest)
                trq_m = _series_mean(trq, mask, nearest)
                tcf_m = _series_mean(tcf, mask, nearest)
                tcr_m = _series_mean(tcr, mask, nearest)
                rows.append(extract_features(x4, rpm_m, trq_m, tcf_m, tcr_m, include_fft=include_fft))
                idx = k * N_WINDOWS_PER_FILE + j
                y.append(1.0 - idx / (total_subwindows - 1))
                groups.append(tid)
        print(f'Train{tid}: {N} files × {N_WINDOWS_PER_FILE} = {total_subwindows} sub-windows done')
    return pd.DataFrame(rows), np.array(y), np.array(groups)


def load_or_build_windowed(cache_path=WINDOWED_CACHE_PATH, include_fft=True):
    """Load cached 2796-row windowed dataset (52 feat per 10s sub-window), or build if missing (~15 min)."""
    if os.path.exists(cache_path):
        with open(cache_path, 'rb') as f:
            X, y, groups = pickle.load(f)
        print(f'[cache] loaded (windowed): X={X.shape}')
        return X, y, groups
    print('[cache] missing — extracting windowed features (~15 min)')
    X, y, groups = build_dataset_windowed(include_fft=include_fft)
    os.makedirs(os.path.dirname(cache_path) or '.', exist_ok=True)
    with open(cache_path, 'wb') as f:
        pickle.dump((X, y, groups), f)
    print(f'[cache] saved (windowed): X={X.shape}')
    return X, y, groups


# ─── Cross-validation & PHM score ──────────────────────────────────────
def default_rf(n_estimators=100, random_state=42):
    return RandomForestRegressor(n_estimators=n_estimators, random_state=random_state, n_jobs=-1)


def loto_cv(X_sub, y, groups, model_builder=default_rf):
    """Leave-One-Train-Out CV. Returns (preds_dict, y_true_concat, y_pred_concat, groups_concat)."""
    preds = {}
    all_true, all_pred, all_grp = [], [], []
    for tid in np.unique(groups):
        te = groups == tid
        model = model_builder()
        model.fit(X_sub[~te].values, y[~te])
        yhat = model.predict(X_sub[te].values)
        yte  = y[te]
        preds[int(tid)] = (yte, yhat)
        all_true.append(yte); all_pred.append(yhat); all_grp.append(groups[te])
    return (preds,
            np.concatenate(all_true), np.concatenate(all_pred), np.concatenate(all_grp))


def phm_overall(y_true, y_pred):
    """Challenge PHM Accuracy Score (A). y_true=0 samples excluded."""
    ln_half = np.log(0.5)
    valid = y_true > 0
    yt, yp = y_true[valid], y_pred[valid]
    Er = 100.0 * (yt - yp) / yt
    A = np.where(Er <= 0,
                 np.exp(-ln_half * Er / 20.0),
                 np.exp(+ln_half * Er / 50.0))
    return float(A.mean())


def phm_per_fold(y_true, y_pred, groups_concat):
    """PHM A mean per Train fold (dict: tid -> A_mean)."""
    ln_half = np.log(0.5)
    res = {}
    for tid in np.unique(groups_concat):
        m = (groups_concat == tid) & (y_true > 0)
        yt, yp = y_true[m], y_pred[m]
        Er = 100.0 * (yt - yp) / yt
        A = np.where(Er <= 0,
                     np.exp(-ln_half * Er / 20.0),
                     np.exp(+ln_half * Er / 50.0))
        res[int(tid)] = float(A.mean())
    return res


# ─── Plotting ─────────────────────────────────────────────────────────
def plot_variant(key, n_feat, preds, per_fold_A, out_png, title_prefix=''):
    """2×2 subplot: true vs pred per Train fold. Saves PNG and displays inline in Jupyter.

    Title shows per-fold PHM Accuracy Score (A).
    """
    os.makedirs(os.path.dirname(out_png) or '.', exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, tid in zip(axes.flat, sorted(preds.keys())):
        yte, yhat = preds[tid]
        a = per_fold_A.get(tid, float('nan'))
        t_hr = np.arange(len(yte)) * FILE_INTERVAL_SEC / 3600
        ax.plot(t_hr, yte,  'k-', label='true', linewidth=1.5)
        ax.plot(t_hr, yhat, 'r.', label='pred', alpha=0.6)
        ax.set_title(f'Test = Train{tid}   (A = {a:.3f})')
        ax.set_xlabel('elapsed hours'); ax.set_ylabel('RUL_norm')
        ax.set_ylim(-0.1, 1.1); ax.legend(loc='best', fontsize=8)
    title = f'{title_prefix} {key}'.strip()
    fig.suptitle(f'{title}   (n_feat = {n_feat})', fontsize=13)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.show()   # jupyter inline display


def run_variants(X, y, groups, variants, model_builder=default_rf,
                 plot_prefix=None, title_prefix=''):
    """Run list of (key, cols) variants, return summary DataFrame with PHM only.

    If `plot_prefix` given → saves to `{PLOTS_DIR}/{plot_prefix}{key}.png` and displays inline.
    """
    rows = []
    for key, cols in variants:
        print(f'=== {key}  ({len(cols)} features) ===')
        preds, y_t, y_p, g_all = loto_cv(X[cols], y, groups, model_builder)
        score = phm_overall(y_t, y_p)
        per_fold = phm_per_fold(y_t, y_p, g_all)
        per_fold_str = '  '.join(f'Train{t}={a:.4f}' for t, a in sorted(per_fold.items()))
        print(f'  per-fold A:  {per_fold_str}')
        print(f'  PHM overall: {score:.4f}')
        if plot_prefix is not None:
            out_png = f'{PLOTS_DIR}/{plot_prefix}{key}.png'
            plot_variant(key, len(cols), preds, per_fold, out_png, title_prefix=title_prefix)
        rows.append({
            'variant':    key,
            'n_feat':     len(cols),
            'PHM':        round(score, 4),
            'per_fold_A': per_fold,
        })
    return pd.DataFrame(rows)


def save_summary(df, name):
    """Save summary (expands per_fold_A into Train1~Train4 + Mean columns) to outputs/summaries/."""
    os.makedirs(SUMMARIES_DIR, exist_ok=True)
    rows = []
    for _, r in df.iterrows():
        row = {k: r[k] for k in ('variant', 'n_feat', 'PHM') if k in r}
        if 'model' in r: row['model'] = r['model']
        for tid, a in sorted(r['per_fold_A'].items()):
            row[f'Train{tid}'] = round(a, 4)
        rows.append(row)
    out = pd.DataFrame(rows)
    path = f'{SUMMARIES_DIR}/{name}'
    out.to_csv(path, index=False)
    return out
