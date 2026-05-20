"""RPM estimation from vibration signal via dominant 1x peak in low-frequency band.

Used at test time when Operation CSV (RPM, Torque, TC) is unavailable.
Validation compares estimated RPM against Operation CSV mean_RPM on Train data.
"""
import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from nptdms import TdmsFile
from scipy.signal import welch

DATA_ROOT = 'data/Train'
FS = 25600.0
FILE_INTERVAL_SEC = 600
FILE_DURATION_SEC = 60


def load_tdms(path):
    tdms = TdmsFile.read(path)
    chs = tdms.groups()[0].channels()
    return np.stack([ch[:] for ch in chs[:4]], axis=1)


def estimate_rpm_cepstrum(x4ch, fs=FS, rpm_min=500, rpm_max=2500, channel_strategy='sum_psd'):
    """Estimate RPM via real cepstrum peak.

    Real cepstrum = IFFT(log|FFT(x)|). A periodic signal in the spectrum
    (= harmonic comb) becomes a single peak at quefrency = 1/fundamental.
    Robust against single dominant resonance peaks.
    """
    if channel_strategy == 'sum_psd':
        chans = [x4ch[:, ci].astype(np.float64) for ci in range(x4ch.shape[1])]
    elif channel_strategy.startswith('ch'):
        ci = int(channel_strategy[2:]) - 1
        chans = [x4ch[:, ci].astype(np.float64)]
    else:
        raise ValueError(channel_strategy)

    cep_sum = None
    for x in chans:
        spec = np.fft.rfft(x)
        log_mag = np.log(np.abs(spec) + 1e-12)
        cep = np.fft.irfft(log_mag)
        cep_sum = cep if cep_sum is None else cep_sum + cep
    cepstrum = cep_sum / len(chans)

    quefrencies = np.arange(len(cepstrum)) / fs
    qe_min = 60.0 / rpm_max
    qe_max = 60.0 / rpm_min
    band = (quefrencies >= qe_min) & (quefrencies <= qe_max)

    qe_band = quefrencies[band]
    cep_band = cepstrum[band]
    peak = int(np.argmax(cep_band))
    qe_est = float(qe_band[peak])
    return 60.0 / qe_est


def estimate_rpm(x4ch, fs=FS, rpm_min=500, rpm_max=2500,
                 channel_strategy='sum_psd', n_harmonics=5):
    """Estimate RPM via harmonic-comb scoring.

    For each candidate fr in [rpm_min/60, rpm_max/60], score = sum of PSD at
    1xfr, 2xfr, ..., n_harmonics x fr. The best-scoring fr is the true 1xfr,
    because real rotation creates a comb of harmonics whereas a single tone
    (resonance, line noise) only matches at one harmonic.
    """
    # Combine channels — sum_psd avoids nonlinearity of magnitude
    if channel_strategy == 'sum_psd':
        chans = [x4ch[:, ci].astype(np.float64) for ci in range(x4ch.shape[1])]
    elif channel_strategy == 'ch1':
        chans = [x4ch[:, 0].astype(np.float64)]
    elif channel_strategy.startswith('ch'):
        ci = int(channel_strategy[2:]) - 1
        chans = [x4ch[:, ci].astype(np.float64)]
    else:
        raise ValueError(channel_strategy)

    # Average PSD across channels
    Pxx_sum = None
    for x in chans:
        f, Pxx = welch(x, fs=fs, nperseg=16384, noverlap=8192, window='hann')
        Pxx_sum = Pxx if Pxx_sum is None else Pxx_sum + Pxx
    Pxx = Pxx_sum / len(chans)

    fr_min = rpm_min / 60.0
    fr_max = rpm_max / 60.0

    # Fine sweep of candidate fundamentals
    fr_candidates = np.linspace(fr_min, fr_max, 1000)
    scores = np.zeros_like(fr_candidates)
    tol = 0.5  # Hz tolerance per harmonic

    for i, fr in enumerate(fr_candidates):
        for h in range(1, n_harmonics + 1):
            target = h * fr
            if target > f[-1]:
                break
            mask = (f >= target - tol) & (f <= target + tol)
            if mask.sum() > 0:
                # Use peak (max) within tolerance window
                scores[i] += Pxx[mask].max()

    best = int(np.argmax(scores))
    return float(fr_candidates[best] * 60.0)


def validate_train(tid, max_files=None, channel_strategy='sum_psd', method='cepstrum'):
    estimator = estimate_rpm_cepstrum if method == 'cepstrum' else estimate_rpm
    tdms_dir = f'{DATA_ROOT}/Train{tid}_Vibration'
    op_csv   = f'{DATA_ROOT}/Train{tid}_Operation.csv'
    files = sorted(glob.glob(f'{tdms_dir}/*.tdms'))
    if max_files:
        files = files[:max_files]

    op = pd.read_csv(op_csv, encoding='cp949')
    op.columns = op.columns.str.strip()
    t_op = op['Time[sec]'].values
    rpm  = op['Motor speed[rpm]'].values

    rows = []
    for k, f in enumerate(files):
        t0 = k * FILE_INTERVAL_SEC
        t1 = t0 + FILE_DURATION_SEC
        mask = (t_op >= t0) & (t_op <= t1)
        if mask.sum() > 0:
            rpm_meta = float(rpm[mask].mean())
        else:
            nearest = int(np.argmin(np.abs(t_op - t0)))
            rpm_meta = float(rpm[nearest])

        x4 = load_tdms(f)
        rpm_est = estimator(x4, channel_strategy=channel_strategy)

        rows.append({
            'tid': tid, 'file_idx': k,
            'rpm_meta': rpm_meta,
            'rpm_est':  rpm_est,
            'err_abs':  abs(rpm_est - rpm_meta),
            'err_pct':  100.0 * abs(rpm_est - rpm_meta) / max(rpm_meta, 1.0),
        })
    return pd.DataFrame(rows)


def plot_validation(df_all, save_path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, tid in zip(axes.flat, sorted(df_all['tid'].unique())):
        sub = df_all[df_all['tid'] == tid]
        ax.plot(sub['file_idx'], sub['rpm_meta'], 'k-', label='meta', linewidth=1.5)
        ax.plot(sub['file_idx'], sub['rpm_est'],  'r.', label='estimated', alpha=0.7)
        mae  = sub['err_abs'].mean()
        mape = sub['err_pct'].mean()
        ax.set_title(f'Train{tid}  MAE={mae:.1f}RPM  MAPE={mape:.2f}%')
        ax.set_xlabel('file index')
        ax.set_ylabel('RPM')
        ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    fig.savefig(save_path, dpi=110)
    plt.close(fig)
    print(f'Saved plot: {save_path}')


if __name__ == '__main__':
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else 'quick'
    max_files = 10 if mode == 'quick' else None
    tids = [1] if mode == 'quick' else [1, 2, 3, 4]

    all_rows = []
    for tid in tids:
        print(f'Train{tid}...', flush=True)
        df = validate_train(tid, max_files=max_files)
        print(f'  files={len(df)}  MAE={df.err_abs.mean():.1f}RPM  MAPE={df.err_pct.mean():.2f}%')
        print(df.head(10).to_string(index=False))
        all_rows.append(df)

    df_all = pd.concat(all_rows, ignore_index=True)
    out_csv = f'outputs/rpm_estimation_{mode}.csv'
    out_png = f'outputs/rpm_estimation_{mode}.png'
    os.makedirs('outputs', exist_ok=True)
    df_all.to_csv(out_csv, index=False)
    print(f'Saved: {out_csv}')
    print(f'\nOverall: MAE={df_all.err_abs.mean():.1f}RPM  MAPE={df_all.err_pct.mean():.2f}%')

    if mode != 'quick':
        plot_validation(df_all, out_png)
