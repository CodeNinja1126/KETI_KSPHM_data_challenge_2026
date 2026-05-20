"""Top-4 hand-picked harmonic band energies (utility, not in default pipeline).

Ported from extract_top4_features.ipynb. Computes 4 features per file:
  Ch2_BPFI_3x, Ch3_BPFI_3x, Ch3_BSF_3x, Ch1_BPFI_3x.

Each is the RPM-corrected energy in a ±5 Hz band centered on
  fbase × (RPM / 1000) × harmonic_order
where fbase = 140 Hz (BPFI) or 55 Hz (BSF), and the raw energy is divided by
(RPM / 1000)² to compensate for RPM-dependent vibration amplitude scaling.

Callable as a standalone utility:
    python -m modules.features.harmonic.top4_harmonic_bands
which writes outputs/results/top4_features_dataset.csv across all 4 Trains.
"""
from __future__ import annotations

import numpy as np
from nptdms import TdmsFile
from scipy.fft import fft, fftfreq

from modules.data_io.operation.read_operation_csv import read as _read_op
from modules.data_io.tdms.list_tdms_files import list_train, list_test
from modules.params.numeric_dtypes import DTYPE
from modules.params.paths import DATA_TRAIN, RESULTS_DIR
from modules.params.signal_params import FS

FEATURE_ID = 'top4_harmonic'

# Bearing characteristic frequencies (base values at RPM = 1000)
_BPFI_BASE = 140.0
_BSF_BASE = 55.0
_FAULT_BASES = {'BPFI': _BPFI_BASE, 'BSF': _BSF_BASE}

# Top-4 (channel, fault type, harmonic order) — channels here are 1-INDEXED
# matching the notebook. We map them to 0-indexed at the channels[] read site.
_TOP4_CONFIGS = [
    (2, 'BPFI', 3),    # Ch2_BPFI_3x
    (3, 'BPFI', 3),    # Ch3_BPFI_3x
    (3, 'BSF',  3),    # Ch3_BSF_3x
    (1, 'BPFI', 3),    # Ch1_BPFI_3x
]


def _band_energy(yf: np.ndarray, xf: np.ndarray,
                  freq_center: float, window: float = 5.0) -> float:
    """Sum of |yf| over [freq_center - window, freq_center + window] Hz."""
    mask = (xf >= freq_center - window) & (xf <= freq_center + window)
    return float(np.sum(yf[mask]))


def _per_file_top4(tdms_path, rpm: float) -> np.ndarray:
    """Compute the 4 RPM-corrected energies for one TDMS file. Returns (4,) float32."""
    ratio = (rpm / 1000.0) if rpm > 0 else 1.0
    tdms = TdmsFile.read(str(tdms_path))
    channels = tdms.groups()[0].channels()
    out = np.zeros(4, dtype=DTYPE)
    for k, (ch_1idx, fault, har) in enumerate(_TOP4_CONFIGS):
        ch_0idx = ch_1idx - 1
        if ch_0idx >= len(channels):
            out[k] = 0.0
            continue
        data = channels[ch_0idx].read_data()
        N = len(data)
        yf = np.abs(fft(data))[:N // 2]
        xf = fftfreq(N, 1.0 / FS)[:N // 2]
        target_freq = _FAULT_BASES[fault] * ratio * har
        raw = _band_energy(yf, xf, target_freq)
        out[k] = raw / (ratio ** 2 + 1e-8)
    return out


def _per_file_rpm(op_csv_path, file_idx: int) -> float:
    """Mean RPM over the (file_idx × 600, file_idx × 600 + 60) sec window."""
    df_op = _read_op(op_csv_path)
    df_op.columns = df_op.columns.str.strip()
    t = df_op['Time[sec]'].to_numpy()
    rpm = df_op['Motor speed[rpm]'].to_numpy()
    start = file_idx * 600.0
    end = start + 60.0
    m = (t >= start) & (t <= end)
    return float(np.mean(rpm[m])) if m.any() else float(rpm[np.argmin(np.abs(t - start))])


def extract_for_train(train_id: int) -> np.ndarray:
    """Returns (n_files, 4) float32 RPM-corrected harmonic band energies."""
    files = list_train(train_id)
    op_csv = DATA_TRAIN / f'Train{train_id}_Operation.csv'
    if not op_csv.exists():
        # Without Operation CSV we cannot RPM-correct → fall back to zeros
        return np.zeros((len(files), 4), dtype=DTYPE)
    rows = []
    for fi, fpath in enumerate(files):
        rpm = _per_file_rpm(op_csv, fi)
        rows.append(_per_file_top4(fpath, rpm))
    return np.stack(rows, axis=0).astype(DTYPE)


def extract_for_test(test_id: int) -> np.ndarray:
    """Test bearings have no Operation CSV → no RPM correction available.

    Returns zeros (signaling that this feature is undefined for test). This
    matches the original notebook scope (top4 was a Train-only diagnostic).
    """
    files = list_test(test_id)
    return np.zeros((len(files), 4), dtype=DTYPE)


def _main():
    """Standalone CLI: regenerate outputs/results/top4_features_dataset.csv."""
    import pandas as pd
    records = []
    for tid in (1, 2, 3, 4):
        feats = extract_for_train(tid)
        files = list_train(tid)
        op_csv = DATA_TRAIN / f'Train{tid}_Operation.csv'
        for fi, fpath in enumerate(files):
            rpm = _per_file_rpm(op_csv, fi) if op_csv.exists() else float('nan')
            rec = {
                'Train': tid,
                'time_sec': fi * 600,
                'time_hr': fi * 600 / 3600.0,
                'RPM': rpm,
            }
            for k, (ch, fault, har) in enumerate(_TOP4_CONFIGS):
                rec[f'Ch{ch}_{fault}_{har}x'] = float(feats[fi, k])
            records.append(rec)
    out_path = RESULTS_DIR / 'top4_features_dataset.csv'
    pd.DataFrame(records).to_csv(out_path, index=False)
    print(f'Wrote {out_path} ({len(records)} rows)')


if __name__ == '__main__':
    _main()
