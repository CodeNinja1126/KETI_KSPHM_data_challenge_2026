"""envelope_spectrum: Hilbert-envelope spectrum features (Layer 2 plugin).

For each of the 4 channels in a file, extracts 7 stats:
  - 5 harmonic-band energies of the envelope PSD at k * f_r (k = 1..5)
  - dominant peak frequency in the envelope spectrum (excluding f_r) up to 500 Hz
  - log-amplitude of that peak

Total: 7 stats × 4 channels = 28 features per file.

Why envelope spectrum: bearing localised defects produce **amplitude
modulation** of high-frequency resonances. The envelope (|analytic signal|)
demodulates this carrier, exposing fault-related sidebands as low-frequency
peaks. Harmonic energies at integer multiples of the shaft frequency f_r
quantify imbalance / misalignment; off-shaft peaks in 0..500 Hz indicate
BPFO / BPFI / BSF candidates.

f_r is estimated from channel 0's 5–200 Hz Welch PSD (no Operation csv
needed, so this works identically for train and test bearings).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import hilbert, welch, find_peaks

from modules.data_io import load_4ch_mid
from modules.data_io.tdms.list_tdms_files import list_train, list_test
from modules.params.numeric_dtypes import DTYPE
from modules.params.signal_params import FS

FEATURE_ID = 'envelope_spectrum'

N_HARMONICS = 5
HARMONIC_BANDWIDTH_HZ = 2.0
PEAK_BAND_UPPER_HZ = 500.0
N_STATS_PER_CHANNEL = 7
N_CHANNELS = 4


def _estimate_shaft_freq(seg_1ch: np.ndarray, fs: float = FS,
                          nperseg: int = 16384,
                          low_hz: float = 5.0, high_hz: float = 200.0) -> float:
    """Strongest spectral peak in [low_hz, high_hz] — shaft 1x candidate."""
    x = np.asarray(seg_1ch, dtype=np.float64).ravel()
    nperseg = min(nperseg, len(x))
    f, P = welch(x, fs=fs, nperseg=nperseg, window='hann')
    band = (f >= low_hz) & (f <= high_hz)
    if not band.any():
        return float('nan')
    peaks, _ = find_peaks(P[band], height=P[band].max() * 0.1)
    if len(peaks) == 0:
        return float(f[band][np.argmax(P[band])])
    return float(f[band][peaks[np.argmax(P[band][peaks])]])


def _one_channel(x_1ch: np.ndarray, f_r: float, fs: float = FS) -> np.ndarray:
    """Returns 7 stats for a single channel given the shaft frequency f_r."""
    out = np.zeros(N_STATS_PER_CHANNEL, dtype=DTYPE)
    if not np.isfinite(f_r) or f_r <= 0:
        return out
    env = np.abs(hilbert(x_1ch.astype(np.float64)))
    env -= env.mean()
    nperseg = min(16384, len(env))
    f, P = welch(env, fs=fs, nperseg=nperseg, window='hann')
    for k in range(1, N_HARMONICS + 1):
        target = k * f_r
        mask = (f >= target - HARMONIC_BANDWIDTH_HZ) & (f <= target + HARMONIC_BANDWIDTH_HZ)
        out[k - 1] = float(np.log1p(P[mask].sum())) if mask.any() else 0.0
    off_shaft = (f >= f_r * 1.5) & (f <= PEAK_BAND_UPPER_HZ)
    if off_shaft.any():
        peak_i = int(np.argmax(P[off_shaft]))
        out[5] = float(f[off_shaft][peak_i])
        out[6] = float(np.log1p(P[off_shaft][peak_i]))
    return out


def extract_one(x4: np.ndarray) -> np.ndarray:
    f_r = _estimate_shaft_freq(x4[:, 0])
    rows = [_one_channel(x4[:, c], f_r) for c in range(N_CHANNELS)]
    return np.concatenate(rows).astype(DTYPE)


def extract_for_train(train_id: int) -> np.ndarray:
    return np.stack([extract_one(load_4ch_mid(p)) for p in list_train(train_id)],
                     axis=0).astype(DTYPE)


def extract_for_test(test_id: int) -> np.ndarray:
    return np.stack([extract_one(load_4ch_mid(p)) for p in list_test(test_id)],
                     axis=0).astype(DTYPE)
