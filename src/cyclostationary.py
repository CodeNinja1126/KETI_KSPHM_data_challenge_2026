"""Lightweight cyclostationary helpers used by the modular pipeline.

These implementations are self-contained approximations so the GitHub-exported
pipeline can import and run without relying on an untracked local `src/`
module. They provide the subset of functions consumed by `modules/features`.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt, stft


def fast_sc(x: np.ndarray, fs: float, *, Nw: int, R: int, alpha_max_hz: float):
    """Approximate spectral correlation surface via STFT power modulation."""
    x = np.asarray(x, dtype=np.float32)
    if len(x) < Nw:
        return None, None, None
    _, f, Zxx = stft(
        x,
        fs=fs,
        window='hann',
        nperseg=Nw,
        noverlap=max(Nw - R, 0),
        nfft=Nw,
        boundary=None,
        padded=False,
    )
    power = np.abs(Zxx) ** 2
    power_zero = power - power.mean(axis=1, keepdims=True)
    coh = np.abs(np.fft.rfft(power_zero, axis=1))
    alpha = np.fft.rfftfreq(power.shape[1], d=R / fs)
    keep = alpha <= alpha_max_hz
    return alpha[keep], f, coh[:, keep].T


def cms_features(alpha: np.ndarray, f: np.ndarray, coh: np.ndarray) -> dict[str, float]:
    """10 summary features from an approximate spectral correlation surface."""
    if alpha is None or f is None or coh is None or coh.size == 0:
        return {
            'cms_mean': 0.0, 'cms_max': 0.0, 'cms_p95': 0.0, 'cms_energy': 0.0, 'cms_peak_alpha': 0.0,
            'cms_low_int': 0.0, 'cms_mid_int': 0.0, 'cms_high_int': 0.0, 'cms_entropy': 0.0, 'cms_mean_all_band': 0.0,
        }
    cms = coh.mean(axis=1)
    low = (alpha >= 1) & (alpha < 50)
    mid = (alpha >= 50) & (alpha < 200)
    high = (alpha >= 200) & (alpha < 500)
    p = cms / (cms.sum() + 1e-12)
    p_safe = np.clip(p, 1e-12, None)
    return {
        'cms_mean': float(cms.mean()),
        'cms_max': float(cms.max()),
        'cms_p95': float(np.percentile(cms, 95)),
        'cms_energy': float(np.sqrt(np.mean(cms ** 2))),
        'cms_peak_alpha': float(alpha[int(np.argmax(cms))]),
        'cms_low_int': float(cms[low].sum()) if low.any() else 0.0,
        'cms_mid_int': float(cms[mid].sum()) if mid.any() else 0.0,
        'cms_high_int': float(cms[high].sum()) if high.any() else 0.0,
        'cms_entropy': float(-(p * np.log(p_safe)).sum()),
        'cms_mean_all_band': float(coh.mean()),
    }


def spectral_kurtosis(x: np.ndarray, fs: float, *, Nw: int, R: int):
    """Approximate spectral kurtosis from STFT bins."""
    x = np.asarray(x, dtype=np.float32)
    _, f, Zxx = stft(
        x,
        fs=fs,
        window='hann',
        nperseg=Nw,
        noverlap=max(Nw - R, 0),
        nfft=Nw,
        boundary=None,
        padded=False,
    )
    p2 = np.abs(Zxx) ** 2
    p4 = p2 ** 2
    sk = p4.mean(axis=1) / (p2.mean(axis=1) ** 2 + 1e-20) - 2.0
    return f, sk


def kurtogram_features(x: np.ndarray, fs: float) -> dict[str, float]:
    """Simple band-wise impulsiveness / envelope summaries."""
    x = np.asarray(x, dtype=np.float32)
    bands = [
        (50, 500),
        (500, 1500),
        (1500, 3500),
        (3500, 6500),
        (6500, 10000),
        (10000, 12500),
    ]
    out: dict[str, float] = {}
    nyq = fs / 2.0
    eps = 1e-12

    for idx, (lo, hi) in enumerate(bands, start=1):
        hi_eff = min(hi, nyq * 0.99)
        if hi_eff <= lo:
            filtered = np.zeros_like(x)
        else:
            sos = butter(4, [lo / nyq, hi_eff / nyq], btype='bandpass', output='sos')
            filtered = sosfiltfilt(sos, x)
        centered = filtered - filtered.mean()
        var = np.mean(centered ** 2)
        bp_kurt = np.mean(centered ** 4) / (var ** 2 + eps) - 3.0

        env = np.abs(hilbert(filtered))
        env_centered = env - env.mean()
        env_var = np.mean(env_centered ** 2)
        env_kurt = np.mean(env_centered ** 4) / (env_var ** 2 + eps) - 3.0

        spec = np.abs(np.fft.rfft(env))
        freqs = np.fft.rfftfreq(len(env), d=1.0 / fs)
        peak_idx = int(np.argmax(spec)) if len(spec) else 0

        out[f'band{idx}_bp_kurt'] = float(bp_kurt)
        out[f'band{idx}_env_kurt'] = float(env_kurt)
        out[f'band{idx}_env_spec_l2'] = float(np.sqrt(np.mean(spec ** 2))) if len(spec) else 0.0
        out[f'band{idx}_env_peak_amp'] = float(spec[peak_idx]) if len(spec) else 0.0
        out[f'band{idx}_env_peak_freq'] = float(freqs[peak_idx]) if len(freqs) else 0.0
    return out
