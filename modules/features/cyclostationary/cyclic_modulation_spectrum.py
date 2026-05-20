"""Cyclic Modulation Spectrum (CMS) features — 10 stats per (signal, Nw) call.

Wraps the numpy backend (src.cyclostationary.fast_sc + cms_features) when used
with the default 4-channel pipeline. A torch backend version is provided for the
auxiliary CSC path (configurable Nw, batched on GPU when available).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(_REPO))

from src.cyclostationary import fast_sc as _fast_sc, cms_features as _cms_features  # noqa: E402

from modules.params.numeric_dtypes import DTYPE
from modules.params.feature_params import ALPHA_MAX_HZ


_EMPTY_KEYS = (
    'cms_mean', 'cms_max', 'cms_p95', 'cms_energy', 'cms_peak_alpha',
    'cms_low_int', 'cms_mid_int', 'cms_high_int', 'cms_entropy', 'cms_mean_all_band',
)


def extract_numpy(x: np.ndarray, fs: float, nw: int) -> dict[str, float]:
    """CMS 10 statistics for one 1-D signal (numpy backend, configurable Nw).

    The R (hop) is locked to nw // 4. Returns a dict — sorted keys give a
    reproducible 10-D feature vector.
    """
    alpha, f, coh = _fast_sc(x, fs, Nw=nw, R=nw // 4, alpha_max_hz=ALPHA_MAX_HZ)
    if alpha is None:
        return {k: 0.0 for k in _EMPTY_KEYS}
    feats = _cms_features(alpha, f, coh)
    # _cms_features uses internal band keys identical to _EMPTY_KEYS
    return feats


def extract_torch_batch(x_batch, fs: float, nw: int):
    """CMS 10 statistics for a batched (B, T) torch tensor.

    Returns (B, 10) torch tensor of CMS stats per signal (same definitions as
    extract_numpy). Used for auxiliary CSC at Nw=384 for GPU acceleration.
    """
    import torch
    R = nw // 4
    win = torch.hann_window(nw, device=x_batch.device, dtype=x_batch.dtype)
    X = torch.stft(x_batch, n_fft=nw, hop_length=R, win_length=nw,
                    window=win, return_complex=True, center=False)
    pow2 = X.real ** 2 + X.imag ** 2
    M = pow2.shape[-1]
    pow2_zero = pow2 - pow2.mean(dim=-1, keepdim=True)
    Y = torch.fft.rfft(pow2_zero, dim=-1)
    fs_block = fs / R
    alpha = torch.fft.rfftfreq(M, d=1.0 / fs_block, device=x_batch.device)
    keep = alpha <= ALPHA_MAX_HZ
    alpha = alpha[keep]; Y = Y[..., keep]
    psd = pow2.mean(dim=-1, keepdim=True)
    coh = Y.abs() / (psd + 1e-12)

    cms = coh.mean(dim=1)
    B = cms.shape[0]
    out = torch.empty(B, 10, device=cms.device, dtype=cms.dtype)
    out[:, 0] = cms.mean(dim=-1)
    out[:, 1] = cms.amax(dim=-1)
    out[:, 2] = torch.quantile(cms, 0.95, dim=-1)
    out[:, 3] = cms.square().mean(dim=-1).sqrt()
    out[:, 4] = alpha[cms.argmax(dim=-1)]
    m_low = (alpha >= 1) & (alpha < 50)
    m_mid = (alpha >= 50) & (alpha < 200)
    m_high = (alpha >= 200) & (alpha < 500)
    out[:, 5] = cms[:, m_low].sum(dim=-1) if m_low.any() else 0.0
    out[:, 6] = cms[:, m_mid].sum(dim=-1) if m_mid.any() else 0.0
    out[:, 7] = cms[:, m_high].sum(dim=-1) if m_high.any() else 0.0
    p = cms / (cms.sum(dim=-1, keepdim=True) + 1e-12)
    p_safe = p.clamp(min=1e-12)
    out[:, 8] = -(p * p_safe.log()).sum(dim=-1)
    out[:, 9] = coh.mean(dim=(1, 2))
    return out
