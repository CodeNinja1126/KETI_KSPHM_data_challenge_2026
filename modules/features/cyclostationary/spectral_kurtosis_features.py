"""Spectral Kurtosis aggregates — 4 stats per (signal, Nw) call."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(_REPO))

from src.cyclostationary import spectral_kurtosis as _spectral_kurtosis  # noqa: E402

from modules.params.numeric_dtypes import DTYPE


def extract_numpy(x: np.ndarray, fs: float, nw: int = 256) -> dict[str, float]:
    """4 SK stats for one 1-D signal."""
    f_sk, sk = _spectral_kurtosis(x, fs, Nw=nw, R=nw // 4)
    return {
        'sk_max':         float(sk.max()),
        'sk_p95':         float(np.percentile(sk, 95)),
        'sk_mean_pos':    float(sk[sk > 0].mean()) if (sk > 0).any() else 0.0,
        'sk_argmax_freq': float(f_sk[int(np.argmax(sk))]),
    }


def extract_torch_batch(x_batch, fs: float, nw: int):
    """4 SK stats for batched (B, T) torch tensor."""
    import torch
    R = nw // 4
    win = torch.hann_window(nw, device=x_batch.device, dtype=x_batch.dtype)
    X = torch.stft(x_batch, n_fft=nw, hop_length=R, win_length=nw,
                    window=win, return_complex=True, center=False)
    pow2 = X.real ** 2 + X.imag ** 2
    pow4 = pow2 ** 2
    sk = pow4.mean(dim=-1) / (pow2.mean(dim=-1) ** 2 + 1e-20) - 2.0
    f = torch.fft.rfftfreq(nw, d=1.0 / fs, device=x_batch.device)
    B = sk.shape[0]
    out = torch.empty(B, 4, device=sk.device, dtype=sk.dtype)
    out[:, 0] = sk.amax(dim=-1)
    out[:, 1] = torch.quantile(sk, 0.95, dim=-1)
    sk_pos = sk.clamp(min=0)
    n_pos = (sk > 0).float().sum(dim=-1).clamp(min=1)
    out[:, 2] = sk_pos.sum(dim=-1) / n_pos
    out[:, 3] = f[sk.argmax(dim=-1)]
    return out
