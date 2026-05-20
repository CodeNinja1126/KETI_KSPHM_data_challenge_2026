"""Per-segment z-normalize + clip — must match training-time preprocessing."""
from __future__ import annotations

import numpy as np

from modules.params.numeric_dtypes import DTYPE, ZNORM_CLIP


def znormalize(seg_ct: np.ndarray) -> np.ndarray:
    """Z-normalize each segment along the time axis, clip to [-ZNORM_CLIP, +ZNORM_CLIP].

    Input shape: (n_segs, 4, T) — channel-first.
    Output: same shape, std<1e-6 channels replaced by 1.0 to avoid divide-by-zero.
    """
    out = np.empty_like(seg_ct, dtype=DTYPE)
    for i in range(seg_ct.shape[0]):
        s = seg_ct[i].astype(DTYPE, copy=True)
        m_ = s.mean(axis=1, keepdims=True)
        std_ = s.std(axis=1, keepdims=True)
        std_[std_ < 1e-6] = 1.0
        out[i] = np.clip((s - m_) / std_, -ZNORM_CLIP, ZNORM_CLIP).astype(DTYPE)
    return out
