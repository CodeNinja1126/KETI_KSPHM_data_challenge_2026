"""Split a downsampled (T, C) array into non-overlapping segments for base inference."""
from __future__ import annotations

import numpy as np

from modules.params.signal_params import SEG_LEN


def split(x: np.ndarray, seg_len: int = SEG_LEN) -> np.ndarray:
    """Split (T, C) → (n_segs, seg_len, C). Trailing samples are dropped."""
    n_segs = x.shape[0] // seg_len
    segs = x[:n_segs * seg_len].reshape(n_segs, seg_len, x.shape[1])
    return segs
