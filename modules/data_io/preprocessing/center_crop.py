"""Center-crop a multichannel time series to a given duration."""
from __future__ import annotations

import numpy as np

from modules.params.signal_params import FS, MID_SEC


def crop(x: np.ndarray, seconds: float = MID_SEC, fs: float = FS) -> np.ndarray:
    """Return middle `seconds` worth of samples from `x` (shape (T, C))."""
    n_keep = int(seconds * fs)
    if x.shape[0] > n_keep:
        s = (x.shape[0] - n_keep) // 2
        x = x[s:s + n_keep]
    return x
