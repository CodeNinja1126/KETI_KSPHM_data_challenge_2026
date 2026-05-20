"""Anti-aliasing block-mean downsample along time axis (axis 0)."""
from __future__ import annotations

import numpy as np

from modules.params.signal_params import DOWNSAMPLE


def downsample(x: np.ndarray, factor: int = DOWNSAMPLE) -> np.ndarray:
    """Average-pool along axis 0 by `factor`.

    Acts as a low-pass anti-aliasing filter + decimation in one step.
    `x` shape (T, C) → (T // factor, C).
    """
    new_T = (x.shape[0] // factor) * factor
    return x[:new_T].reshape(-1, factor, x.shape[1]).mean(axis=1)
