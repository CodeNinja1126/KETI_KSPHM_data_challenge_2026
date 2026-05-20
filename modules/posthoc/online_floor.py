"""Causal online_floor posthoc.

R0_obs(k) = median(pred_i + t_i for i ≤ k)   (uses only data up to step k)
R0(k)     = max(R0_obs(k), t_k + margin)
final_RUL(k) = max(0, R0(k) - t_k)
"""
from __future__ import annotations

import numpy as np

from modules.params.posthoc_params import POSTHOC_MARGIN, MIN_FILES

POSTHOC_ID = 'online_floor'


def apply(pred: np.ndarray, t: np.ndarray,
          margin: int = POSTHOC_MARGIN, min_files: int = MIN_FILES) -> np.ndarray:
    """Apply causal floor. pred, t are (n_files,) arrays sorted by time."""
    pred = np.asarray(pred, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    n = len(pred)
    out = np.zeros(n, dtype=np.float64)
    for k in range(n):
        if k < min_files - 1:
            out[k] = max(0.0, float(pred[k]))
            continue
        R0 = max(float(np.median(pred[:k + 1] + t[:k + 1])),
                  float(t[k]) + margin)
        out[k] = max(0.0, R0 - float(t[k]))
    return out
