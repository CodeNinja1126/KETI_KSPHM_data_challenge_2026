"""Causal online_mean_floor posthoc.

Same structure as online_floor but estimates R0 with the **mean** (not median)
of past (pred + t).

R0_obs(k) = mean(pred_i + t_i for i ≤ k)        # mean instead of median
R0(k)     = max(R0_obs(k), t_k + margin)
final_RUL(k) = max(0, R0(k) - t_k)

Trade-off: mean is more sample-efficient than median (lower variance) but
less robust to outlier predictions early in the trajectory.
"""
from __future__ import annotations

import numpy as np

from modules.params.posthoc_params import POSTHOC_MARGIN, MIN_FILES

POSTHOC_ID = 'online_mean_floor'


def apply(pred: np.ndarray, t: np.ndarray,
          margin: int = POSTHOC_MARGIN, min_files: int = MIN_FILES) -> np.ndarray:
    pred = np.asarray(pred, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    n = len(pred)
    out = np.zeros(n, dtype=np.float64)
    for k in range(n):
        if k < min_files - 1:
            out[k] = max(0.0, float(pred[k]))
            continue
        R0 = max(float(np.mean(pred[:k + 1] + t[:k + 1])),
                  float(t[k]) + margin)
        out[k] = max(0.0, R0 - float(t[k]))
    return out
