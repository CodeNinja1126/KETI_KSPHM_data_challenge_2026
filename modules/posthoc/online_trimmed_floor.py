"""Causal online_trimmed_floor posthoc.

R0 estimated by a **trimmed mean** of past (pred + t) — discards the top and
bottom `trim` fraction before averaging. Bridges median (high trim) and mean
(zero trim): more robust than mean, more efficient than median.

R0_obs(k) = trimmed_mean(pred_i + t_i, trim) over i ≤ k
R0(k)     = max(R0_obs(k), t_k + margin)
final_RUL(k) = max(0, R0(k) - t_k)
"""
from __future__ import annotations

import numpy as np
from scipy.stats import trim_mean

from modules.params.posthoc_params import POSTHOC_MARGIN, MIN_FILES

POSTHOC_ID = 'online_trimmed_floor'

TRIM_FRACTION = 0.2     # discard top + bottom 20 % before averaging


def apply(pred: np.ndarray, t: np.ndarray,
          margin: int = POSTHOC_MARGIN, min_files: int = MIN_FILES,
          trim: float = TRIM_FRACTION) -> np.ndarray:
    pred = np.asarray(pred, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    n = len(pred)
    out = np.zeros(n, dtype=np.float64)
    for k in range(n):
        if k < min_files - 1:
            out[k] = max(0.0, float(pred[k]))
            continue
        window = pred[:k + 1] + t[:k + 1]
        R0_obs = float(trim_mean(window, proportiontocut=trim)) if len(window) >= 5 \
                  else float(np.median(window))
        R0 = max(R0_obs, float(t[k]) + margin)
        out[k] = max(0.0, R0 - float(t[k]))
    return out
