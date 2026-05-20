"""Non-causal offline_floor (comparison only, NOT used for submission).

Uses all (pred + t) at once to estimate R0; equivalent to online_floor's last
step applied to every step.
"""
from __future__ import annotations

import numpy as np

from modules.params.posthoc_params import POSTHOC_MARGIN

POSTHOC_ID = 'offline_floor'


def apply(pred: np.ndarray, t: np.ndarray, margin: int = POSTHOC_MARGIN) -> np.ndarray:
    """Apply global-median (non-causal) floor."""
    pred = np.asarray(pred, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    R0 = max(float(np.median(pred + t)), float(t.max()) + margin)
    return np.maximum(0.0, R0 - t).astype(np.float64)
