"""Compute residual target y = actual_RUL − base_pred."""
from __future__ import annotations

import numpy as np


def build(actual_rul: np.ndarray, base_pred: np.ndarray) -> np.ndarray:
    """Returns (n_files,) residual: positive if base_pred under-shot actual."""
    return (actual_rul - base_pred).astype(np.float64)
