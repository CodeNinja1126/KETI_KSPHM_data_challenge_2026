"""Blend base prediction with residual: final = base_pred + λ × residual."""
from __future__ import annotations

import numpy as np

from modules.params.stacking_params import ENSEMBLE_LAMBDA


def combine(base_pred: np.ndarray, residual: np.ndarray,
             lam: float = ENSEMBLE_LAMBDA) -> np.ndarray:
    return base_pred + lam * residual
