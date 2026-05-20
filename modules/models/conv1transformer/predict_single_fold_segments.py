"""One-fold Conv1Transformer inference on a batch of segments.

Z-norm preprocessing + denormalization with the fold's (y_mean, y_std). Output
is clipped to [0, 1] to stay in the valid RUL_norm range.
"""
from __future__ import annotations

import numpy as np
import torch

from modules.models.conv1transformer.z_score_normalize import znormalize
from modules.params.numeric_dtypes import DTYPE


def predict(model: torch.nn.Module, segs: np.ndarray,
            y_mean: float, y_std: float) -> np.ndarray:
    """segs: (n_segs, SEG_LEN, 4) → (n_segs,) float32 RUL_norm in [0, 1]."""
    if len(segs) == 0:
        return np.zeros(0, dtype=DTYPE)
    device = next(model.parameters()).device
    seg_ct = segs.transpose(0, 2, 1).astype(DTYPE)            # (n, C, T)
    seg_zn = znormalize(seg_ct)
    xt = torch.from_numpy(seg_zn).to(device)
    with torch.no_grad():
        pred_z = model(xt).cpu().numpy()
    pred_target = np.maximum(pred_z * y_std + y_mean, 0.0)
    pred_norm = np.clip(pred_target, 0.0, 1.0)
    return pred_norm.astype(DTYPE)
