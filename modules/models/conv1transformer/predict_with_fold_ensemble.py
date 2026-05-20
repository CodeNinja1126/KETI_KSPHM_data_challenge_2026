"""4-fold ensemble inference: mean of denormalized RUL_norm across folds."""
from __future__ import annotations

import numpy as np
import torch

from modules.models.conv1transformer.z_score_normalize import znormalize
from modules.params.numeric_dtypes import DTYPE


def predict(models: dict, target_stats: dict, segs: np.ndarray) -> np.ndarray:
    """segs: (n_segs, SEG_LEN, 4) → (n_segs,) float32 in [0, 1].

    Used at test time only. Each fold's prediction is independently denormalized
    using that fold's (y_mean, y_std), then averaged.
    """
    if len(segs) == 0:
        return np.zeros(0, dtype=DTYPE)
    device = next(iter(models.values())).parameters().__next__().device
    seg_ct = segs.transpose(0, 2, 1).astype(DTYPE)
    seg_zn = znormalize(seg_ct)
    xt = torch.from_numpy(seg_zn).to(device)
    preds_per_fold = []
    for tid, model in models.items():
        y_mean, y_std = target_stats[tid]
        with torch.no_grad():
            pz = model(xt).cpu().numpy()
        preds_per_fold.append(np.clip(np.maximum(pz * y_std + y_mean, 0.0), 0.0, 1.0))
    return np.mean(np.stack(preds_per_fold, axis=0), axis=0).astype(DTYPE)
