"""Causal r0_prior_blend_floor posthoc.

Blends a **fixed prior R0** (estimated globally from train trajectories) with
the **online (running median) R0**, weighting the prior more strongly early
on (when few samples are available) and the online estimate more strongly as
the trajectory progresses.

w_online(k) = min(1, k / blend_n)
R0_blend(k) = (1 - w_online) * R0_PRIOR + w_online * online_median(k)
R0(k)       = max(R0_blend(k), t_k + margin)
final_RUL(k) = max(0, R0(k) - t_k)

R0_PRIOR is the median of train bearings' total lives. Setting blend_n=0
recovers online_floor (no prior); blend_n=∞ recovers a fixed-prior floor.

Source: us066_tt_prior_fine.py "tt_prior_blend" — renamed for clarity.
"""
from __future__ import annotations

import numpy as np

from modules.params.posthoc_params import POSTHOC_MARGIN, MIN_FILES

POSTHOC_ID = 'r0_prior_blend_floor'

# Median total life across train bearings (default fallback if user has no
# Operation csv access). Computed once from KETI 2026 train set:
#   Train1=72000, Train2=67800, Train3=66000, Train4=64200 → median ≈ 66900.
R0_PRIOR_SECONDS = 66900.0
BLEND_N_FILES = 30         # online weight reaches 1.0 at file index 30


def apply(pred: np.ndarray, t: np.ndarray,
          margin: int = POSTHOC_MARGIN, min_files: int = MIN_FILES,
          r0_prior: float = R0_PRIOR_SECONDS,
          blend_n: int = BLEND_N_FILES) -> np.ndarray:
    pred = np.asarray(pred, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    n = len(pred)
    out = np.zeros(n, dtype=np.float64)
    for k in range(n):
        if k < min_files - 1:
            out[k] = max(0.0, float(pred[k]))
            continue
        online_med = float(np.median(pred[:k + 1] + t[:k + 1]))
        w_online = min(1.0, (k + 1) / float(max(blend_n, 1)))
        R0_blend = (1.0 - w_online) * r0_prior + w_online * online_med
        R0 = max(R0_blend, float(t[k]) + margin)
        out[k] = max(0.0, R0 - float(t[k]))
    return out
