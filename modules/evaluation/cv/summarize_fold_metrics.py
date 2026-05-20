"""Summarize per-fold CV details into mean ± std + per-fold dict."""
from __future__ import annotations

import numpy as np


def summarize(details: list[dict]) -> dict:
    cs_list = [d['cs'] for d in details]
    return {
        'mean': float(np.mean(cs_list)),
        'std': float(np.std(cs_list)),
        'per_fold': [{'fold': d['fold'], 'n': d['n'], 'cs': d['cs']} for d in details],
    }
