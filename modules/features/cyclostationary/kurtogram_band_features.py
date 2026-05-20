"""Kurtogram features — 30 stats per channel (6 bands × 5 stats).

Bands (Hz): (50,500), (500,1500), (1500,3500), (3500,6500), (6500,10000),
(10000,12500).
Per band: bp_kurt, env_kurt, env_spec_l2, env_peak_amp, env_peak_freq.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(_REPO))

from src.cyclostationary import kurtogram_features as _kurtogram_features  # noqa: E402


def extract_numpy(x: np.ndarray, fs: float) -> dict[str, float]:
    """30 stats for one 1-D signal."""
    return _kurtogram_features(x, fs)
