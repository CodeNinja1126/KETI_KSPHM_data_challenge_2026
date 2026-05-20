"""Read a single .tdms file into a (N, 4) float32 array (4 vibration channels)."""
from __future__ import annotations

import numpy as np
from nptdms import TdmsFile

from modules.params.numeric_dtypes import DTYPE


def read(path: str | "Path") -> np.ndarray:
    """Load TDMS file. Returns (N, 4) float32 array, channels CH1..CH4 in order."""
    tdms = TdmsFile.read(path)
    chs = tdms.groups()[0].channels()
    x4 = np.stack([ch[:] for ch in chs[:4]], axis=1).astype(DTYPE)
    return x4
