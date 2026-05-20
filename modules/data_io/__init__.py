"""Combined helpers used by base models when they need a full preprocessed signal."""
from __future__ import annotations

import numpy as np

from modules.data_io.tdms.read_tdms import read as _read_tdms
from modules.data_io.preprocessing.center_crop import crop as _center_crop
from modules.data_io.preprocessing.block_mean_downsample import downsample as _block_mean
from modules.data_io.preprocessing.split_segments import split as _split
from modules.params.numeric_dtypes import DTYPE


def load_4ch_mid(path) -> np.ndarray:
    """Read TDMS → middle 10 s → (n_keep, 4) float32 (no downsample)."""
    x4 = _read_tdms(path)
    return _center_crop(x4)


def load_4ch_segments(path) -> np.ndarray:
    """Read TDMS → crop → downsample → split into segments.

    Returns (n_segs, SEG_LEN, 4) ready for Conv1Transformer inference.
    """
    x4 = _read_tdms(path)
    x4_ds = _block_mean(x4)
    return _split(x4_ds).astype(DTYPE)
