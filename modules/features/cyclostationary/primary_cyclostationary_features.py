"""Primary CSC: full feature set (CMS + SK + Kurtogram) on selected channels.

Default config matches the current submission:
  Nw = 512, channels = (2, 3), include_kurtogram = True → 44 stats/channel = 88 dim
"""
from __future__ import annotations

import numpy as np

from modules.data_io import load_4ch_mid
from modules.data_io.tdms.list_tdms_files import list_train, list_test
from modules.features.cyclostationary.cyclic_modulation_spectrum import extract_numpy as _cms
from modules.features.cyclostationary.spectral_kurtosis_features import extract_numpy as _sk
from modules.features.cyclostationary.kurtogram_band_features import extract_numpy as _kurt
from modules.params.feature_params import NPY_NW, PRIMARY_CHANNELS
from modules.params.numeric_dtypes import DTYPE
from modules.params.signal_params import FS

FEATURE_ID = 'csc_primary'


def _per_channel(x_1ch: np.ndarray, fs: float, nw: int) -> np.ndarray:
    feats = {}
    feats.update(_cms(x_1ch, fs, nw=nw))
    feats.update(_sk(x_1ch, fs, nw=256))
    feats.update(_kurt(x_1ch, fs))
    keys = sorted(feats.keys())
    return np.asarray([feats[k] for k in keys], dtype=DTYPE)


def extract_one(x4: np.ndarray, nw: int = NPY_NW,
                channels: tuple[int, ...] = PRIMARY_CHANNELS) -> np.ndarray:
    """One file's primary CSC vector (channels concatenated). Returns 1-D array."""
    return np.concatenate([_per_channel(x4[:, c].astype(DTYPE), FS, nw) for c in channels])


def extract_for_train(train_id: int, nw: int = NPY_NW,
                       channels: tuple[int, ...] = PRIMARY_CHANNELS) -> np.ndarray:
    """All-files (n_files, d) primary CSC array for one train bearing."""
    files = list_train(train_id)
    rows = []
    for path in files:
        x4 = load_4ch_mid(path)
        rows.append(extract_one(x4, nw=nw, channels=channels))
    return np.stack(rows, axis=0).astype(DTYPE)


def extract_for_test(test_id: int, nw: int = NPY_NW,
                      channels: tuple[int, ...] = PRIMARY_CHANNELS) -> np.ndarray:
    """All-files (n_files, d) primary CSC array for one test bearing."""
    files = list_test(test_id)
    rows = []
    for path in files:
        x4 = load_4ch_mid(path)
        rows.append(extract_one(x4, nw=nw, channels=channels))
    return np.stack(rows, axis=0).astype(DTYPE)
