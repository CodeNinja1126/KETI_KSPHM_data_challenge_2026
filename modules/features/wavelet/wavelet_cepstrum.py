"""wavelet_cepstrum: DWT + cepstrum features (Layer 2 plugin).

For each channel:
  - **Wavelet (DWT, db4 up to level 5)**: per-level relative energy and entropy.
    Captures multi-scale signal energy distribution — bearing degradation
    shifts energy from low-frequency (healthy) toward high-frequency (impact-
    dominated) sub-bands.
  - **Cepstrum**: top-5 peak quefrencies + amplitudes. Cepstrum (FFT of
    log-magnitude spectrum) decouples carrier from modulation — periodic
    impacts show up as a "rahmonic" series, which is more compact than the
    full envelope spectrum.

Thin pluggable wrapper over `src/wavelet_cepstrum.extract_for_file`. The
src library is the canonical implementation; this module only adapts the
function to the (train_id | test_id) interface used by Layer 2.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from modules.data_io import load_4ch_mid
from modules.data_io.tdms.list_tdms_files import list_train, list_test
from modules.params.numeric_dtypes import DTYPE
from modules.params.signal_params import FS, MID_SEC

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO / 'src') not in sys.path:
    sys.path.insert(0, str(_REPO / 'src'))
from wavelet_cepstrum import extract_for_file as _wc_extract  # noqa: E402

FEATURE_ID = 'wavelet_cepstrum'


def extract_one(x4: np.ndarray) -> np.ndarray:
    v, _ = _wc_extract(x4, FS, mid_sec=MID_SEC)
    return v.astype(DTYPE)


def extract_for_train(train_id: int) -> np.ndarray:
    return np.stack([extract_one(load_4ch_mid(p)) for p in list_train(train_id)],
                     axis=0).astype(DTYPE)


def extract_for_test(test_id: int) -> np.ndarray:
    return np.stack([extract_one(load_4ch_mid(p)) for p in list_test(test_id)],
                     axis=0).astype(DTYPE)
