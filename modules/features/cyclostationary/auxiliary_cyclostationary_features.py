"""Auxiliary CSC: CMS + SK (no Kurtogram) on one channel at a different Nw.

Default config matches the current submission:
  Nw = 384, channel = 3 (0-indexed = ch4 = Rear Vertical), groups = (cms, sk)
  → 14 dim/file. Torch backend (uses GPU if available).
"""
from __future__ import annotations

import numpy as np

from modules.data_io import load_4ch_mid
from modules.data_io.tdms.list_tdms_files import list_train, list_test
from modules.features.cyclostationary.cyclic_modulation_spectrum import extract_torch_batch as _cms_batch
from modules.features.cyclostationary.spectral_kurtosis_features import extract_torch_batch as _sk_batch
from modules.params.feature_params import AUX_NW, AUX_CHANNEL
from modules.params.numeric_dtypes import DTYPE
from modules.params.signal_params import FS

FEATURE_ID = 'csc_aux'


def _extract_batch(x4_batch: np.ndarray, channel: int, nw: int) -> np.ndarray:
    """x4_batch: (B, T, 4) numpy. Returns (B, 14) numpy."""
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    xt = torch.from_numpy(x4_batch).to(device)
    # Per-segment normalize before CSC (matches notebook)
    m = xt.mean(dim=1, keepdim=True)
    s = xt.std(dim=1, keepdim=True) + 1e-6
    xn = (xt - m) / s
    xc = xn[..., channel]                                     # (B, T)
    cms = _cms_batch(xc, FS, nw=nw)                            # (B, 10)
    sk = _sk_batch(xc, FS, nw=max(64, nw // 2))                # (B, 4)
    feats = torch.cat([cms, sk], dim=-1)
    return feats.cpu().numpy().astype(DTYPE)


def extract_for_train(train_id: int, nw: int = AUX_NW,
                       channel: int = AUX_CHANNEL) -> np.ndarray:
    files = list_train(train_id)
    x_list = [load_4ch_mid(p) for p in files]
    x_batch = np.stack(x_list, axis=0)                         # (n_files, T, 4)
    return _extract_batch(x_batch, channel=channel, nw=nw)


def extract_for_test(test_id: int, nw: int = AUX_NW,
                      channel: int = AUX_CHANNEL) -> np.ndarray:
    files = list_test(test_id)
    x_list = [load_4ch_mid(p) for p in files]
    x_batch = np.stack(x_list, axis=0)
    return _extract_batch(x_batch, channel=channel, nw=nw)
