"""Load a bearing's full trajectory as (n_segs, C, T) z-normalized tensor.

Mirrors the L10 notebook's `load_bearing_trajectory` (cell 4) but takes a
simple bearing ID rather than a feature manifest.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from nptdms import TdmsFile

from modules.data_io.tdms.list_tdms_files import list_train, list_test
from modules.params.numeric_dtypes import ZNORM_CLIP
from modules.params.signal_params import FS


def _block_mean_downsample_1d(x: np.ndarray, factor: int) -> np.ndarray:
    new_T = (x.shape[0] // factor) * factor
    return x[:new_T].reshape(-1, factor).mean(axis=1)


def _load_one_file(tdms_path: str | Path, channels: Iterable[str],
                    segment_seconds: float, downsample_factor: int,
                    n_segs_per_file: int) -> np.ndarray:
    """Read one TDMS file, downsample, split into n_segs_per_file segments,
    z-normalize each segment per channel. Returns (n_segs, C, T) float32.
    """
    fs_ds = FS / downsample_factor
    seg_len = int(round(segment_seconds * fs_ds))
    tdms = TdmsFile.read(str(tdms_path))
    ch_map = {c.name: c for c in tdms.groups()[0].channels()}
    signals = [_block_mean_downsample_1d(ch_map[ch][:].astype(np.float32), downsample_factor)
               for ch in channels]
    arr = np.stack(signals, axis=0)                                        # (C, T_ds)

    segs = []
    for si in range(n_segs_per_file):
        start = si * seg_len
        end = start + seg_len
        seg = arr[:, start:end].astype(np.float32, copy=True)
        mean = seg.mean(axis=1, keepdims=True)
        std = seg.std(axis=1, keepdims=True)
        std[std < 1e-6] = 1.0
        seg = np.clip((seg - mean) / std, -ZNORM_CLIP, ZNORM_CLIP).astype(np.float32)
        segs.append(seg)
    return np.stack(segs, axis=0)                                          # (n_segs_per_file, C, T)


def load_train_trajectory(train_id: int, channels: Iterable[str],
                            segment_seconds: float, downsample_factor: int,
                            n_segs_per_file: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (x_segs, file_rul_sec): (n_files * n_segs_per_file, C, T) and (n_files,)."""
    files = list_train(train_id)
    xs = []
    rul = []
    total_life = (len(files) - 1) * 600.0
    for fi, p in enumerate(files):
        seg_arr = _load_one_file(p, channels, segment_seconds, downsample_factor, n_segs_per_file)
        xs.append(seg_arr)
        rul.append(total_life - fi * 600.0)
    x_tensor = torch.from_numpy(np.concatenate(xs, axis=0))
    rul_tensor = torch.tensor(rul, dtype=torch.float32)
    return x_tensor, rul_tensor


def load_test_trajectory(test_id: int, channels: Iterable[str],
                          segment_seconds: float, downsample_factor: int,
                          n_segs_per_file: int) -> tuple[torch.Tensor, list[str]]:
    """Returns (x_segs, file_names) for one test bearing."""
    files = list_test(test_id)
    xs = []
    for p in files:
        seg_arr = _load_one_file(p, channels, segment_seconds, downsample_factor, n_segs_per_file)
        xs.append(seg_arr)
    x_tensor = torch.from_numpy(np.concatenate(xs, axis=0))
    return x_tensor, [p.name for p in files]
