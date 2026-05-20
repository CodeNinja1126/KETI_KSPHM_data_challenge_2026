"""ISO 281 L10 physics-informed RUL predictor (Layer 1 plugin).

Architecture and inference path are fully ported from the L10 notebook.
Pretrained weights live under outputs/weights/l10_fold{1..4}/best_model.pt
(absent by default — must be produced by a separate training run).

If weights are present, `predict_test()` returns the 4-fold ensemble median;
otherwise it raises a clear "weights missing" error.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from modules.data_io.tdms.list_tdms_files import list_train, list_test
from modules.models.iso281_l10.iso281_l10_model import build_l10_model
from modules.models.iso281_l10.default_configuration import (
    build_cfg, CHANNELS, SEGMENT_SECONDS, DOWNSAMPLE_FACTOR,
    N_SEGMENTS_PER_FILE, ENCODE_CHUNK,
)
from modules.models.iso281_l10.load_reference_trajectory import (
    load_train_trajectory, load_test_trajectory,
)
from modules.params.paths import WEIGHTS_DIR

MODEL_ID = 'iso281_l10'

_WEIGHTS_SUBDIR = 'l10_folds'
_DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def _weight_path(fold: int) -> Path:
    return WEIGHTS_DIR / _WEIGHTS_SUBDIR / f'fold_val{fold}' / 'best_model.pt'


def _have_weights() -> bool:
    return all(_weight_path(f).exists() for f in (1, 2, 3, 4))


def _load_model_for_fold(fold: int) -> torch.nn.Module:
    cfg = build_cfg()
    model = build_l10_model(cfg, device=_DEVICE)
    state = torch.load(_weight_path(fold), map_location=_DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def predict_train(train_id: int) -> dict:
    """Run fold-`train_id` L10 model on its held-out bearing (OOF).

    Returns the same shape as conv1transformer's predict_train.
    """
    if not _have_weights():
        raise FileNotFoundError(
            f'L10 weights not found under {WEIGHTS_DIR}/{_WEIGHTS_SUBDIR}/fold_val*/best_model.pt. '
            'Run the training script (not yet included in this repo) to produce them.'
        )
    model = _load_model_for_fold(train_id)
    x_segs, _ = load_train_trajectory(
        train_id, CHANNELS, SEGMENT_SECONDS, DOWNSAMPLE_FACTOR, N_SEGMENTS_PER_FILE)
    with torch.no_grad():
        s, d, rul_pred, dd = model.forward_trajectory(
            x_segs.to(_DEVICE), n_segs_per_file=N_SEGMENTS_PER_FILE, encode_chunk=ENCODE_CHUNK)
    base_pred = rul_pred.detach().cpu().numpy().astype(np.float64)
    n_files = len(base_pred)
    total_life = (n_files - 1) * 600.0
    t_arr = np.arange(n_files, dtype=np.float64) * 600.0
    return {
        'base_pred': base_pred,
        'seg_pred': base_pred,        # per-file in L10 (no per-segment expansion)
        'seg_t': t_arr,
        't': t_arr,
        'actual': total_life - t_arr,
        'total_life': float(total_life),
        'n_files': int(n_files),
        'y_mean': float('nan'),
        'y_std': float('nan'),
    }


def predict_test(test_id: int) -> dict:
    """4-fold ensemble (median) inference on a test bearing.

    Ensembles the 4 folds by taking the median of per-file RUL predictions.
    """
    if not _have_weights():
        raise FileNotFoundError(
            f'L10 weights not found under {WEIGHTS_DIR}/{_WEIGHTS_SUBDIR}/fold_val*/best_model.pt. '
            'Run the training script (not yet included in this repo) to produce them.'
        )
    x_segs, file_names = load_test_trajectory(
        test_id, CHANNELS, SEGMENT_SECONDS, DOWNSAMPLE_FACTOR, N_SEGMENTS_PER_FILE)
    per_fold_preds = []
    for fold in (1, 2, 3, 4):
        model = _load_model_for_fold(fold)
        with torch.no_grad():
            _, _, rul_pred, _ = model.forward_trajectory(
                x_segs.to(_DEVICE), n_segs_per_file=N_SEGMENTS_PER_FILE,
                encode_chunk=ENCODE_CHUNK)
        per_fold_preds.append(rul_pred.detach().cpu().numpy())
    arr = np.stack(per_fold_preds, axis=0)
    base_pred = np.median(arr, axis=0).astype(np.float64)
    n_files = len(base_pred)
    t_arr = np.arange(n_files, dtype=np.float64) * 600.0
    return {
        'base_pred': base_pred,
        'seg_pred': base_pred,
        'seg_t': t_arr,
        't': t_arr,
        'n_files': int(n_files),
        'test_life_scale': 0.0,        # L10 outputs RUL_sec directly (no scale)
        'file_names': file_names,
    }


__all__ = ['MODEL_ID', 'predict_train', 'predict_test']
