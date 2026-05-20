"""Conv1Transformer base predictor (Layer 1 plugin)."""
from __future__ import annotations

import numpy as np

from modules.data_io import load_4ch_segments
from modules.data_io.tdms.list_tdms_files import list_train, list_test
from modules.models.conv1transformer.load_fold_weights import load
from modules.models.conv1transformer.predict_single_fold_segments import predict as _predict_per_segment
from modules.models.conv1transformer.predict_with_fold_ensemble import predict as _predict_ensemble
from modules.models.conv1transformer.train_fold_weights import train_folds as _train_folds
from modules.params.bearing_ids import TRAIN_IDS
from modules.params.paths import WEIGHTS_DIR
from modules.params.signal_params import MID_SEC
from modules.params.numeric_dtypes import DTYPE

MODEL_ID = 'conv1transformer'

_MODELS = None
_TARGET_STATS = None
_WEIGHTS_DIR = None        # Override target — when None, falls back to WEIGHTS_DIR
_WEIGHTS_LAYOUT = 'flat'   # 'flat' or 'experiment' (see load_fold_weights.load)


def set_weights_source(weights_dir, layout: str = 'flat') -> None:
    """Override where to load fold weights from. Used by presets that point to
    experiments/runs/<name>/ directories instead of the default outputs/weights/.
    Clears any cached models so the next predict call reloads.
    """
    global _MODELS, _TARGET_STATS, _WEIGHTS_DIR, _WEIGHTS_LAYOUT
    _WEIGHTS_DIR = weights_dir
    _WEIGHTS_LAYOUT = layout
    _MODELS = None
    _TARGET_STATS = None


def _ensure_loaded():
    global _MODELS, _TARGET_STATS
    if _MODELS is None:
        wd = _WEIGHTS_DIR or WEIGHTS_DIR
        _MODELS, _TARGET_STATS = load(wd, TRAIN_IDS, layout=_WEIGHTS_LAYOUT)


def predict_train(train_id: int) -> dict:
    _ensure_loaded()
    files = list_train(train_id)
    n_files = len(files)
    total_life = (n_files - 1) * 600.0
    t_arr = np.arange(n_files, dtype=np.float64) * 600.0
    actual = total_life - t_arr
    y_mean, y_std = _TARGET_STATS[train_id]
    model = _MODELS[train_id]
    base_pred = np.zeros(n_files, dtype=np.float64)
    seg_times, seg_preds = [], []
    for fi, path in enumerate(files):
        segs = load_4ch_segments(path)
        if len(segs) == 0:
            continue
        seg_norm = _predict_per_segment(model, segs, y_mean, y_std)
        base_pred[fi] = float(np.median(seg_norm)) * total_life
        for si, p in enumerate(seg_norm):
            seg_times.append(fi * 600.0 + si * MID_SEC)
            seg_preds.append(float(p) * total_life)
    return {
        'base_pred': base_pred,
        'seg_pred': np.asarray(seg_preds, dtype=np.float64),
        'seg_t': np.asarray(seg_times, dtype=np.float64),
        't': t_arr,
        'actual': actual,
        'total_life': float(total_life),
        'n_files': int(n_files),
        'y_mean': float(y_mean),
        'y_std': float(y_std),
    }


_LIFE_SCALE_SOURCE_TRAIN_ID = 2


def predict_test(test_id: int) -> dict:
    _ensure_loaded()
    files = list_test(test_id)
    n_files = len(files)
    t_arr = np.arange(n_files, dtype=np.float64) * 600.0
    train2_files = list_train(_LIFE_SCALE_SOURCE_TRAIN_ID)
    test_life_scale = float((len(train2_files) - 1) * 600.0)
    base_pred = np.zeros(n_files, dtype=np.float64)
    seg_times, seg_preds = [], []
    for fi, path in enumerate(files):
        segs = load_4ch_segments(path)
        if len(segs) == 0:
            continue
        seg_norm = _predict_ensemble(_MODELS, _TARGET_STATS, segs)
        base_pred[fi] = float(seg_norm.mean()) * test_life_scale
        for si, p in enumerate(seg_norm):
            seg_times.append(t_arr[fi] + si * MID_SEC)
            seg_preds.append(float(p) * test_life_scale)
    return {
        'base_pred': base_pred,
        'seg_pred': np.asarray(seg_preds, dtype=np.float64),
        'seg_t': np.asarray(seg_times, dtype=np.float64),
        't': t_arr,
        'n_files': int(n_files),
        'test_life_scale': test_life_scale,
        'file_names': [p.name for p in files],
    }


def train_folds(output_dir, **kwargs) -> dict:
    """Train and write 4 fold weights in flat layout, then clear cached models."""
    global _MODELS, _TARGET_STATS, _WEIGHTS_DIR, _WEIGHTS_LAYOUT
    summary = _train_folds(output_dir=output_dir, **kwargs)
    _WEIGHTS_DIR = output_dir
    _WEIGHTS_LAYOUT = 'flat'
    _MODELS = None
    _TARGET_STATS = None
    return summary


__all__ = ['MODEL_ID', 'predict_train', 'predict_test', 'set_weights_source', 'train_folds']
