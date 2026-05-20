"""Load 4-fold Conv1Transformer weights + per-fold target normalization stats.

Two storage layouts are supported:
  'flat'       (default): outputs/weights/base_predictor_fold{N}.pt + base_predictor_fold{N}_summary.json
  'experiment' (experiments/runs/rul_torch/<name>/): fold_val{N}/best_model.pt + summary.json
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from modules.models.conv1transformer.conv1transformer_model import Conv1Transformer


def _fold_paths(weights_dir: Path, tid: int, layout: str) -> tuple[Path, Path]:
    if layout == 'flat':
        return (weights_dir / f'base_predictor_fold{tid}.pt',
                weights_dir / f'base_predictor_fold{tid}_summary.json')
    elif layout == 'experiment':
        sub = weights_dir / f'fold_val{tid}'
        return (sub / 'best_model.pt', sub / 'summary.json')
    raise ValueError(f'Unknown layout: {layout!r} (expected "flat" or "experiment")')


def load(weights_dir: Path, train_ids, layout: str = 'flat') -> tuple[dict, dict]:
    """Returns (models_dict, target_stats_dict).

    models_dict[train_id]       : Conv1Transformer (eval mode, on GPU if available)
    target_stats_dict[train_id] : (y_mean, y_std) from summary.json

    `layout`:
      'flat'       — outputs/weights/base_predictor_fold{N}.{pt,json}  (default)
      'experiment' — <root>/fold_val{N}/{best_model.pt, summary.json}
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    models = {}
    target_stats = {}
    for tid in train_ids:
        ckpt, summ = _fold_paths(weights_dir, tid, layout)
        if not ckpt.exists():
            raise FileNotFoundError(f'Missing fold {tid} weight: {ckpt}')
        if not summ.exists():
            raise FileNotFoundError(f'Missing fold {tid} summary: {summ}')
        m = Conv1Transformer().to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        m.eval()
        models[tid] = m
        s = json.loads(summ.read_text(encoding='utf-8'))
        target_stats[tid] = (float(s['target_mean_train']),
                              float(s['target_std_train']))
    return models, target_stats
