"""Train Conv1Transformer fold weights from raw train TDMS files.

This module trains the file-level base predictor used by the layered pipeline.
It writes weights in the existing "flat" layout expected by
`modules.models.conv1transformer.load_fold_weights`:

  outputs/weights/base_predictor_fold{N}.pt
  outputs/weights/base_predictor_fold{N}_summary.json
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from modules.data_io import load_4ch_segments
from modules.data_io.tdms.list_tdms_files import list_train
from modules.evaluation.metrics.challenge_score import challenge_score
from modules.models.conv1transformer.conv1transformer_model import Conv1Transformer
from modules.params.bearing_ids import TRAIN_IDS


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _loss_fn(pred: torch.Tensor, target: torch.Tensor, mode: str,
             over_pred_weight: float) -> torch.Tensor:
    if mode in {'l2', 'mse'}:
        return F.mse_loss(pred, target, reduction='mean')
    if mode in {'l1', 'mae'}:
        return F.l1_loss(pred, target, reduction='mean')
    if mode == 'smooth_l1':
        return F.smooth_l1_loss(pred, target, reduction='mean')
    if mode == 'asymmetric_smooth_l1':
        base = F.smooth_l1_loss(pred, target, reduction='none')
        weights = torch.where(pred > target, torch.full_like(base, over_pred_weight), torch.ones_like(base))
        return (base * weights).mean()
    raise ValueError(f'Unsupported loss mode: {mode}')


def _compute_metrics(actual: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    valid = actual > 0
    return {
        'challenge_score': float(challenge_score(actual, pred)),
        'row_mae_sec': float(np.mean(np.abs(actual[valid] - pred[valid]))),
        'row_mape_pct': float(np.mean(np.abs(actual[valid] - pred[valid]) / actual[valid]) * 100.0),
    }


def _load_bearing_dataset(train_id: int) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    files = list_train(train_id)
    if not files:
        raise FileNotFoundError(f'No TDMS files found for Train{train_id}')
    total_life = float((len(files) - 1) * 600.0)
    xs: list[np.ndarray] = []
    ys: list[float] = []
    rows: list[dict] = []
    for file_idx, path in enumerate(files):
        segs = load_4ch_segments(path)
        if len(segs) == 0:
            continue
        x = segs[0].transpose(1, 0).astype(np.float32, copy=False)  # (4, T)
        rul_sec = max(total_life - file_idx * 600.0, 0.0)
        xs.append(x)
        ys.append(rul_sec / total_life if total_life > 0 else 0.0)
        rows.append({
            'train_id': int(train_id),
            'file_idx': int(file_idx),
            'tdms_path': str(path),
            'time_sec': float(file_idx * 600.0),
            'RUL_sec': float(rul_sec),
            'total_life_sec': float(total_life),
        })
    return np.stack(xs).astype(np.float32), np.asarray(ys, dtype=np.float32), pd.DataFrame(rows)


def _train_one_fold(
    val_train_id: int,
    output_dir: Path,
    *,
    seed: int,
    batch_size: int,
    max_epochs: int,
    patience: int,
    learning_rate: float,
    weight_decay: float,
    device_name: str,
    loss: str,
    over_pred_weight: float,
    force: bool,
) -> dict:
    pt_path = output_dir / f'base_predictor_fold{val_train_id}.pt'
    summary_path = output_dir / f'base_predictor_fold{val_train_id}_summary.json'
    if not force and pt_path.exists() and summary_path.exists():
        return json.loads(summary_path.read_text(encoding='utf-8'))

    _set_seed(seed)
    device = torch.device('cuda' if device_name == 'auto' and torch.cuda.is_available() else device_name)

    x_tr_parts, y_tr_parts = [], []
    for tid in TRAIN_IDS:
        x_tid, y_tid, meta_tid = _load_bearing_dataset(tid)
        if tid == val_train_id:
            x_val, y_val, meta_val = x_tid, y_tid, meta_tid
        else:
            x_tr_parts.append(x_tid)
            y_tr_parts.append(y_tid)
    x_train = np.concatenate(x_tr_parts, axis=0)
    y_train = np.concatenate(y_tr_parts, axis=0)

    y_mean = float(y_train.mean())
    y_std = float(y_train.std())
    if y_std < 1e-6:
        y_std = 1.0
    y_train_z = ((y_train - y_mean) / y_std).astype(np.float32)
    y_val_z = ((y_val - y_mean) / y_std).astype(np.float32)

    train_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train_z))
    val_ds = TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val_z))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = Conv1Transformer().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    history: list[dict[str, float]] = []
    best_val = float('inf')
    best_state = None
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_losses: list[float] = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            batch_loss = _loss_fn(pred, yb, loss, over_pred_weight)
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(float(batch_loss.detach().cpu()))

        model.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                pred = model(xb)
                val_losses.append(float(_loss_fn(pred, yb, loss, over_pred_weight).detach().cpu()))

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        history.append({'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss})

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    pt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), pt_path)

    model.eval()
    with torch.no_grad():
        xt = torch.from_numpy(x_val).to(device)
        pred_z = model(xt).detach().cpu().numpy()
    pred_norm = np.clip(np.maximum(pred_z * y_std + y_mean, 0.0), 0.0, 1.0)
    pred_sec = pred_norm * meta_val['total_life_sec'].to_numpy(dtype=float)
    file_df = meta_val.copy()
    file_df['pred_RUL_norm'] = pred_norm
    file_df['pred_RUL_sec'] = pred_sec
    metrics = _compute_metrics(file_df['RUL_sec'].to_numpy(), file_df['pred_RUL_sec'].to_numpy())

    summary = {
        'fold': int(val_train_id),
        'train_ids': [int(t) for t in TRAIN_IDS if t != val_train_id],
        'val_train_id': int(val_train_id),
        'train_files': int(len(x_train)),
        'val_files': int(len(x_val)),
        'target_mean_train': y_mean,
        'target_std_train': y_std,
        'best_val_loss': best_val,
        'file_metrics': metrics,
        'learning_rate': float(learning_rate),
        'weight_decay': float(weight_decay),
        'max_epochs': int(max_epochs),
        'patience': int(patience),
        'loss': str(loss),
        'over_pred_weight': float(over_pred_weight),
        'history': history,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary


def train_folds(
    output_dir: Path,
    *,
    seed: int = 46,
    batch_size: int = 32,
    max_epochs: int = 32,
    patience: int = 10,
    learning_rate: float = 4e-4,
    weight_decay: float = 1e-3,
    device: str = 'auto',
    loss: str = 'asymmetric_smooth_l1',
    over_pred_weight: float = 3.0,
    force: bool = False,
) -> dict:
    """Train all 4 LOBO folds and save them in flat weight layout."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_summaries = []
    for val_train_id in TRAIN_IDS:
        fold_summaries.append(_train_one_fold(
            val_train_id,
            output_dir,
            seed=seed,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            device_name=device,
            loss=loss,
            over_pred_weight=over_pred_weight,
            force=force,
        ))

    mean_cs = float(np.mean([fs['file_metrics']['challenge_score'] for fs in fold_summaries]))
    std_cs = float(np.std([fs['file_metrics']['challenge_score'] for fs in fold_summaries]))
    aggregate = {
        'mean_challenge_score': mean_cs,
        'std_challenge_score': std_cs,
        'folds': fold_summaries,
    }
    (output_dir / 'base_predictor_training_summary.json').write_text(
        json.dumps(aggregate, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    return aggregate
