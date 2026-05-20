"""HuberRegressor stacking regressor (Layer 3 plugin)."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import HuberRegressor

from modules.params.stacking_params import (
    HUBER_EPS, HUBER_ALPHA, HUBER_MAX_ITER, ENSEMBLE_LAMBDA,
)
from modules.params.posthoc_params import POSTHOC_MARGIN
from modules.params.paths import WEIGHTS_DIR
from modules.stacking.utils.fit_feature_scaler import fit as fit_scaler

STACKER_ID = 'huber'


def fit_final(X_all: np.ndarray, y_all: np.ndarray,
              save_pkl: bool = True, pkl_path: "Path | None" = None) -> dict:
    """Fit StandardScaler + HuberRegressor on all train data.

    Returns a bundle dict {'scaler', 'regressor', 'huber', 'config'}. The
    legacy 'huber' alias is kept for backward-compatibility with older
    pickles. If `save_pkl`, writes to `pkl_path` (default:
    `outputs/weights/stacking_model.pkl`).
    """
    sc = fit_scaler(X_all)
    m = HuberRegressor(epsilon=HUBER_EPS, alpha=HUBER_ALPHA, max_iter=500)
    m.fit(sc.transform(X_all), y_all)
    bundle = {
        'scaler': sc,
        'regressor': m,
        'huber': m,                # legacy alias for old loaders
        'config': {
            'HUBER_EPS': HUBER_EPS,
            'HUBER_ALPHA': HUBER_ALPHA,
            'ENSEMBLE_LAMBDA': ENSEMBLE_LAMBDA,
            'POSTHOC_MARGIN': POSTHOC_MARGIN,
        },
    }
    if save_pkl:
        out = pkl_path if pkl_path is not None else WEIGHTS_DIR / 'stacking_model.pkl'
        with open(out, 'wb') as f:
            pickle.dump(bundle, f)
    return bundle


def fit_cv(X_per_fold: dict, y_per_fold: dict) -> list[dict]:
    """4-fold leave-one-bearing-out CV (Huber on 3 train bearings, predict on val).

    Returns per-fold details dict list. Each dict has 'fold' and 'residual_pred'.
    """
    from modules.stacking.utils.fit_feature_scaler import fit as fit_sc
    details = []
    train_ids = sorted(X_per_fold)
    for val_f in train_ids:
        X_tr = np.vstack([X_per_fold[f] for f in train_ids if f != val_f])
        y_tr = np.concatenate([y_per_fold[f] for f in train_ids if f != val_f])
        sc = fit_sc(X_tr)
        m = HuberRegressor(epsilon=HUBER_EPS, alpha=HUBER_ALPHA, max_iter=HUBER_MAX_ITER)
        m.fit(sc.transform(X_tr), y_tr)
        residual = m.predict(sc.transform(X_per_fold[val_f]))
        details.append({
            'fold': val_f,
            'residual_pred': residual,
            'huber_coef_abs_sum': float(np.abs(m.coef_).sum()),
        })
    return details
