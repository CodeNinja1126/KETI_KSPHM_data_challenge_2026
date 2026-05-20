"""Gradient Boosting stacker (Layer 3 plugin).

Sklearn GradientBoostingRegressor — a non-linear tree-ensemble alternative
to the linear Huber/Ridge stackers. Useful when residuals depend non-linearly
on features (e.g. saturation effects at high RUL).

Note: scaled features are used for parity with linear stackers (trees don't
require it, but the StandardScaler in the bundle is harmless).
"""
from __future__ import annotations

import pickle

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

from modules.params.stacking_params import ENSEMBLE_LAMBDA
from modules.params.posthoc_params import POSTHOC_MARGIN
from modules.params.paths import WEIGHTS_DIR
from modules.stacking.utils.fit_feature_scaler import fit as fit_scaler

STACKER_ID = 'gradient_boosting'

GB_N_ESTIMATORS = 200
GB_MAX_DEPTH = 3
GB_LEARNING_RATE = 0.05
GB_SUBSAMPLE = 0.8


def _make_model() -> GradientBoostingRegressor:
    return GradientBoostingRegressor(
        n_estimators=GB_N_ESTIMATORS,
        max_depth=GB_MAX_DEPTH,
        learning_rate=GB_LEARNING_RATE,
        subsample=GB_SUBSAMPLE,
        random_state=0,
    )


def fit_final(X_all: np.ndarray, y_all: np.ndarray,
              save_pkl: bool = True, pkl_path: "Path | None" = None) -> dict:
    sc = fit_scaler(X_all)
    m = _make_model()
    m.fit(sc.transform(X_all), y_all)
    bundle = {
        'scaler': sc,
        'regressor': m,
        'config': {
            'GB_N_ESTIMATORS': GB_N_ESTIMATORS,
            'GB_MAX_DEPTH': GB_MAX_DEPTH,
            'GB_LEARNING_RATE': GB_LEARNING_RATE,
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
    details = []
    train_ids = sorted(X_per_fold)
    for val_f in train_ids:
        X_tr = np.vstack([X_per_fold[f] for f in train_ids if f != val_f])
        y_tr = np.concatenate([y_per_fold[f] for f in train_ids if f != val_f])
        sc = fit_scaler(X_tr)
        m = _make_model()
        m.fit(sc.transform(X_tr), y_tr)
        residual = m.predict(sc.transform(X_per_fold[val_f]))
        details.append({
            'fold': val_f,
            'residual_pred': residual,
            'feature_importance_sum': float(m.feature_importances_.sum()),
        })
    return details
