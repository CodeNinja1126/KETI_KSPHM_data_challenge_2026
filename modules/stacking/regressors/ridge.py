"""Ridge regression stacker (Layer 3 plugin).

Fits Ridge(alpha) on (scaled features, residual targets). Same I/O contract
as huber.py — meant as a drop-in alternative.

Why Ridge: closed-form, no iterative solver, robust to feature collinearity
in the cyclostationary stack (many near-duplicate band energies). Useful as
a sanity check against Huber's iteratively-reweighted solution.
"""
from __future__ import annotations

import pickle

import numpy as np
from sklearn.linear_model import Ridge

from modules.params.stacking_params import ENSEMBLE_LAMBDA
from modules.params.posthoc_params import POSTHOC_MARGIN
from modules.params.paths import WEIGHTS_DIR
from modules.stacking.utils.fit_feature_scaler import fit as fit_scaler

STACKER_ID = 'ridge'

RIDGE_ALPHA = 1.0


def fit_final(X_all: np.ndarray, y_all: np.ndarray,
              save_pkl: bool = True, pkl_path: "Path | None" = None) -> dict:
    sc = fit_scaler(X_all)
    m = Ridge(alpha=RIDGE_ALPHA)
    m.fit(sc.transform(X_all), y_all)
    bundle = {
        'scaler': sc,
        'regressor': m,
        'config': {
            'RIDGE_ALPHA': RIDGE_ALPHA,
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
        m = Ridge(alpha=RIDGE_ALPHA)
        m.fit(sc.transform(X_tr), y_tr)
        residual = m.predict(sc.transform(X_per_fold[val_f]))
        details.append({
            'fold': val_f,
            'residual_pred': residual,
            'coef_abs_sum': float(np.abs(m.coef_).sum()),
        })
    return details
