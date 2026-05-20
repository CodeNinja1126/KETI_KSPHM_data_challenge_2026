"""ElasticNet regression stacker (Layer 3 plugin).

Combines L1 (sparsity) + L2 (shrinkage) penalties. Useful when only a small
subset of features is genuinely predictive — L1 zeros out the rest, L2
stabilises the survivors.

ENET_ALPHA   — total regularisation strength
ENET_L1_RATIO — 0 = pure Ridge, 1 = pure Lasso
"""
from __future__ import annotations

import pickle

import numpy as np
from sklearn.linear_model import ElasticNet

from modules.params.stacking_params import ENSEMBLE_LAMBDA
from modules.params.posthoc_params import POSTHOC_MARGIN
from modules.params.paths import WEIGHTS_DIR
from modules.stacking.utils.fit_feature_scaler import fit as fit_scaler

STACKER_ID = 'elastic_net'

ENET_ALPHA = 0.01
ENET_L1_RATIO = 0.5
ENET_MAX_ITER = 5000


def _make_model() -> ElasticNet:
    return ElasticNet(alpha=ENET_ALPHA, l1_ratio=ENET_L1_RATIO,
                      max_iter=ENET_MAX_ITER, random_state=0)


def fit_final(X_all: np.ndarray, y_all: np.ndarray,
              save_pkl: bool = True, pkl_path: "Path | None" = None) -> dict:
    sc = fit_scaler(X_all)
    m = _make_model()
    m.fit(sc.transform(X_all), y_all)
    bundle = {
        'scaler': sc,
        'regressor': m,
        'config': {
            'ENET_ALPHA': ENET_ALPHA,
            'ENET_L1_RATIO': ENET_L1_RATIO,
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
        n_nonzero = int(np.sum(np.abs(m.coef_) > 1e-12))
        details.append({
            'fold': val_f,
            'residual_pred': residual,
            'n_nonzero_coef': n_nonzero,
        })
    return details
