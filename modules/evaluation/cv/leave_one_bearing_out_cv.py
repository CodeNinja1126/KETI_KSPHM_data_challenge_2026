"""Leave-one-bearing-out 4-fold CV runner.

Given per-bearing feature matrices and base predictions, run the stacker's
fit_cv to get per-fold residuals, then blend + posthoc and score.
"""
from __future__ import annotations

import numpy as np

from modules.evaluation.metrics.challenge_score import challenge_score
from modules.posthoc.online_floor import apply as _online_floor
from modules.stacking.utils.blend_predictions import combine as _blend
from modules.stacking.utils.residual_target import build as _residual_target


def evaluate(train_features: dict, train_base_pred: dict, stacker_module) -> list[dict]:
    """Run 4-fold LOBO CV.

    train_features[tid]   : X (n_files, d)
    train_base_pred[tid]  : dict from predict_train (has 'base_pred', 't', 'actual', ...)
    stacker_module        : module exposing fit_cv(X_per_fold, y_per_fold)
    Returns per-fold details list.
    """
    train_ids = sorted(train_features)
    X_per_fold = {tid: train_features[tid] for tid in train_ids}
    y_per_fold = {tid: _residual_target(train_base_pred[tid]['actual'],
                                          train_base_pred[tid]['base_pred'])
                   for tid in train_ids}

    cv_details = stacker_module.fit_cv(X_per_fold, y_per_fold)

    # Augment each fold with cs after blending + online_floor
    enriched = []
    for d in cv_details:
        val_f = d['fold']
        bp = train_base_pred[val_f]
        ens = _blend(bp['base_pred'], d['residual_pred'])
        order = np.argsort(bp['t'])
        ens_o = ens[order]
        t_o = bp['t'][order]
        a_o = bp['actual'][order]
        pred_online = _online_floor(ens_o, t_o)
        cs = challenge_score(a_o, pred_online)
        enriched.append({
            **d,
            'n': len(t_o),
            'cs': float(cs),
            't_ordered': t_o,
            'actual_ordered': a_o,
            'base_pred_ordered': bp['base_pred'][order],
            'ens_ordered': ens_o,
            'pred_online': pred_online,
        })
    return enriched
