"""Residual-stacking (Layer 3) hyperparameters."""

HUBER_EPS = 1.15
HUBER_ALPHA = 0.001
HUBER_MAX_ITER = 300
ENSEMBLE_LAMBDA = 0.65       # final = base_pred + ENSEMBLE_LAMBDA × residual
