"""Posthoc (Layer 4) hyperparameters."""

POSTHOC_MARGIN = 600         # online_floor R0 lower bound: R0 ≥ t_k + 600  (one file-interval)
MIN_FILES = 2                # require ≥ MIN_FILES before estimating R0
