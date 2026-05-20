"""Apply a fitted stacker (scaler + regressor pickle) to predict residuals."""
from __future__ import annotations

import numpy as np


def predict(stacker_bundle: dict, X: np.ndarray) -> np.ndarray:
    """Stacker bundles store the fitted scikit-learn regressor under either
    'regressor' (preferred) or the legacy 'huber' key (for the original
    HuberRegressor bundle). Both forms work for backward compatibility with
    pickles already on disk.
    """
    sc = stacker_bundle['scaler']
    m = stacker_bundle.get('regressor', stacker_bundle.get('huber'))
    if m is None:
        raise KeyError("Stacker bundle missing both 'regressor' and 'huber' keys")
    return m.predict(sc.transform(X))
