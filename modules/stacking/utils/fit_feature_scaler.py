"""StandardScaler wrapper (sklearn re-export with a stable interface)."""
from __future__ import annotations

from sklearn.preprocessing import StandardScaler


def fit(X) -> StandardScaler:
    return StandardScaler().fit(X)


def transform(scaler: StandardScaler, X):
    return scaler.transform(X)
