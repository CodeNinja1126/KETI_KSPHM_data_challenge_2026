"""Compose chosen Layer-2 extractors into the final per-bearing feature matrix."""
from __future__ import annotations

import numpy as np


def compose_for_train(feature_modules: list, train_ids) -> dict[int, np.ndarray]:
    """Concatenate extractor outputs along feature axis for each train bearing.

    feature_modules: list of imported feature modules each exposing
                       extract_for_train(train_id) -> (n_files, d_k).
    train_ids: iterable of bearing IDs.

    Returns {train_id: X (n_files, sum_k d_k)}.
    """
    out = {}
    for tid in train_ids:
        parts = [fm.extract_for_train(tid) for fm in feature_modules]
        out[tid] = np.hstack(parts).astype(np.float32)
    return out


def compose_for_test(feature_modules: list, test_id: int) -> np.ndarray:
    """Single test-bearing concatenation."""
    parts = [fm.extract_for_test(test_id) for fm in feature_modules]
    return np.hstack(parts).astype(np.float32)
