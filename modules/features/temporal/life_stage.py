"""Life-stage feature: t1 = t / t_max per bearing (1-D)."""
from __future__ import annotations

import numpy as np

from modules.data_io.tdms.list_tdms_files import list_train, list_test
from modules.params.numeric_dtypes import DTYPE

FEATURE_ID = 'life_stage'


def _t_array(n_files: int) -> np.ndarray:
    """t = 0, 600, 1200, ... seconds for n_files measurements."""
    return np.arange(n_files, dtype=np.float64) * 600.0


def extract_for_train(train_id: int) -> np.ndarray:
    n = len(list_train(train_id))
    t = _t_array(n)
    tm = t.max() + 1e-12
    return (t / tm).reshape(-1, 1).astype(DTYPE)


def extract_for_test(test_id: int) -> np.ndarray:
    n = len(list_test(test_id))
    t = _t_array(n)
    tm = t.max() + 1e-12
    return (t / tm).reshape(-1, 1).astype(DTYPE)
