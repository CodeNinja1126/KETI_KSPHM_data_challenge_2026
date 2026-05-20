"""List sorted TDMS file paths for train / test bearings."""
from __future__ import annotations

import glob
from pathlib import Path

from modules.params.paths import DATA_TRAIN, DATA_TEST


def list_train(train_id: int) -> list[Path]:
    """Sorted list of TDMS paths for a Train bearing."""
    return [Path(p) for p in sorted(
        glob.glob(str(DATA_TRAIN / f'Train{train_id}_Vibration' / '*.tdms')))]


def list_test(test_id: int) -> list[Path]:
    """Sorted list of TDMS paths for a Test bearing."""
    return [Path(p) for p in sorted(
        glob.glob(str(DATA_TEST / f'Test{test_id}' / '*.tdms')))]
