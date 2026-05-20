"""squared_envelope_spectrum: bearing-fault SES features (Layer 2 plugin).

For each file, computes Squared Envelope Spectrum (SES) features keyed to the
known bearing-fault characteristic frequencies (BPFO / BPFI / BSF / FTF). The
shaft RPM is read from `Train{N}_Operation.csv` for train bearings; for test
bearings it is estimated from the vibration signal itself (1x peak of channels
ch2 + ch4 in 5..1100 Hz range).

Per channel SES band-energy at:
  - BPFO  (Ball Pass Frequency Outer race)
  - BPFI  (Ball Pass Frequency Inner race)
  - BSF   (Ball Spin Frequency)
  - FTF   (Fundamental Train Frequency)
... plus a few additional stats per the underlying src/bearing_ses.py library.

This module is a thin pluggable wrapper around `src/bearing_ses.extract_for_file`
so newcomers can read both this file and the library to understand the
chain end-to-end.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from modules.data_io import load_4ch_mid
from modules.data_io.operation.read_operation_csv import read as read_operation_csv
from modules.data_io.tdms.list_tdms_files import list_train, list_test
from modules.params.numeric_dtypes import DTYPE
from modules.params.paths import DATA_TRAIN
from modules.params.signal_params import FS, MID_SEC

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO / 'src') not in sys.path:
    sys.path.insert(0, str(_REPO / 'src'))
from bearing_ses import extract_for_file as _ses_extract  # noqa: E402
from bearing_ses import estimate_rpm_v3 as _estimate_rpm_v3  # noqa: E402

FEATURE_ID = 'squared_envelope_spectrum'

FILE_DURATION_SEC = 60.0
FILE_INTERVAL_SEC = 600.0


def _load_train_rpm_per_file(train_id: int) -> np.ndarray:
    """Mean RPM per file from Train{tid}_Operation.csv (cp949)."""
    op = read_operation_csv(DATA_TRAIN / f'Train{train_id}_Operation.csv')
    op.columns = op.columns.str.strip()
    n_files = len(list_train(train_id))
    t_op = op['Time[sec]'].to_numpy()
    rpm_op = op['Motor speed[rpm]'].to_numpy()
    rpms = np.zeros(n_files, dtype=np.float64)
    for k in range(n_files):
        t0 = k * FILE_INTERVAL_SEC
        t1 = t0 + FILE_DURATION_SEC
        mask = (t_op >= t0) & (t_op <= t1)
        if mask.any():
            rpms[k] = float(rpm_op[mask].mean())
        else:
            rpms[k] = float(rpm_op[int(np.argmin(np.abs(t_op - t0)))])
    return rpms


def extract_for_train(train_id: int) -> np.ndarray:
    files = list_train(train_id)
    rpms = _load_train_rpm_per_file(train_id)
    rows = []
    for k, path in enumerate(files):
        x4 = load_4ch_mid(path)
        v, _ = _ses_extract(x4, FS, rpm=float(rpms[k]), mid_sec=MID_SEC)
        rows.append(v)
    return np.stack(rows, axis=0).astype(DTYPE)


def extract_for_test(test_id: int) -> np.ndarray:
    files = list_test(test_id)
    rows = []
    for path in files:
        x4 = load_4ch_mid(path)
        rpm = _estimate_rpm_v3(x4, fs=FS)
        v, _ = _ses_extract(x4, FS, rpm=float(rpm), mid_sec=MID_SEC)
        rows.append(v)
    return np.stack(rows, axis=0).astype(DTYPE)
