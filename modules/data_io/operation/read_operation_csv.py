"""Load Train{N}_Operation.csv (RPM / Torque / temperature, cp949-encoded)."""
from __future__ import annotations

import pandas as pd


def read(path: str | "Path") -> pd.DataFrame:
    """Read Operation CSV with cp949 encoding (Korean default).

    Columns typically include: Time, RPM, Torque, TC SP Front, TC SP Rear.
    """
    return pd.read_csv(path, encoding='cp949')
