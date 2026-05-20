"""Write the final 300-row submission CSV (float32, per challenge rules)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from modules.params.numeric_dtypes import DTYPE


def write(per_bearing_preds: dict, per_bearing_meta: dict, out_path: Path) -> None:
    """per_bearing_preds[test_id]  : (n_files,) RUL predictions (sec)
    per_bearing_meta[test_id]   : dict with 't', 'file_names', 'n_files'
    """
    rows = []
    for tid in sorted(per_bearing_preds):
        preds = per_bearing_preds[tid]
        meta = per_bearing_meta[tid]
        for fi in range(meta['n_files']):
            rows.append({
                'test_id': int(tid),
                'tdms_file_no': int(fi + 1),
                'time_sec': float(meta['t'][fi]),
                'pred_RUL_sec': DTYPE(preds[fi]),
            })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
