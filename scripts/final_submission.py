"""End-to-end reproducible submission pipeline.

Config: all features | total-life target | HistGBM q=0.50 | percentile floor 40
  - features: time/frequency/envelope-order fault peaks, MED, and
    self-baseline relative features
  - target: total life, defined as time_sec + RUL_sec
  - model: HistGradientBoosting quantile regression, quantile=0.50
  - post-processing: per-bearing R0 from the 40th percentile of predicted
    total life, then RUL = R0 - time_sec

No per-bearing constants, external evaluation artifacts, or hand-entered
submission numbers are used.

Default output: results/submit/FINAL_submission.xlsx
Run: python scripts/final_submission.py
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import final_features as fe

QUANTILE = 0.50
FLOOR_PCT = 40


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "results" / "submit" / "_candidates")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "submit" / "FINAL_submission.xlsx")
    parser.add_argument("--workers", type=int, default=min(8, mp.cpu_count()))
    parser.add_argument("--no-cache", action="store_true", help="re-extract features even if parquet cache exists")
    return parser.parse_args()


def build_matrices(
    data_dir: Path,
    cache_dir: Path,
    workers: int,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_cache = cache_dir / "feat_train.parquet"
    test_cache = cache_dir / "feat_test.parquet"
    if use_cache and train_cache.exists() and test_cache.exists():
        print("Using cached feature matrices.")
        return pd.read_parquet(train_cache), pd.read_parquet(test_cache)

    workers = max(1, int(workers))
    print(f"Extracting features ({workers} workers)...")
    with mp.Pool(workers) as pool:
        train_rows = [
            row
            for bearing_id in [1, 2, 3, 4]
            for row in fe.load_train_bearing(bearing_id, data_dir=data_dir, pool=pool)
        ]
    train_df = fe.add_relative_features(pd.DataFrame(train_rows), id_col="bearing_id", n_baseline=3)

    with mp.Pool(workers) as pool:
        test_rows = [
            row
            for test_id in [1, 2, 3, 4, 5, 6]
            for row in fe.load_test_bearing(test_id, data_dir=data_dir, pool=pool)
        ]
    test_df = fe.add_relative_features(pd.DataFrame(test_rows), id_col="test_id", n_baseline=3)

    cache_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_parquet(train_cache, index=False)
    test_df.to_parquet(test_cache, index=False)
    return train_df, test_df


def build_submission(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    meta_cols = {"bearing_id", "file_idx", "time_sec", "RUL_sec", "test_id", "fr_hz"}
    feat_cols = [c for c in train_df.columns if c not in meta_cols and c in test_df.columns]

    train_time = train_df["time_sec"].values.astype(float)
    train_rul = train_df["RUL_sec"].values.astype(float)
    total_life = train_time + train_rul

    model = HGB(
        loss="quantile",
        quantile=QUANTILE,
        max_iter=250,
        learning_rate=0.06,
        max_depth=3,
        min_samples_leaf=8,
        random_state=0,
    ).fit(train_df[feat_cols].fillna(0.0).values.astype(np.float32), total_life)

    test_id = test_df["test_id"].values
    file_idx = test_df["file_idx"].values
    test_time = test_df["time_sec"].values.astype(float)

    pred_total = model.predict(test_df[feat_cols].fillna(0.0).values.astype(np.float32))
    pred_rul = np.maximum(600.0, pred_total - test_time)

    smoothed_rul = np.zeros(len(test_df))
    for bearing_id in range(1, 7):
        mask = test_id == bearing_id
        r0 = np.percentile(pred_rul[mask] + test_time[mask], FLOOR_PCT)
        smoothed_rul[mask] = np.maximum(0.0, r0 - test_time[mask])

    rows = []
    for bearing_id in range(1, 7):
        mask = (test_id == bearing_id) & (file_idx == 49)
        if mask.sum() == 0:
            mask = (test_id == bearing_id) & (file_idx == file_idx[test_id == bearing_id].max())
        rows.append({"File": f"Test{bearing_id}", "RUL_Score": round(float(smoothed_rul[mask].mean()))})
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    train_df, test_df = build_matrices(args.data_dir, args.cache_dir, args.workers, use_cache=not args.no_cache)
    submission = build_submission(train_df, test_df)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_excel(args.output, index=False)

    print("\nFINAL_submission.xlsx:")
    print(submission.to_string(index=False))
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
