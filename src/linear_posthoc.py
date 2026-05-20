"""Linear post-hoc transform for KSPHM RUL predictions.

Insight: 실제 RUL 은 시간에 정확히 slope = -1 sec/sec (file 간 600초 간격).
모델 prediction 은 noisy 이지만 평균적으로 정답 근방.

Transform: per-bearing 으로 prediction 들을 robust 하게 1차 회귀선에 합치되, slope 는
물리학적 참값 -1 로 고정하고 intercept R_0 만 추정.

  pred_RUL_sec_linear(t) = max(0, R_0 - t)
  R_0 = median(pred_RUL_sec + time_sec)   # robust to outlier predictions

Usage:
  apply_to_run("path/to/run/", split="val")    # uses fold_val{N}/file_predictions.csv
  apply_to_test("path/to/artifacts/test_file_predictions.csv")
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ----- challenge_score (from notebook) -----
def challenge_score(actual: np.ndarray, pred: np.ndarray) -> float:
    a = np.asarray(actual, dtype=float)
    p = np.asarray(pred, dtype=float)
    valid = a > 0
    a, p = a[valid], p[valid]
    err = 100.0 * (a - p) / a
    out = np.empty_like(err)
    over = err <= 0
    out[over] = np.exp(np.log(0.5) * (-err[over]) / 20.0)
    out[~over] = np.exp(np.log(0.5) * err[~over] / 50.0)
    return float(out.mean())


# ----- core transforms -----
def transform_median_slope_neg1(pred: np.ndarray, time_sec: np.ndarray) -> tuple[np.ndarray, float]:
    """Robust intercept (median), physical slope (-1). Best variant on F1 val."""
    R0 = float(np.median(pred + time_sec))
    return np.maximum(0.0, R0 - time_sec), R0


def transform_mean_slope_neg1(pred: np.ndarray, time_sec: np.ndarray) -> tuple[np.ndarray, float]:
    R0 = float(np.mean(pred + time_sec))
    return np.maximum(0.0, R0 - time_sec), R0


def transform_lsq_free(pred: np.ndarray, time_sec: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Free linear regression (slope and intercept both fit)."""
    A = np.vstack([time_sec, np.ones_like(time_sec)]).T
    m, b = np.linalg.lstsq(A, pred, rcond=None)[0]
    return np.maximum(0.0, m * time_sec + b), float(m), float(b)


def transform_trimmed_slope_neg1(pred: np.ndarray, time_sec: np.ndarray, trim: float = 0.2) -> tuple[np.ndarray, float]:
    """Trimmed mean intercept (drop outer `trim` fraction), slope = -1."""
    R_vals = pred + time_sec
    R_sorted = np.sort(R_vals)
    n = len(R_vals)
    k = max(1, int(n * trim))
    R0 = float(R_sorted[k:-k].mean())
    return np.maximum(0.0, R0 - time_sec), R0


# ----- per-fold val evaluation (sanity check on training folds) -----
def evaluate_on_run(run_dir: Path) -> dict:
    """Run linear post-hoc on each fold's val predictions, return cs comparison."""
    fold_results = []
    for fold in [1, 2, 3, 4]:
        fp = run_dir / f"fold_val{fold}" / "file_predictions.csv"
        if not fp.exists():
            continue
        df = pd.read_csv(fp).sort_values("file_idx")
        actual = df["RUL_sec"].to_numpy()
        pred = df["pred_RUL_sec"].to_numpy()
        t = df["time_sec"].to_numpy()
        pred_lin, R0 = transform_median_slope_neg1(pred, t)
        cs_orig = challenge_score(actual, pred)
        cs_lin = challenge_score(actual, pred_lin)
        fold_results.append({
            "fold": fold,
            "cs_orig": cs_orig,
            "cs_linear": cs_lin,
            "delta": cs_lin - cs_orig,
            "R0": R0,
            "actual_total_life": float(df["train_total_life_sec"].iloc[0]) if "train_total_life_sec" in df.columns else None,
        })
    return {
        "run_dir": str(run_dir),
        "fold_results": fold_results,
        "mean_orig": np.mean([r["cs_orig"] for r in fold_results]),
        "mean_linear": np.mean([r["cs_linear"] for r in fold_results]),
    }


# ----- apply to test predictions and save submission -----
def apply_to_test(test_file_predictions_csv: Path, out_dir: Path, label: str = "linear_posthoc") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(test_file_predictions_csv)
    pred_col = "pred_RUL_sec_mean" if "pred_RUL_sec_mean" in df.columns else "pred_RUL_sec"
    out = []
    for tid, g in df.groupby("test_id"):
        g = g.sort_values("file_idx").copy()
        t = g["time_sec"].to_numpy()
        pred = g[pred_col].to_numpy()
        pred_lin, R0 = transform_median_slope_neg1(pred, t)
        g["pred_RUL_sec_linear"] = pred_lin
        g["linear_R0"] = R0
        out.append(g)
    final = pd.concat(out, ignore_index=True)
    final["pred_RUL_sec_linear_mono"] = final.groupby("test_id")["pred_RUL_sec_linear"].cummin()

    file_no_col = "tdms_file_no" if "tdms_file_no" in final.columns else "file_no"
    sub = final[["test_id", file_no_col, "time_sec", "pred_RUL_sec_linear", "pred_RUL_sec_linear_mono"]].rename(
        columns={file_no_col: "file_no",
                 "pred_RUL_sec_linear": "pred_RUL_sec",
                 "pred_RUL_sec_linear_mono": "pred_RUL_sec_monotonic"}
    )
    sub_path = out_dir / f"submission_{label}.csv"
    sub.to_csv(sub_path, index=False)
    final.to_csv(out_dir / f"test_file_predictions_{label}.csv", index=False)
    return sub_path


# ----- visualizations -----
def plot_val_comparison(run_dir: Path, out_path: Path) -> None:
    """4-fold val: segment + file predictions as actual scatter points,
    linear post-hoc curve, GT line."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes = axes.flatten()
    for i, fold in enumerate([1, 2, 3, 4]):
        file_fp = run_dir / f"fold_val{fold}" / "file_predictions.csv"
        seg_fp = run_dir / f"fold_val{fold}" / "segment_predictions.csv"
        if not file_fp.exists():
            continue
        df = pd.read_csv(file_fp).sort_values("file_idx")
        t_h = df["time_sec"].to_numpy() / 3600
        actual_k = df["RUL_sec"].to_numpy() / 1000
        pred_k = df["pred_RUL_sec"].to_numpy() / 1000
        pred_lin_sec, R0 = transform_median_slope_neg1(df["pred_RUL_sec"].to_numpy(), df["time_sec"].to_numpy())
        pred_lin_k = pred_lin_sec / 1000

        cs_orig = challenge_score(df["RUL_sec"].to_numpy(), df["pred_RUL_sec"].to_numpy())
        cs_lin = challenge_score(df["RUL_sec"].to_numpy(), pred_lin_sec)

        ax = axes[i]
        # GT line
        ax.plot(t_h, actual_k, "k--", lw=2, label="GT RUL", zorder=4)
        # segment-level predictions (small dots, faint) — each file has 6 segments
        if seg_fp.exists():
            seg_df = pd.read_csv(seg_fp)
            t_seg_h = seg_df["absolute_time_sec"].to_numpy() / 3600
            pred_seg_k = seg_df["pred_RUL_sec"].to_numpy() / 1000
            ax.scatter(t_seg_h, pred_seg_k, s=4, alpha=0.18, color="C0",
                       label=f"orig segment pred (n={len(seg_df)})", zorder=2)
        # file-level predictions (bigger scatter dots)
        ax.scatter(t_h, pred_k, s=20, alpha=0.7, color="C0", edgecolors="navy", linewidths=0.4,
                   label=f"orig file pred (n={len(df)}, cs={cs_orig:.3f})", zorder=3)
        # linear post-hoc curve
        ax.plot(t_h, pred_lin_k, color="C3", lw=2.5, label=f"linear post-hoc (cs={cs_lin:.3f})", zorder=5)
        ax.axhline(R0 / 1000, color="C3", ls=":", alpha=0.5, label=f"R_0 = {R0:.0f}s ({R0/3600:.1f}h)")
        life_h = float(df["RUL_sec"].iloc[0]) / 3600
        ax.set_title(f"fold {fold} (val=Train{fold}, life={life_h:.1f}h)\nΔcs = {cs_lin - cs_orig:+.4f}")
        ax.set_xlabel("elapsed time (h)")
        ax.set_ylabel("RUL (×1000 s)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper right")
    plt.suptitle(f"{run_dir.name}\nLinear post-hoc (slope=-1, median intercept) on 4-fold val", fontsize=11, y=1.0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close()


def plot_test_linear_curves(test_file_predictions_csv: Path, out_path: Path, run_label: str = "F1",
                             segment_predictions_csv: Path | None = None) -> None:
    """Per-test_id: segment + file predictions as actual scatter points,
    linear post-hoc curve, R_0 marker."""
    df = pd.read_csv(test_file_predictions_csv)
    pred_col = "pred_RUL_sec_mean" if "pred_RUL_sec_mean" in df.columns else "pred_RUL_sec"
    test_ids = sorted(df["test_id"].unique())
    seg_df = None
    if segment_predictions_csv is not None and Path(segment_predictions_csv).exists():
        seg_df = pd.read_csv(segment_predictions_csv)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    for i, tid in enumerate(test_ids):
        g = df[df.test_id == tid].sort_values("file_idx")
        t_h = g["time_sec"].to_numpy() / 3600
        pred_k = g[pred_col].to_numpy() / 1000
        pred_lin_sec, R0 = transform_median_slope_neg1(g[pred_col].to_numpy(), g["time_sec"].to_numpy())
        pred_lin_k = pred_lin_sec / 1000
        ax = axes[i]
        # segment-level dots (300 per Test_ID)
        if seg_df is not None and "test_id" in seg_df.columns:
            seg_g = seg_df[seg_df.test_id == tid]
            if len(seg_g) > 0:
                t_seg_h = seg_g["absolute_time_sec"].to_numpy() / 3600
                pred_seg_k = seg_g["pred_RUL_sec"].to_numpy() / 1000
                ax.scatter(t_seg_h, pred_seg_k, s=4, alpha=0.18, color="C0",
                           label=f"seg pred (n={len(seg_g)})", zorder=2)
        # file-level dots (50 per Test_ID)
        ax.scatter(t_h, pred_k, s=22, alpha=0.7, color="C0", edgecolors="navy", linewidths=0.4,
                   label=f"file pred (n={len(g)})", zorder=3)
        # linear post-hoc curve
        ax.plot(t_h, pred_lin_k, color="C3", lw=2.5, label=f"linear (R_0={R0:.0f}s)", zorder=4)
        ax.axhline(R0 / 1000, color="C3", ls=":", alpha=0.5)
        ax.set_title(f"Test{tid}  R_0={R0/3600:.1f}h")
        ax.set_xlabel("elapsed time (h)")
        ax.set_ylabel("RUL (×1000 s)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    plt.suptitle(f"{run_label} — Linear post-hoc on test predictions", fontsize=11, y=1.0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close()


# ----- main: produce all artifacts for the canonical runs -----
def main():
    REPO = Path("/home/agent05/KETI_KSPHM_data_challenge_2026")
    RUNS = REPO / "output/jupyter-notebook/runs"
    ART = REPO / "output/jupyter-notebook/artifacts"
    OUT = REPO / "method_experiments/linear_posthoc_submissions"
    OUT.mkdir(parents=True, exist_ok=True)

    targets = [
        ("F1_seed46", "rul_torch/F1_lr4e4"),
        ("F4_seed44", "rul_torch/F4_seed44"),
        ("F5_seed48", "rul_torch/F5_seed48"),
        ("K1_noise_s46", "rul_torch/K1_noise05"),
        ("K2_noise_s44", "rul_torch/K2_noise05_s44"),
        ("J1_mixup_s46", "rul_torch/J1_mixup04"),
        ("J2_mixup_s44", "rul_torch/J2_mixup_s44"),
    ]

    summary = []
    for label, run in targets:
        run_dir = RUNS / run
        ev = evaluate_on_run(run_dir)
        ev["label"] = label
        summary.append(ev)
        # plots
        plot_val_comparison(run_dir, OUT / f"val_linear_{label}.png")
        # test
        test_csv = ART / run / "test_file_predictions.csv"
        seg_csv = ART / run / "test_segment_predictions.csv"
        if test_csv.exists():
            apply_to_test(test_csv, OUT, label=label)
            plot_test_linear_curves(test_csv, OUT / f"test_linear_{label}.png", run_label=label,
                                     segment_predictions_csv=seg_csv if seg_csv.exists() else None)

    # Multi-seed ensemble: K1 + K2 average then linear post-hoc
    k1 = pd.read_csv(ART / targets[3][1] / "test_file_predictions.csv").sort_values(["test_id", "file_idx"]).reset_index(drop=True)
    k2 = pd.read_csv(ART / targets[4][1] / "test_file_predictions.csv").sort_values(["test_id", "file_idx"]).reset_index(drop=True)
    k_avg = k1.copy()
    k_avg["pred_RUL_sec_mean"] = (k1["pred_RUL_sec_mean"].to_numpy() + k2["pred_RUL_sec_mean"].to_numpy()) / 2.0
    ensemble_csv = OUT / "_temp_K_ensemble.csv"
    k_avg.to_csv(ensemble_csv, index=False)
    apply_to_test(ensemble_csv, OUT, label="K_ensemble")
    plot_test_linear_curves(ensemble_csv, OUT / "test_linear_K_ensemble.png", run_label="K_ensemble (K1+K2 avg)")
    ensemble_csv.unlink()

    # save summary json
    summary_for_json = []
    for s in summary:
        s["fold_results"] = [
            {**r, "actual_total_life": float(r["actual_total_life"]) if r["actual_total_life"] is not None else None}
            for r in s["fold_results"]
        ]
        summary_for_json.append({k: (v if not isinstance(v, np.floating) else float(v)) for k, v in s.items()})
    json.dump(summary_for_json, open(OUT / "summary.json", "w"), indent=2, default=float)

    print(f"\n=== Linear post-hoc summary ({len(summary)} runs) ===")
    for s in summary:
        print(f"{s['label']:<18s}  orig={s['mean_orig']:.4f}  linear={s['mean_linear']:.4f}  Δ={s['mean_linear']-s['mean_orig']:+.4f}")
    print(f"\nArtifacts saved to: {OUT}")
    print("  - submission_<label>.csv  (linear post-hoc applied to test)")
    print("  - val_linear_<label>.png  (4-fold val orig vs linear comparison)")
    print("  - test_linear_<label>.png (per test_id raw + linear fit)")
    print("  - summary.json (full per-fold cs comparison)")


if __name__ == "__main__":
    main()
