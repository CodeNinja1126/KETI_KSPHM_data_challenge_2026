"""Feature extraction for the final KSPHM RUL submission pipeline.

The module is intentionally self-contained:
  - TDMS vibration input only.
  - Middle 10-second window from each 60-second file.
  - Time, frequency, envelope-order, MED, and self-baseline relative features.
  - Train RUL values are derived from each run-to-failure file count.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from nptdms import TdmsFile
from scipy.signal import butter, filtfilt, hilbert, welch
from scipy.stats import kurtosis, skew

FS = 25600.0
FILE_INTERVAL = 600.0
WIN_START_S = 25.0
WIN_END_S = 35.0
WIN_START = int(WIN_START_S * FS)
WIN_END = int(WIN_END_S * FS)

# Fault orders are fixed by the challenge bearing geometry. The RPM estimator
# searches the observed operating band around 600-1050 RPM.
FAULT_ORDERS = {
    "BPFO": 5.58,
    "BPFI": 8.40,
    "BSF": 4.68,
    "Cage": 0.40,
}
HARMONICS = [1, 2, 3]
SIDEBAND_ORDERS = [1]
BANDS = [(0, 1000), (1000, 3000), (3000, 6000), (6000, 10000), (10000, 12800)]


def default_data_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "data"


def _sorted_tdms_files(path: Path) -> list[Path]:
    def key(p: Path) -> tuple[int, str]:
        try:
            return int(p.stem), p.name
        except ValueError:
            return 0, p.name

    return sorted(path.glob("*.tdms"), key=key)


def load_tdms(path: str | Path) -> np.ndarray:
    tdms = TdmsFile.read(str(path))
    channels = tdms.groups()[0].channels()
    return np.stack([ch[:] for ch in channels[:4]], axis=1)


def rpm_est(sig: np.ndarray, fs: float = FS) -> float:
    f, pxx = welch(sig, fs=fs, nperseg=32768, noverlap=16384, window="hann")
    band = (f >= 10.0) & (f <= 17.5)
    if not np.any(band):
        return 780.0
    return float(60.0 * f[band][np.argmax(pxx[band])])


def bandpass(x: np.ndarray, lo: float, hi: float, fs: float = FS, order: int = 4) -> np.ndarray:
    nyq = fs / 2.0
    lo_n = max(lo / nyq, 1e-4)
    hi_n = min(hi / nyq, 1.0 - 1e-4)
    b, a = butter(order, [lo_n, hi_n], btype="band")
    return filtfilt(b, a, x)


def med_filter(x: np.ndarray, length: int = 30, max_iter: int = 20) -> np.ndarray:
    """Small MED front-end used to emphasize impulsive components."""
    n = len(x)
    filt = np.zeros(length)
    filt[length // 2] = 1.0

    for _ in range(max_iter):
        y = np.convolve(x, filt, mode="same")
        y4 = y**4
        y2 = y**2
        if np.sum(y2) == 0:
            break

        xmat = np.array([x[i : i + n - length + 1] for i in range(length)])[:, : len(y)]
        min_len = min(xmat.shape[1], len(y4), len(y2))
        xmat = xmat[:, :min_len]
        y4t = y4[:min_len]
        y2t = y2[:min_len]

        den = np.sum(y2t) ** 2 / (np.sum(y4t) + 1e-12) * np.sum(y2t)
        if den == 0:
            break
        next_filt = (xmat @ y4t) / (den + 1e-12)
        norm = np.sqrt(np.sum(next_filt**2))
        if norm > 0:
            next_filt /= norm
        if np.max(np.abs(next_filt - filt)) < 1e-6:
            filt = next_filt
            break
        filt = next_filt

    return np.convolve(x, filt, mode="same")


def _stft_manual(x: np.ndarray, nperseg: int = 4096) -> tuple[np.ndarray, None, np.ndarray]:
    hop = nperseg // 2
    n_frames = (len(x) - nperseg) // hop + 1
    window = np.hanning(nperseg)
    frames = np.array([x[i * hop : i * hop + nperseg] * window for i in range(n_frames)])
    zxx = np.fft.rfft(frames, axis=1).T
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / FS)
    return freqs, None, zxx


def spectral_kurtosis_stats(x: np.ndarray, nperseg: int = 4096) -> tuple[float, float]:
    _, _, zxx = _stft_manual(x, nperseg=nperseg)
    power = np.abs(zxx) ** 2
    mean_p = np.mean(power, axis=1) + 1e-30
    mean_p2 = np.mean(power**2, axis=1) + 1e-30
    sk = mean_p2 / mean_p**2 - 2.0
    return float(np.max(sk)), float(np.mean(sk))


def envelope_order_spectrum(
    x_bp: np.ndarray,
    fr: float,
    fs: float = FS,
    target_d_order: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    env = np.abs(hilbert(x_bp))
    env -= np.mean(env)

    fr = max(float(fr), 1e-6)
    nperseg_needed = int(fs / (fr * target_d_order))
    nperseg = 1
    while nperseg < nperseg_needed:
        nperseg <<= 1
    nperseg = min(nperseg, len(env) // 2)
    nperseg = max(nperseg, 256)
    noverlap = nperseg // 2

    f_env, p_env = welch(
        env,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        window="hann",
        scaling="spectrum",
    )
    return f_env / fr, np.sqrt(p_env)


def fault_peak_features(
    orders: np.ndarray,
    amp: np.ndarray,
    fault_order: float,
    harmonics: Iterable[int],
    sideband_orders: Iterable[int],
    floor_half_width: float = 1.5,
    peak_half_width: float = 0.2,
) -> dict[str, float]:
    feats: dict[str, float] = {}
    for h in harmonics:
        center = h * fault_order
        pmask = (orders >= center - peak_half_width) & (orders <= center + peak_half_width)
        pk = float(amp[pmask].max()) if np.any(pmask) else 0.0

        fmask = (
            (orders >= center - floor_half_width)
            & (orders <= center + floor_half_width)
            & ~((orders >= center - peak_half_width) & (orders <= center + peak_half_width))
        )
        floor = float(np.percentile(amp[fmask], 50)) if np.sum(fmask) > 3 else float(np.mean(amp))

        feats[f"h{h}_abs"] = pk
        feats[f"h{h}_snr"] = pk / (floor + 1e-30)
        for sb in sideband_orders:
            for sign, suffix in [(1, "p"), (-1, "m")]:
                sb_center = center + sign * sb
                smask = (orders >= sb_center - peak_half_width) & (orders <= sb_center + peak_half_width)
                feats[f"h{h}_sb{sb}{suffix}_abs"] = float(amp[smask].max()) if np.any(smask) else 0.0
    return feats


def time_features(x: np.ndarray) -> dict[str, float]:
    rms = float(np.sqrt(np.mean(x**2)))
    peak = float(np.max(np.abs(x)))
    p2p = float(np.ptp(x))
    kurt = float(kurtosis(x, fisher=True))
    skw = float(skew(x))
    mean_abs = float(np.mean(np.abs(x))) + 1e-30
    sqrt_mean = float(np.mean(np.sqrt(np.abs(x) + 1e-30))) ** 2 + 1e-30
    return {
        "rms": rms,
        "peak": peak,
        "p2p": p2p,
        "kurt": kurt,
        "skew": skw,
        "crest": peak / (rms + 1e-30),
        "shape": rms / mean_abs,
        "impulse": peak / mean_abs,
        "clear": peak / sqrt_mean,
    }


def freq_features(x: np.ndarray, fs: float = FS) -> dict[str, float]:
    f, pxx = welch(x, fs=fs, nperseg=8192, noverlap=4096, window="hann")
    df = f[1] - f[0]
    feats: dict[str, float] = {}
    for i, (lo, hi) in enumerate(BANDS):
        mask = (f >= lo) & (f < hi)
        feats[f"band{i}_e"] = float(np.sum(pxx[mask]) * df)
    feats["spec_centroid"] = float(np.sum(f * pxx) / (np.sum(pxx) + 1e-30))
    p_norm = pxx / (np.sum(pxx) + 1e-30) + 1e-30
    feats["spec_entropy"] = float(-np.sum(p_norm * np.log(p_norm)))
    return feats


def extract_features_file(path: str | Path, fr: float | None = None) -> dict[str, float]:
    x4 = load_tdms(path)
    x4w = x4[WIN_START:WIN_END, :]

    energies = [np.mean(x4w[:, c] ** 2) for c in range(4)]
    best_ch = int(np.argmax(energies))
    if fr is None:
        try:
            fr_est = rpm_est(x4w[:, best_ch]) / 60.0
        except Exception:
            fr_est = 13.0
    else:
        fr_est = float(fr) / 60.0

    feats: dict[str, float] = {}

    sk_vals = []
    for c in range(4):
        try:
            sk_vals.append(spectral_kurtosis_stats(x4w[:, c], nperseg=2048))
        except Exception:
            sk_vals.append((0.0, 0.0))
    feats["sk_max_avg"] = float(np.mean([v[0] for v in sk_vals]))
    feats["sk_mean_avg"] = float(np.mean([v[1] for v in sk_vals]))

    for c in range(4):
        x = x4w[:, c].astype(np.float64)
        for k, v in time_features(x).items():
            feats[f"ch{c}_{k}"] = v
        for k, v in freq_features(x).items():
            feats[f"ch{c}_{k}"] = v

    bp_lo, bp_hi = 2000, 10000
    med_suffixes = [
        f"h{h}_{suffix}"
        for h in HARMONICS
        for suffix in ["abs", "snr", "sb1p_abs", "sb1m_abs"]
    ]

    for c in range(4):
        x = x4w[:, c].astype(np.float64)
        try:
            x_bp = bandpass(x, bp_lo, bp_hi)
        except Exception:
            x_bp = x.copy()

        orders, amp = envelope_order_spectrum(x_bp, fr_est)
        for name, order in FAULT_ORDERS.items():
            peaks = fault_peak_features(orders, amp, order, HARMONICS, SIDEBAND_ORDERS)
            for k, v in peaks.items():
                feats[f"ch{c}_{name}_{k}"] = v

        try:
            x_med = med_filter(x_bp, length=30, max_iter=15)
            orders_m, amp_m = envelope_order_spectrum(x_med, fr_est)
            for name, order in FAULT_ORDERS.items():
                peaks_m = fault_peak_features(orders_m, amp_m, order, HARMONICS, SIDEBAND_ORDERS)
                for k, v in peaks_m.items():
                    feats[f"ch{c}_{name}_med_{k}"] = v
        except Exception:
            for name in FAULT_ORDERS:
                for key in med_suffixes:
                    feats[f"ch{c}_{name}_med_{key}"] = feats.get(f"ch{c}_{name}_{key}", 0.0)

    feats["fr_hz"] = float(fr_est)
    return feats


def _derive_rul_map(files: list[Path]) -> dict[int, float]:
    last_idx = len(files) - 1
    return {k: float((last_idx - k) * FILE_INTERVAL) for k in range(len(files))}


def _extract_train_file(args: tuple[int, int, Path, float]) -> dict[str, float] | None:
    bid, k, fpath, rul_sec = args
    try:
        feats = extract_features_file(fpath)
        feats["bearing_id"] = bid
        feats["file_idx"] = k
        feats["time_sec"] = k * FILE_INTERVAL
        feats["RUL_sec"] = rul_sec
        return feats
    except Exception as exc:
        print(f"  [WARN] Train{bid} file {k}: {exc}", flush=True)
        return None


def _extract_test_file(args: tuple[int, int, Path]) -> dict[str, float] | None:
    tid, k, fpath = args
    try:
        feats = extract_features_file(fpath)
        feats["test_id"] = tid
        feats["file_idx"] = k
        feats["time_sec"] = k * FILE_INTERVAL
        return feats
    except Exception as exc:
        print(f"  [WARN] Test{tid} file {k}: {exc}", flush=True)
        return None


def load_train_bearing(bid: int, data_dir: str | Path | None = None, pool=None) -> list[dict[str, float]]:
    data_root = Path(data_dir) if data_dir is not None else default_data_dir()
    vib_dir = data_root / "Train" / f"Train{bid}_Vibration"
    files = _sorted_tdms_files(vib_dir)
    if not files:
        raise FileNotFoundError(f"No TDMS files found under {vib_dir}")

    rul_map = _derive_rul_map(files)
    args = [(bid, k, fpath, rul_map[k]) for k, fpath in enumerate(files) if k in rul_map]
    results = pool.map(_extract_train_file, args) if pool is not None else [_extract_train_file(a) for a in args]
    return [r for r in results if r is not None]


def load_test_bearing(tid: int, data_dir: str | Path | None = None, pool=None) -> list[dict[str, float]]:
    data_root = Path(data_dir) if data_dir is not None else default_data_dir()
    vib_dir = data_root / "Test" / f"Test{tid}"
    files = _sorted_tdms_files(vib_dir)[:50]
    if not files:
        raise FileNotFoundError(f"No TDMS files found under {vib_dir}")

    args = [(tid, k, fpath) for k, fpath in enumerate(files)]
    results = pool.map(_extract_test_file, args) if pool is not None else [_extract_test_file(a) for a in args]
    return [r for r in results if r is not None]


def add_relative_features(df: pd.DataFrame, id_col: str, n_baseline: int = 3) -> pd.DataFrame:
    feat_cols = [
        c
        for c in df.columns
        if c
        not in {
            id_col,
            "file_idx",
            "time_sec",
            "RUL_sec",
            "bearing_id",
            "test_id",
            "fr_hz",
        }
    ]

    out_parts = []
    for _, grp in df.groupby(id_col):
        grp = grp.sort_values("file_idx").copy()
        baseline = grp[grp["file_idx"] < n_baseline][feat_cols].mean()
        for fc in feat_cols:
            bval = float(baseline[fc])
            if abs(bval) < 1e-10:
                bval = 1.0
            grp[fc + "_rel"] = grp[fc] / bval
        out_parts.append(grp)
    return pd.concat(out_parts, ignore_index=True)
