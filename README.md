# Bearing RUL Prediction — KSPHM-KIMM Machine Data Challenge 2026

[![Challenge](https://img.shields.io/badge/KSPHM--KIMM-Data%20Challenge%202026-blue)](https://www.ksphm.org)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-HistGBM-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org)

Remaining-useful-life (RUL) prediction for six test bearings from raw vibration
TDMS signals (60 s @ 25.6 kHz, 4 channels), trained on only four run-to-failure
bearings. The final submission combines ~900 physics-informed vibration
features, a total-life quantile model, and a per-bearing total-life floor —
chosen after five leaderboard submissions revealed a systematic mismatch
between small-sample CV and the actual leaderboard.

<p align="center">
  <img src="assets/final_leaderboard.png" alt="Final leaderboard" width="720">
</p>
<p align="center"><i>Final leaderboard (KSPHM-KIMM Data Challenge 2026)</i></p>

## Highlights

- **Self-baseline relative features** — every feature is also expressed
  relative to the mean of each bearing's first three files, cancelling sensor
  gain and mounting differences between train and test rigs.
- **Total-life quantile target** — the model predicts total life
  `T_fail = t + RUL` with `HistGradientBoostingRegressor` (quantile = 0.5),
  aligning all files of a bearing to one life intercept consistent with the
  physical RUL slope of −1 s/s.
- **floor40 post-processing** — the per-bearing 40th percentile of predicted
  total life becomes a single `R0`, and the submitted RUL is
  `max(0, R0 − 29,400)`; no per-test manual constants anywhere.
- **CV ≠ LB finding** — deep models (Conv1Transformer, PatchTST) with CV up to
  0.90 scored only 0.28–0.31 on the leaderboard, while raising the prediction
  scale to ~30k s lifted the LB to 0.46. The final method is selected from
  submission evidence, not CV alone.

## Results

Five preliminary submissions (validation leaderboard, June 1–5) and the final
submission (June 8):

| # | Method | Mean pred (s) | CV | Leaderboard |
|---|--------|--------------:|-----:|------------:|
| 1 | Conv1Transformer + CSC + Huber + online floor | 6,560 | 0.7685 | 0.2796 |
| 2 | Conv1T (noise aug) + R0=67k prior blend | 10,483 | 0.9046 | 0.3062 |
| 3 | PatchTST 4-fold ensemble | 26,544 | 0.4725 | 0.4467 |
| 4 | **901 features + HistGBM total-life q0.3** | 31,265 | 0.5336 | **0.4596** |
| 5 | env/frac + relative-RUL low-scale ensemble | 18,048 | 0.4797 | 0.4104 |
| **Final** | **All features + HistGBM total-life q0.5 + floor40** | 32,632 | — | **0.4923** (11th) |

Final submitted RUL per bearing (`results/submit/FINAL_submission.xlsx`):

| Test1 | Test2 | Test3 | Test4 | Test5 | Test6 |
|------:|------:|------:|------:|------:|------:|
| 36,470 | 26,604 | 27,013 | 26,222 | 36,827 | 42,653 |

The full story — offline CV progression (0.25 → 0.90), the CV–LB mismatch
analysis, and the final method rationale — is in **[REPORT.md](REPORT.md)**.

## Reproduction

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place the challenge data under `data/` (not tracked by git):

```text
data/
├── Train/
│   └── Train{1..4}_Vibration/
│       └── *.tdms
└── Test/
    └── Test{1..6}/
        └── *.tdms
```

Generate the final submission:

```bash
python scripts/final_submission.py
# → results/submit/FINAL_submission.xlsx
```

Feature extraction is the slow step; parquet matrices are cached and reused
(`--no-cache` forces re-extraction). The output is deterministic
(`random_state = 0`, no per-test constants).

The modular pipeline used for the deep-learning submissions is driven by
`main.py`:

```bash
python main.py --list                       # presets + per-layer components
python main.py run                          # default preset (Conv1T + CSC + Huber + online floor)
python main.py run --posthoc offline_floor  # swap layer-4 post-processing
```

## Repository Structure

```text
KETI_KSPHM_data_challenge_2026/
├── main.py                  # CLI for the layered modular pipeline
├── scripts/
│   └── final_submission.py  # final submission entry point (features → HistGBM → floor40)
├── src/
│   └── final_features.py    # feature extraction for the final pipeline
├── modules/                 # pluggable layers: data_io / features / models / stacking / posthoc / presets
├── tests/                   # config & CLI unit tests
├── notebooks/
│   └── eda/                 # EDA notebooks (TDMS plots, 3D FFT, harmonic features)
├── assets/                  # images used by README and REPORT
├── reports/                 # REPORT.tex + REPORT.pdf (XeLaTeX)
├── REPORT.md                # full challenge report (submissions, scores, method)
├── requirements.txt
├── data/                    # local only — ignored by git
├── results/                 # local only — ignored by git
└── experiments/             # local only — ignored by git
```

## Report

- [REPORT.md](REPORT.md) — full Korean report: challenge setup, method
  progression, all five leaderboard submissions with scores, final method, and
  lessons learned.
- [reports/REPORT.pdf](reports/REPORT.pdf) — the same report typeset with
  LaTeX ([source](reports/REPORT.tex), XeLaTeX + Noto CJK KR).

## Contact

Sujin Kim — KETI (Korea Electronics Technology Institute)
GitHub: [@sujin-1013](https://github.com/sujin-1013)
