# KETI KSPHM 2026 RUL Prediction

Final submission code for the KETI KSPHM 2026 bearing remaining-useful-life
task. The repository is arranged so the submission can be regenerated from raw
challenge data without committing TDMS files or generated artifacts.

## Final Method

- Input: vibration TDMS files only.
- Windowing: middle 10 seconds from each 60-second file.
- Features: time statistics, Welch-band energy, spectral kurtosis, Hilbert
  envelope-order peaks for bearing fault orders, MED-enhanced envelope-order
  peaks, and self-baseline relative features from the first three files of each
  bearing.
- Model: `HistGradientBoostingRegressor` with quantile loss on total-life target
  `time_sec + RUL_sec`.
- Post-processing: per-bearing total-life estimate from the 40th percentile of
  predicted `R0 = predicted_RUL + time_sec`, then final RUL at file 50.
- Determinism: fixed model seed and no per-test manual constants.

## Repository Files

```text
scripts/final_submission.py   # single entry point for final xlsx generation
src/final_features.py         # clean feature extraction used by the final script
requirements.txt              # minimal runtime dependencies
data/                         # local raw data only, ignored by git
results/                      # generated cache/submission files, ignored by git
```

Legacy experiment code may exist locally, but the final reproducible path is the
two Python files above.

## Data Layout

Place the challenge data under `data/`:

```text
data/
  Train/
    Train1_Vibration/*.tdms
    Train2_Vibration/*.tdms
    Train3_Vibration/*.tdms
    Train4_Vibration/*.tdms
  Test/
    Test1/*.tdms
    Test2/*.tdms
    Test3/*.tdms
    Test4/*.tdms
    Test5/*.tdms
    Test6/*.tdms
```

Train RUL is derived from each run-to-failure file count using the 600 sec
sampling interval.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/final_submission.py
```

Default output:

```text
results/submit/FINAL_submission.xlsx
```

Optional arguments:

```bash
python scripts/final_submission.py \
  --data-dir data \
  --cache-dir results/submit/_candidates \
  --output results/submit/FINAL_submission.xlsx \
  --workers 8
```

Feature extraction is the slow step. The script caches parquet matrices and
reuses them on later runs. Use `--no-cache` to force extraction again.

## Data And Artifact Policy

Raw data, TDMS files, model caches, generated submissions, reports, and
experiment outputs are excluded from git. Commit only source code and
requirements needed to rerun the final pipeline.
