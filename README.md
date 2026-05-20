# KETI KSPHM 데이터 챌린지 2026 — 베어링 RUL 예측

[챌린지 페이지 (Notion)](https://www.notion.so/KSPHM-KIMM-2026-318320632f9e803d9346e2dd76d751c0)

## 챌린지 소개

KETI · KIMM 이 공동 주최하는 **KSPHM-KIMM 기계 데이터 챌린지 2026** 의 베어링
RUL (Remaining Useful Life) 예측 과제. 회전 베어링이 정상 상태에서 시작해 고장
시점까지 운전되는 동안 측정된 진동 신호 + 운전조건으로부터, **각 측정 시점에서
남아있는 베어링의 잔여 수명을 초 단위로 예측**하는 것이 목표.

산업 현장에서 RUL 예측은 예방 유지보수 의사결정의 핵심 입력이며, 본 챌린지는
이를 작은 데이터셋 (n = 4 train bearings) + 진동/운전조건 멀티모달 입력 상황에서
얼마나 잘 수행하는지를 평가한다.

## 데이터 구성

각 베어링은 하나의 run-to-failure 실험. 데이터는 600 초 (10 분) 간격으로 측정된
TDMS 진동 파일과 동기 기록된 운전조건 CSV 로 구성된다.

### Train (4 bearings, run-to-failure)

| Bearing | 파일 수 | 총 수명 |
|---|---:|---:|
| Train1 | 126 | 75,000 sec (≈ 20.8 h) |
| Train2 | 114 | 67,800 sec (≈ 18.8 h) |
| Train3 | 89  | 52,800 sec (≈ 14.7 h) |
| Train4 | 137 | 81,600 sec (≈ 22.7 h) |

### Test (6 bearings × 50 files = 300 prediction points)

Test 의 실제 고장 시점은 비공개. 모델은 각 파일에 대해 RUL_sec 만 예측한다.

### 측정 채널

| 분류 | 채널 | 의미 |
|---|---|---|
| **진동** (`.tdms`, 25.6 kHz × 60 s × 4 ch) | CH1 | Front Vertical Vibration (베어링 앞쪽 위아래) |
| | CH2 | Front Axial Vibration (베어링 앞쪽 축방향) |
| | CH3 | Rear Vertical Vibration (베어링 뒤쪽 위아래) |
| | CH4 | Rear Axial Vibration (베어링 뒤쪽 축방향) |
| **운전조건** (`_Operation.csv`, cp949) | Torque [Nm] | Rotational Torque |
| | Motor Speed [RPM] | 회전 속도 |
| | TC SP Front [℃] | 앞쪽 베어링 온도 |
| | TC SP Rear [℃] | 뒤쪽 베어링 온도 |

각 파일 번호 k 의 측정 시점은 `t_k = 600 × k` 초로 간주되고, 실제 RUL 은
`actual_RUL_k = R0 − t_k` (R0 = 해당 베어링의 고장 시점) 로 정의된다.

## 평가 지표

`challenge_score` — **비대칭 지수 패널티**. 과대 예측이 과소 예측보다 약 2.5 배
강하게 페널티를 받는다 (실제로 곧 고장날 베어링을 오래 사용 가능하다고 잘못
예측하면 유지보수 의사결정에 치명적이기 때문).

```
err_k = 100 × (actual_k − pred_k) / actual_k
over  (err ≤ 0):  s_k = exp(ln(0.5) × (−err_k) / 20)    # 반감기 20%
under (err > 0):  s_k = exp(ln(0.5) ×   err_k  / 50)    # 반감기 50%
challenge_score = mean(s_k for k with actual_k > 0) ∈ [0, 1]
```

## 본 솔루션 성능

| 지표 | 값 |
|---|---:|
| **4-fold honest LOBO CV (naive)** | **0.7685 ± 0.0478** |
| Nested-CV honest cs (HP-selection bias 제거) | 0.7379 ± 0.0234 |
| Conv1Transformer base 단독 (no stacking) | 0.5845 ± 0.0637 |
| RandomForest baseline (RMS + RPM + Torque) | 0.3977 |

자세한 분석은 `outputs/results/KSPHM2026_RUL_Report.pdf` 참조.

## 환경

- Python 3.12+ (Linux 권장)
- 필수 라이브러리: torch ≥ 2.5, numpy, pandas, scipy, nptdms, scikit-learn, matplotlib
- GPU 권장 (학습 가속, CPU 도 동작 가능)

## 데이터 배치

```
data/
├── Train/
│   ├── Train{1..4}_Operation.csv      # cp949 encoded
│   └── Train{1..4}_Vibration/*.tdms
└── Test/
    └── Test{1..6}/*.tdms
```

## 폴더 구조

```
KETI_KSPHM_data_challenge_2026/
├── main.py                          # CLI 진입점
├── main_pipeline.ipynb              # 3-cell 노트북 wrapper
├── README.md
├── requirements.txt
├── modules/
│   ├── runner.py                    # 4-layer 실행 엔진
│   ├── registry.py                  # string ID → component 매핑
│   ├── params/                      # 상수 (signal / conv1transformer / feature / stacking / posthoc / ...)
│   ├── data_io/{tdms,preprocessing,operation}/    # TDMS 로딩 + 전처리
│   ├── models/                                    # Layer 1: 베이스 모델
│   │   ├── conv1transformer/                      #   ★ default
│   │   └── iso281_l10/
│   ├── features/                                  # Layer 2: feature extractors
│   │   ├── cyclostationary/{cyclic_modulation_spectrum,spectral_kurtosis_features,kurtogram_band_features,primary_cyclostationary_features,auxiliary_cyclostationary_features}.py
│   │   ├── temporal/life_stage.py
│   │   ├── harmonic/top4_harmonic_bands.py
│   │   └── concatenate_feature_blocks.py
│   ├── stacking/                                  # Layer 3: residual 보정
│   │   ├── regressors/huber.py
│   │   └── utils/{residual_target,fit_feature_scaler,predict_residual_correction,blend_predictions}.py
│   ├── posthoc/                                   # Layer 4: 곡선 보정
│   │   ├── online_floor.py
│   │   └── offline_floor.py
│   ├── evaluation/{metrics,cv}/                   # challenge_score + LOBO CV
│   ├── visualization/{trajectory,eda}/            # plots
│   ├── submission/                                # CSV writer + summary
│   └── presets/                                   # CONFIG dict (default, conv1t_only, iso281_l10)
├── outputs/
│   ├── weights/                     # base predictor + stacking 가중치
│   └── results/                     # 제출 CSV + plot + report
├── src/                             # 외부 라이브러리 (import만, 수정 X)
│   ├── cyclostationary.py           # CSC 원천 (CMS, SK, Kurtogram)
│   └── linear_posthoc.py            # challenge_score + online_floor
└── data/                            # 입력 TDMS (gitignored)
```

## 빠른 실행

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py run                           # ★ 기본 (train + test)
python main.py test                          # 저장된 weights 로 제출 CSV만 생성
```

## 아키텍처 — 4 layer plug & swap

각 component 는 **string ID 로 식별** 되며, CLI flag 또는 Python dict 로 선택.

| Layer | 역할 | 기본값 (string ID) | 다른 옵션 |
|---|---|---|---|
| **1. Base model** | per-file RUL 1차 예측 | `conv1transformer` | `iso281_l10` |
| **2. Features** (composable list) | stacking 입력 feature | `csc_primary`, `csc_aux`, `life_stage` | `top4_harmonic`, `envelope_spectrum`, `squared_envelope_spectrum`, `wavelet_cepstrum` |
| **3. Stacking** (optional) | residual 보정 | `huber` | `ridge`, `elastic_net`, `gradient_boosting`, `None` (skip) |
| **4. Posthoc** (single choice) | 곡선 정규화 | `online_floor` | `offline_floor`, `online_mean_floor`, `online_trimmed_floor`, `r0_prior_blend_floor` |

### Layer 2/3/4 alternative 설명

**Layer 2 features (외부 실험에서 가져온 plug-in)**
- `envelope_spectrum` — Hilbert 엔벨로프 스펙트럼에서 채널당 7 지표 (5 차 하모닉 에너지 + 피크 freq/amplitude). 28-dim. RPM 입력 불필요 (신호로부터 추정).
- `squared_envelope_spectrum` — BPFO/BPFI/BSF/FTF 베어링 결함 주파수 SES band-energy. 232-dim. Train 은 Operation.csv RPM 사용, Test 는 진동에서 RPM 추정.
- `wavelet_cepstrum` — DWT (db4, 5 levels) 서브밴드 에너지/엔트로피 + cepstrum 상위 5 피크. 132-dim. RPM 불필요.

**Layer 3 stackers**
- `huber` ★ — Huber loss linear regression (현 제출, outlier-robust).
- `ridge` — closed-form L2 (collinear feature 안정).
- `elastic_net` — L1+L2 (feature selection + shrinkage).
- `gradient_boosting` — sklearn GBR (비선형 residual 패턴 학습).

**Layer 4 posthoc options**
- `online_floor` ★ — causal R0 = max(running-median(pred+t), t+margin).
- `offline_floor` — non-causal 비교용 (전체 데이터 사용).
- `online_mean_floor` — median 대신 mean (variance 낮음, robust 떨어짐).
- `online_trimmed_floor` — 상위/하위 20 % 제외 trimmed mean.
- `r0_prior_blend_floor` — train R0 (66 900 s) prior 와 online median 의 가중 평균 (초기 prior 우위 → 후기 online 우위로 점진 전환).


## CLI 예시

### 서브커맨드
```bash
python main.py train                         # train-side asset 준비 + CV + stacker fit
python main.py test                          # 저장된 weights + stacker 로 제출 CSV 생성
python main.py run                           # train 후 바로 test까지 연속 실행
python main.py --list                        # preset / component 목록
```

### Preset 전환
```bash
python main.py run --preset default               # ★ 기본 (제출용 — Conv1T + CSC + Huber + floor)
python main.py run --preset conv1t_only           # Layer 2/3 없이 base + floor 만
python main.py run --preset iso281_l10            # L10 physics-informed
python main.py run --preset default,iso281_l10    # 둘 다 실행 (각각 별도 CSV)
python main.py --list                         # 사용 가능한 preset 전체 보기
```

### 실험 weights 기반 preset (저자 로컬 실험 트랙)

`experiments/runs/rul_torch/` 의 25 개 base predictor 학습 변형이 preset 으로 노출됨.
공통적으로 default pipeline 의 base 모델만 해당 실험의 가중치로 교체하고, CSC +
Huber + floor 스택은 그대로 사용한다.

| Preset | 변형 의도 |
|---|---|
| `k1_noise05` | early-stop (patience=10), noise σ=0.05 — **이전 제출에 사용** (val cs ≈ 0.859) |
| `k3_noise02`, `k4_noise10` | noise σ ablation |
| `k1plus_noise05_l3` | 3 layers (vs default 2) |
| `j1_mixup04`, `j2_mixup_s44`, `j3_mixup02`, `m1_mixup_noise` | mixup augmentation |
| `e2_seed44`, `e3_seed48`, `f4_seed44`, `f5_seed48` | 다른 random seed (재현성 확인) |
| `f1_lr4e4`, `overw3_lr2e4_e64p20` | learning rate / 학습일정 변형 |
| `g1_overw4_lr4e4`, `g2_overw4_s44`, `overw3`, `overw4` | over_pred_weight 변형 |
| `i1_wd1e2` | weight decay 1e-2 |
| `i2_seg20` | segment 20s |
| `overw3_drop5`, `overw3_e64p20`, `f1_lr4e4_e64p20` | dropout / epoch / patience |
| `base` | 초기 vanilla baseline |
| `k2_noise05_s44`, `k1plus_noise05_l3` | 추가 noise 조합 |

> ⚠️ 실험 weights 는 `.gitignore` 로 인해 GitHub 에는 포함되지 않는다. 본 저자
> 로컬에서만 동작하며, clone 한 사용자는 `--preset default` 만 검증 가능.

### Layer 단위 override
```bash
python main.py run --base-model iso281_l10                # Layer 1 swap
python main.py run --features csc_primary,life_stage      # Layer 2 명시
python main.py run --add-feature top4_harmonic            # Layer 2 에 추가
python main.py run --remove-feature csc_aux               # Layer 2 에서 제거
python main.py run --stacker huber                        # Layer 3 swap (huber / ridge / elastic_net / gradient_boosting)
python main.py run --no-stacker                           # Layer 3 skip
python main.py run --posthoc offline_floor                # Layer 4 단일 선택
python main.py run --add-feature wavelet_cepstrum         # default features 에 wavelet_cepstrum 추가
```

### base weight 로드 / 학습 분리
```bash
python main.py train --base-source load --weights-dir outputs/weights
python main.py train --base-source train --weights-dir outputs/weights
python main.py test --weights-dir outputs/weights --posthoc online_floor
python main.py test --weights-dir experiments/runs/rul_torch/K1_noise05 --weights-layout experiment
```

### 정보 확인
```bash
python main.py --list                         # 모든 preset + 각 layer 의 component ID
python main.py run --skip-viz                 # plot 생략
```

## 코드에서 직접 호출

```python
from modules import runner
from modules.presets.default import CONFIG

# 기본 실행 (제출 파이프라인 재현)
state = runner.run(CONFIG)          # train + test

# train / test 분리 실행
train_state = runner.run_train(CONFIG)
test_state = runner.run_test(CONFIG, state=train_state)

# Layer 1 swap
state = runner.run({**CONFIG, 'base_model': 'iso281_l10'})

# Layer 3 skip
state = runner.run({**CONFIG, 'stacker': None})

# Hybrid (구성 가능)
state = runner.run({**CONFIG, 'base_model': 'iso281_l10', 'stacker': 'huber'})
```

## 새 component 추가 (main 코드 수정 없음)

새 base model 을 추가하려면:

1. `modules/models/<my_model>/__init__.py` 생성, 다음 인터페이스 구현:
   ```python
   MODEL_ID = 'my_model'
   def predict_train(train_id): ...     # returns dict with 'base_pred', 't', 'actual', ...
   def predict_test(test_id): ...
   ```
2. `modules/registry.py` 에 ID → 모듈 경로 한 줄 추가:
   ```python
   BASE_MODELS['my_model'] = 'modules.models.my_model'
   ```
3. 즉시 사용 가능: `python main.py run --base-model my_model`
4. (선택) 기본 preset 으로 만들고 싶으면 `modules/presets/<my_preset>.py` 생성.

같은 패턴으로 Layer 2/3/4 도 확장 가능.

## 산출물

| 파일 | 설명 |
|---|---|
| `outputs/results/team_validation.csv` | ★ 제출 CSV (300 rows = 6 test bearings × 50 files) |
| `outputs/results/train_trajectories.png` | 4-fold validation 시각화 |
| `outputs/results/test_trajectories.png` | 6 test bearing 시각화 |
| `outputs/results/KSPHM2026_RUL_Report.{docx,pdf}` | 정식 리포트 |
| `outputs/weights/base_predictor_fold{1..4}.pt` | Conv1Transformer fold 가중치 |
| `outputs/weights/base_predictor_fold{1..4}_summary.json` | target 정규화 통계 |
| `outputs/weights/stacking_model.pkl` | StandardScaler + Huber pickle |
