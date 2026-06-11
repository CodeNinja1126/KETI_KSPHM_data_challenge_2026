# KSPHM-KIMM 기계 데이터 챌린지 2026 — 베어링 RUL 예측 최종 리포트

> **최종 제출**: 전체 피처 기반 HistGBM 총수명 분위수(q0.5) 모델 + floor40 후처리
> **예비 제출 최고 LB**: **0.4596** (제출 4, HistGBM total-life q0.3)
> **최종 리더보드**: 발표 후 [아래 표](#6-최종-리더보드)와 `assets/final_leaderboard.png`에 기록

---

## 1. 챌린지 개요

| 항목 | 내용 |
| --- | --- |
| 주관 | 한국PHM학회, 한국기계연구원 (운영: 아주대학교) |
| 과제 | Test1~Test6 베어링 6개의 잔여수명(RUL, 초) 예측 |
| 입력 | 베어링당 진동 TDMS 파일 (60초 @ 25.6 kHz, 4채널), 파일 간격 600초 |
| Train | Run-to-failure 베어링 4개 (각 89~137 파일, 총수명 약 53k~82k초) |
| Test | 베어링 6개 × 첫 50파일만 제공 (마지막 관측 시점 `t = 29,400초`) |
| 채점식 | 베어링별 challenge score 평균. 과대예측 20초 half-life, 과소예측 50초 half-life로 과대예측에 더 가혹하다 |
| 제출 일정 | 예비 제출 6/1~6/5 (Validation Set, 리더보드 공개), 최종 제출 6/8 (xlsx, 코드, 보고서) |

핵심 제약은 다음과 같다.

- Train run-to-failure 베어링이 4개뿐이라 leave-one-bearing-out CV의 분산이 크다.
- Test 첫 50파일은 대부분 pre-knee 구간이라 열화 신호가 약하다.
- 제출 코드는 public LB 점수, 역산 라벨, Test별 수동 상수를 사용하지 않아야 한다.

---

## 2. 접근법 개발 과정 (오프라인 CV 단계별 개선)

예비 제출 이전, 4-fold leave-one-bearing-out **honest online CV** 기준으로 방법을 단계적으로 쌓아 올렸다. 각 행은 이전 단계 위에 해당 방법을 추가한 결과다.

| # | 추가한 방법 | val cs (4-fold) | Δ |
|---|---|---:|---:|
| 0 | Trivial floor (전부 RUL=0) | 0.2500 | — |
| 1 | RF baseline (4채널 RMS, RPM, Torque) | 0.3977 | +0.148 |
| 2 | **Conv1Transformer** (K1, noise aug, asymmetric loss) | 0.5845 | +0.187 |
| 3 | Online floor posthoc (인과적 R0 추정, slope −1) | 0.6257 | +0.041 |
| 4 | Ridge stacking on life-stage `t1 = t/t_max` | 0.7431 | +0.117 |
| 5 | **Cyclostationary(CSC) 피처** ch2, ch3 | 0.8285 | +0.088 |
| 6 | Huber regressor (ε=1.15, outlier-robust) | 0.8400 | +0.012 |
| 7 | GPU multi-Nw STFT 피처 (Nw=384, ch3, CMS+SK) | 0.8592 | +0.019 |
| 8 | Test-time R0 prior blend (R0=67k, blend_n=9) | **0.9046** | +0.045 |

방법별 요점은 다음과 같다.

- **Conv1Transformer (K1)**: 16배 downsample한 신호를 Conv1d patch embedding을 거쳐 3-layer Transformer에 입력한다. 비대칭 SmoothL1 loss로 채점식의 과대예측 패널티에 대응했다.
- **Online floor**: 시점 k까지의 누적 예측으로 총수명 R0를 median 추정하고 `RUL = max(0, R0 − t)`로 변환한다. 인과적(causal)이라 미래 정보 누수가 없다.
- **CSC 피처**: 베어링 결함의 cyclostationary 변조 신호를 잡는다 (Antoni Fast Spectral Coherence, Spectral Kurtosis, kurtogram). 채널 ablation 결과 ch2와 ch3 조합이 최적이었고, ch1은 노이즈로 오히려 성능을 떨어뜨렸다. 1.5~3.5 kHz envelope 대역이 주요 결함 공진으로 확인되었다.
- **GPU 가속**: PyTorch batched 피처 추출(numpy 대비 100배)과 batched IRLS Huber 회귀(sklearn 대비 1000배)로 49K개 config 그리드 탐색을 4분에 수행했다.
- **Nested CV 검증**: outer-fold HP-freeze 기준 0.7304 ± 0.153이었다. naive CV 대비 0.17의 하이퍼파라미터 선택 편향을 정량화했고, 실제 test 기대치는 0.77~0.85로 추정했다.

상세 실험 로그와 ablation 표는 로컬 `results/`, `experiments/` 디렉토리(git 미추적)에 보존되어 있다.

---

## 3. 예비 제출 5회와 실제 리더보드

예비 제출 기간(6/1~6/5)에 5회 제출했다. **CV와 실제 LB가 일치하지 않는다**는 사실이 가장 중요한 발견이었다.

| 제출 | 주요 방법 | 평균 예측 (초) | CV | 실제 LB |
| --- | --- | ---: | ---: | ---: |
| 1 | Conv1Transformer, CSC, Huber, online floor | 6,560 | 0.7685 | 0.2796 |
| 2 | Conv1T noise, R0=67k prior blend | 10,483 | 0.9046 | 0.3062 |
| 3 | PatchTST 4-fold ensemble | 26,544 | 0.4725 | 0.4467 |
| 4 | **901피처, HistGBM total-life q0.3** | 31,265 | 0.5336 | **0.4596** |
| 5 | envelope 및 상대 RUL 저예측 앙상블 | 18,048 | 0.4797 | 0.4104 |

### 3.1 CV와 LB의 불일치

제출 1~2는 CV가 0.77~0.90으로 높았지만 LB는 0.28~0.31에 그쳤다. 반대로 제출 3~4는 CV는 낮았지만 LB가 0.45 수준까지 상승했다. Train 4개 베어링 기반 CV만으로는 Test 성능을 신뢰할 수 없었다. 원인은 소표본 분산, 모델 과적합, 피처 스케일 차이, Test 분포 특성이 함께 작용한 것으로 해석했다.

### 3.2 예측 스케일의 중요성

평균 예측이 너무 낮으면 LB가 크게 하락했다. 제출 4(평균 31,265초)가 최고 LB 0.4596을 기록한 반면, 더 보수적으로 낮춘 제출 5(평균 18,048초)는 0.4104로 떨어졌다. 과대예측이 더 가혹하므로 무조건 낮게 예측하면 안전하다는 가정은 실제 Test에서 성립하지 않았다. Test 실제 RUL이 높은 영역에 있으면 과소예측 감쇠도 누적되어 점수가 낮아진다.

---

## 4. 최종 제출 방법 (6/8)

예비 제출에서 확인한 두 가지 증거, 즉 예측 스케일 30k 근방이 가장 좋았다는 점과 total-life 타깃이 최고 LB를 기록했다는 점을 반영해, 최종 제출은 전체 피처 기반 HistGBM 총수명 분위수(q0.5) 모델과 floor40 후처리로 확정했다.

### 4.1 전처리와 피처 (약 900개)

- 각 파일의 **중앙 10초** 구간을 사용한다.
- 4채널 진동에서 시간영역(rms, peak, p2p, kurtosis, crest factor 등), 주파수영역(Welch band energy, spectral centroid, spectral entropy), spectral kurtosis, **Hilbert 포락 차수**(BPFO, BPFI, BSF, Cage 차수와 하모닉, 사이드밴드의 peak와 SNR), **MED 기반 충격성** 피처를 추출한다.
- 각 베어링의 **첫 3파일 평균을 자기 baseline**으로 삼은 상대화 피처를 추가한다. 센서 gain, 장착 상태, 절대 진폭 차이를 줄여 OOD 일반화에 유리하다.

### 4.2 모델

- `HistGradientBoostingRegressor`, 손실 `quantile = 0.5`, `random_state = 0`
- 타깃은 총수명 `T_fail = time_sec + RUL_sec`이다. 같은 베어링의 여러 파일을 하나의 수명 intercept 문제로 정렬하므로, RUL이 기울기 −1로 감소하는 물리 제약과 정합한다.
- 예측 변환: `RUL = predicted_total_life − t`

### 4.3 후처리 (floor40)

1. 파일별 예측 총수명 `T_pred`를 계산한다.
2. 같은 Test 베어링의 `T_pred` 분포에서 **40백분위** 값을 `R0`로 채택한다.
3. 제출 RUL은 `max(0, R0 − 29,400)`으로 계산한다.

전역 파라미터(`q=0.5`, `floor40`, `random_state=0`)는 모든 Test에 동일하게 적용한다. Test별 수동 상수는 없다.

### 4.4 최종 제출값

`python scripts/final_submission.py` 실행으로 생성되는 `results/submit/FINAL_submission.xlsx` read-back 기준이다.

| Test | RUL_Score (초) |
| --- | ---: |
| Test1 | 36,470 |
| Test2 | 26,604 |
| Test3 | 27,013 |
| Test4 | 26,222 |
| Test5 | 36,827 |
| Test6 | 42,653 |

평균 예측은 약 32,632초다.

---

## 5. 재현 방법

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 최종 제출 재현 (data/ 아래 raw TDMS 필요)
python scripts/final_submission.py
# 출력: results/submit/FINAL_submission.xlsx
```

예비 제출 1(Conv1Transformer, CSC, Huber, online floor) 계열은 모듈형 파이프라인으로 재현한다.

```bash
python main.py --list          # 프리셋과 레이어별 컴포넌트 목록
python main.py run             # default 프리셋 (val cs 0.7685 ± 0.048)
python main.py run --posthoc offline_floor
```

코드에는 Test별 수동 상수, LB 역산 라벨, 외부 평가 산출물이 없다. 최종 숫자는 train RUL, raw train/test 신호, 고정된 모델 파라미터와 후처리 규칙만으로 재생성된다.

---

## 6. 최종 리더보드

> 최종 결과 발표 후 업데이트.

| 항목 | 값 |
| --- | --- |
| 최종 순위 | TBD |
| 최종 점수 | TBD |

![Final leaderboard](assets/final_leaderboard.png)

---

## 7. 교훈 및 한계

**교훈**

1. **소표본 CV는 모델 선택 기준으로 불충분하다.** 4개 베어링 CV 0.90이 LB에서 0.31로 무너졌다. nested CV로 측정한 하이퍼파라미터 선택 편향 0.17이 실제로 나타났다.
2. **채점식이 비대칭이어도 저예측이 안전하지는 않다.** Test 실제 RUL 분포가 높으면 과소예측 감쇠가 지배한다. 예측 스케일을 리더보드 증거로 보정하는 것이 결정적이었다.
3. **물리 제약 기반 구조가 강건하다.** 총수명 타깃(기울기 −1 정렬)과 자기 baseline 상대화는 CV와 LB 양쪽에서 일관되게 유효했다.
4. **딥러닝은 4-bearing 데이터에서 과적합했다.** Conv1Transformer와 PatchTST 모두 CV 대비 LB가 크게 낮았고, 트리 기반 모델과 물리 후처리가 최종 선택이 되었다.

**한계**

- Train 베어링이 4개뿐이라 Test 베어링별 수명 순위는 강하게 식별되지 않는다.
- Test 첫 50파일은 pre-knee 구간이라 열화 추세 피처가 약하다.
- 추가 원천 정보 없이 특정 점수 이상을 보장할 수 없다.

---

*Author: Sujin Kim, KETI (2026-06)*
