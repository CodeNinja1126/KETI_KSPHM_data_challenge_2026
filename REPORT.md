# KSPHM-KIMM 기계 데이터 챌린지 2026 베어링 RUL 예측 최종 리포트

> **최종 제출 방법**: 물리 기반 진동 피처 약 900개, HistGBM 총수명 분위수(q0.5) 모델, floor40 후처리
> **예비 제출 최고 LB**: **0.4596** (제출 4, HistGBM total-life q0.3)
> **최종 리더보드**: [9절](#9-최종-리더보드) 참조

---

## 1. 챌린지 개요

| 항목 | 내용 |
| --- | --- |
| 주관 | 한국PHM학회, 한국기계연구원 (운영: 아주대학교) |
| 과제 | Test1~Test6 베어링 6개의 잔여수명(RUL, 초) 예측 |
| 입력 | 베어링당 진동 TDMS 파일 (60초 @ 25.6 kHz, 4채널), 파일 간격 600초 |
| Train | Run-to-failure 베어링 4개 (각 89~137 파일, 총수명 약 53k~82k초) |
| Test | 베어링 6개, 각각 첫 50파일만 제공 (마지막 관측 시점 `t = 29,400초`) |
| 채점식 | 베어링별 challenge score 평균. 백분율 오차 기준으로 과대예측은 20%, 과소예측은 50%마다 점수가 절반이 되어 과대예측에 더 가혹하다 |
| 제출 일정 | 예비 제출 6/1~6/5 (Validation Set, 리더보드 공개), 최종 제출 6/8 (xlsx, 코드, 보고서) |

이 문제의 방법론적 난점은 세 가지다.

- Train run-to-failure 베어링이 4개뿐이어서, 어떤 검증 설계를 쓰더라도 추정 분산이 크고 모델 선택이 과적합되기 쉽다.
- Test는 수명 초반 50파일만 제공되므로 대부분 pre-knee 구간이고, 열화 추세에 의존하는 방법은 신호가 약하다.
- 채점식이 비대칭이어서 손실 설계와 예측 스케일 결정 자체가 방법론의 일부가 된다.

따라서 본 리포트는 개별 점수보다, 이 세 난점에 대응하기 위해 설계한 피처 추출, 타깃 정식화, 후처리, 검증 절차를 중심으로 기술한다.

---

## 2. 문제 정식화

### 2.1 총수명 회귀로의 변환

RUL을 직접 회귀하는 대신 총수명을 타깃으로 정식화했다.

- 타깃: `T_fail = t + RUL` (파일 관측 시점 t와 그 시점의 RUL의 합, 즉 베어링의 총수명)
- 예측 변환: `RUL = predicted_total_life − t`

같은 베어링의 모든 파일은 동일한 `T_fail`을 공유하므로, 회귀 문제가 파일 단위 RUL 추정에서 베어링 단위 수명 intercept 추정으로 정렬된다. 이 정식화는 RUL이 시간에 대해 기울기 −1로 감소한다는 물리 제약을 모델 구조 밖에서 강제하는 효과가 있고, 시점별 예측의 분산을 베어링 단위로 모아 안정화할 수 있게 한다.

### 2.2 비대칭 채점식과 손실 설계

채점식은 백분율 오차 기준으로 과대예측(half-life 20%)에 과소예측(half-life 50%)보다 가혹하다. 이를 방법 수준에서 반영하기 위해 두 가지 장치를 두었다.

- 딥러닝 모델에는 비대칭 SmoothL1 loss를 적용해 과대예측 방향의 기울기를 키웠다.
- 트리 모델에는 분위수 손실(quantile loss)을 적용해, 분위수 q를 예측 분포상의 보수성 조절 손잡이로 사용했다.

다만 비대칭 채점식이 곧 저예측이 유리함을 의미하지는 않는다. Test의 실제 RUL 분포가 높은 영역에 있으면 과소예측 감쇠가 누적되어 점수를 지배한다. 그래서 예측 스케일은 손실 설계만으로 정하지 않고 6절의 외부 검증 절차로 보정했다.

---

## 3. 신호 전처리와 피처 추출

### 3.1 전처리

각 60초 파일에서 **중앙 10초**(25~35초) 구간만 사용한다. 모든 train과 test 파일에 동일하게 적용되는 고정 규칙으로, 파일 간 추출 조건을 같게 유지하면서 60초 전체 대비 계산량을 줄인다.

### 3.2 물리 기반 피처 (약 900개)

4채널 진동 신호에서 베어링 열화의 물리적 발현 경로를 따라 피처군을 구성했다.

| 피처군 | 내용 | 의도 |
| --- | --- | --- |
| Time-domain 통계 | rms, peak, p2p, kurtosis, crest factor 등 | 전반적 에너지와 충격성의 증가 |
| Frequency-domain | Welch band energy, spectral centroid, spectral entropy | 에너지의 대역 이동과 스펙트럼 구조 변화 |
| Spectral kurtosis | 대역별 SK | 충격 성분이 집중되는 공진 대역 탐지 |
| Hilbert envelope order 분석 | BPFO, BPFI, BSF, Cage 차수와 하모닉, 사이드밴드의 peak와 SNR | 결함 종류별 특성 주파수의 변조 성분 |
| MED 기반 충격성 | Minimum Entropy Deconvolution 후 충격 지표 | 전달 경로에 묻힌 결함 충격열 복원 |

여기에 cyclostationary 분석(CSC) 계열 피처를 별도로 개발했다. Antoni Fast Spectral Coherence, Spectral Kurtosis, kurtogram으로 결함 변조 신호를 추출하며, 채널 ablation 결과 ch2와 ch3 조합이 최적이었고 ch1은 노이즈로 오히려 성능을 떨어뜨렸다. 1.5~3.5 kHz envelope 대역이 주요 결함 공진 대역으로 확인되었다.

### 3.3 자기 baseline 상대화

각 베어링의 **첫 3파일 평균을 자기 baseline**으로 삼아 모든 피처의 상대화 버전을 추가했다. 센서 gain, 장착 상태, 베어링 개체별 절대 진폭 차이는 열화와 무관한 분산이므로, 이를 소거하면 Train과 Test 사이의 분포 차이(OOD)에 대한 일반화가 개선된다. 이 상대화는 이후 모든 모델 계열에서 일관되게 유효했던 설계다.

### 3.4 계산 가속

피처와 하이퍼파라미터 탐색 공간이 커서 PyTorch 기반 batched 피처 추출(numpy 대비 약 100배)과 batched IRLS Huber 회귀(sklearn 대비 약 1000배)를 구현했고, 49K개 config 그리드 탐색을 약 4분에 수행했다. 탐색 규모를 키우는 대신, 선택 편향은 6절의 nested CV로 별도 정량화했다.

---

## 4. 모델링

세 계열을 같은 검증 틀에서 비교했다.

### 4.1 딥러닝 계열

- **Conv1Transformer**: 16배 downsample한 신호를 Conv1d patch embedding으로 토큰화해 2-layer Transformer encoder에 입력한다. noise augmentation과 비대칭 SmoothL1 loss를 적용했다.
- **PatchTST**: 패치 기반 시계열 Transformer의 4-fold 앙상블.

두 모델 모두 오프라인 CV에서는 강했지만, 4개 베어링 데이터에서 표현력이 과잉이어서 베어링 개체 특성에 과적합하는 경향이 검증 과정에서 드러났다.

### 4.2 선형 스태킹 계열

수명 단계 변수 `t1 = t/t_max` 위에서의 Ridge stacking과 outlier에 강한 Huber 회귀(ε=1.15)를 결합해, 1차 모델의 예측을 보정하는 얕은 스태킹을 구성했다.

### 4.3 오프라인 CV 최고 구성 파이프라인

위 두 계열을 결합해 오프라인 CV에서 최고 성능(val cs 0.8592 ± 0.018, test-time prior blend 포함 시 0.9046)을 기록한 구성은 다음과 같다. 이 파이프라인이 예비 제출 1의 기반이었고, 7.2절의 외부 검증 결과에 따라 최종 제출에는 채택되지 않았다.

```
Input vibration TDMS (25.6 kHz, 4 channels, 60s)
  ↓
  Middle 10s window
  ↓
┌── K1_floor Conv1Transformer (pre-trained, 4-fold) ──→ pred_RUL_sec
│                                                          │
├── numpy CSC features (ch2 + ch3, Nw=512)                 │
│   • CMS (10): Antoni Fast Spectral Coherence             │
│   • SK aggregates (4): Spectral Kurtosis               ──┤
│   • Kurtogram (30): 6 bands × {bp/env kurt, peak amp}    │
│                                                          │
├── GPU CSC features (ch3 only, Nw=384)                    │
│   • CMS (10) + SK (4) = 14 dim                         ──┤
│                                                          │
├── Life-stage feature: t1 = t/t_max ──────────────────────┤
│                                                          ↓
└────────── 103-dim feature vector ─────→ Huber Regressor (ε=1.15, α=0.001)
                                              │
                                              ↓
                                         residual prediction
                                              │
                                  K1_pred + 0.65 × residual
                                              │
                                              ↓
                                  Online floor posthoc (margin=600)
                                              │
                                              ↓
                                     Final RUL prediction
```

### 4.4 트리 기반 분위수 회귀 (최종 선택)

최종 모델은 `HistGradientBoostingRegressor`에 분위수 손실을 적용한 총수명 회귀다.

- 손실 `quantile = 0.5`, 하이퍼파라미터 `max_iter=250`, `learning_rate=0.06`, `max_depth=3`, `min_samples_leaf=8`, `random_state=0`
- 입력은 3절의 전체 피처, 타깃은 `T_fail`
- 분위수 q가 예측 보수성을 직접 제어하므로, 비대칭 채점식 아래에서 스케일 보정과 자연스럽게 결합된다

표현력이 제한된 트리 모델에 물리 제약(총수명 타깃)과 후처리(5절)를 결합하는 쪽이, 표현력이 큰 모델을 소표본에 맞추는 쪽보다 일반화에 유리하다는 것이 모델링 단계의 핵심 판단이었다.

---

## 5. 후처리

후처리는 모두 파일 단위 예측을 베어링 단위 수명 추정으로 집약하는 구조이며, Test별 수동 상수 없이 전역 규칙으로만 동작한다.

### 5.1 Online floor (인과적 R0 추정)

시점 k까지의 누적 예측으로 총수명 `R0`를 median 추정하고 `RUL = max(0, R0 − t)`로 변환한다. 시점 k의 출력이 k 이전 관측만 사용하므로 인과적(causal)이고 미래 정보 누수가 없다. 온라인 배포 상황과 동일한 구조라는 점에서 검증 설계(6절)와도 정합한다.

### 5.2 floor40 (최종 제출 후처리)

1. 파일별 예측 RUL을 600초 하한으로 절단한 뒤(`RUL = max(600, 예측 총수명 − t)`), `T_pred = RUL + t`로 총수명을 재구성한다.
2. 같은 Test 베어링의 `T_pred` 분포에서 **40백분위** 값을 `R0`로 채택한다.
3. 제출 RUL은 `max(0, R0 − 29,400)`으로 계산한다.

베어링당 하나의 `R0`로 집약하므로 파일 단위 노이즈가 소거되고, 40백분위 선택이 분위수 손실과 함께 예측 분포의 보수성을 한 번 더 조절한다. 전역 파라미터(`q=0.5`, `floor40`, `random_state=0`)는 모든 Test에 동일하게 적용된다.

---

## 6. 검증 방법론

소표본에서 모델 선택을 신뢰할 수 있게 만드는 것이 이 챌린지의 실질적 핵심이었고, 검증을 세 층으로 설계했다.

### 6.1 Honest online leave-one-bearing-out CV

4-fold leave-one-bearing-out 분할에서, 검증 베어링에 대해 시점 순서대로 예측을 생성하는 online 프로토콜을 사용했다. 후처리까지 포함한 전체 파이프라인이 미래 정보 없이 평가되므로, 제출 상황과 같은 조건의 점수를 얻는다.

### 6.2 Nested CV에 의한 선택 편향 정량화

하이퍼파라미터 탐색이 CV 점수를 낙관적으로 만들기 때문에, outer fold에서 하이퍼파라미터를 고정(HP-freeze)하는 nested CV로 편향을 측정했다. 결과는 0.7304 ± 0.153으로, naive CV 대비 약 0.17의 선택 편향이 확인되었다. 이 수치는 이후 CV 점수를 해석하는 보정값으로 사용했다.

### 6.3 예비 제출에 의한 외부 검증

예비 제출 5회를 단순한 점수 획득이 아니라, CV로 식별 불가능한 두 가지를 측정하는 실험으로 설계했다.

- **모델 계열 간 일반화 순위**: CV 상위 모델이 실제 Test에서도 상위인지
- **예측 스케일**: Test의 실제 RUL 분포가 어느 영역에 있는지

그 결과 CV와 LB의 순위가 뒤집히는 것(7.2절)과 평균 예측 30k초 근방이 가장 좋다는 것(7.3절)을 확인했고, 최종 방법은 CV가 아니라 이 외부 검증 증거로 선택했다.

---

## 7. 실험 결과

### 7.1 오프라인 CV 단계별 개선

예비 제출 이전, honest online CV 기준으로 방법을 단계적으로 쌓아 올린 결과다. 각 행은 이전 단계 위에 해당 방법을 추가한 결과다.

| # | 추가한 방법 | val cs (4-fold) | Δ |
|---|---|---:|---:|
| 0 | Trivial floor (전부 RUL=0) | 0.2500 | — |
| 1 | RF baseline (4채널 RMS, RPM, Torque) | 0.3977 | +0.148 |
| 2 | Conv1Transformer (K1, noise aug, asymmetric loss) | 0.5845 | +0.187 |
| 3 | Online floor posthoc (인과적 R0 추정) | 0.6257 | +0.041 |
| 4 | Ridge stacking on life-stage `t1 = t/t_max` | 0.7431 | +0.117 |
| 5 | Cyclostationary(CSC) 피처 ch2, ch3 | 0.8285 | +0.088 |
| 6 | Huber regressor (ε=1.15) | 0.8400 | +0.012 |
| 7 | GPU multi-Nw STFT 피처 (Nw=384, ch3, CMS+SK) | 0.8592 | +0.019 |
| 8 | Test-time R0 prior blend (R0=67k, blend_n=9) | **0.9046** | +0.045 |

### 7.2 예비 제출 5회와 CV, LB의 불일치

| 제출 | 주요 방법 | 평균 예측 (초) | CV | 실제 LB |
| --- | --- | ---: | ---: | ---: |
| 1 | Conv1Transformer, CSC, Huber, online floor | 6,560 | 0.7685 | 0.2796 |
| 2 | Conv1T noise, R0=67k prior blend | 10,483 | 0.9046 | 0.3062 |
| 3 | PatchTST 4-fold ensemble | 26,544 | 0.4725 | 0.4467 |
| 4 | **901피처, HistGBM total-life q0.3** | 31,265 | 0.5336 | **0.4596** |
| 5 | envelope 및 상대 RUL 저예측 앙상블 | 18,048 | 0.4797 | 0.4104 |

제출 1~2는 CV가 0.77~0.90으로 높았지만 LB는 0.28~0.31에 그쳤고, 반대로 제출 3~4는 CV가 낮았지만 LB는 0.45 수준이었다. 6.2절에서 정량화한 선택 편향에 더해, 소표본 분산과 Test 분포 특성이 함께 작용한 결과로 해석했다. 모델 계열 기준으로는 딥러닝 계열이 CV 대비 LB에서 크게 하락했고, 트리 기반 총수명 모델이 가장 잘 일반화되었다.

최종 리더보드 결과는 [9절](#9-최종-리더보드)에 정리했다.

### 7.3 예측 스케일

평균 예측이 너무 낮으면 LB가 크게 하락했다. 제출 4(평균 31,265초)가 최고 LB를 기록한 반면, 더 보수적으로 낮춘 제출 5(평균 18,048초)는 0.4104로 떨어졌다. 2.2절의 설계 의도대로, 예측 스케일은 채점식의 비대칭만으로 결정할 수 없고 외부 검증으로 보정해야 함이 확인되었다.

### 7.4 최종 제출 (6/8)

7.2절과 7.3절의 증거(total-life 타깃이 최고 LB, 스케일 30k 근방이 최적)에 따라, 최종 제출은 전체 피처 기반 HistGBM 총수명 분위수(q0.5) 모델과 floor40 후처리로 확정했다. `python scripts/final_submission.py` 실행으로 생성되는 `results/submit/FINAL_submission.xlsx` read-back 기준이다.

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

## 8. 재현 방법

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

## 9. 최종 리더보드

최종 리더보드는 다음과 같다. 합계 점수는 예측정확도에 기법 선정의 창의성(10%)과 알고리즘의 합리성(10%) 정성 평가를 합산해 산정되었다.

![Final leaderboard](assets/final_leaderboard.png)

---

## 10. 결론

소표본 run-to-failure 데이터에서의 RUL 예측 문제에 대해, 물리 기반 피처 추출과 총수명 정식화, 베어링 단위 후처리, 다층 검증으로 구성된 방법론을 제시했다.

1. **총수명 정식화와 베어링 단위 집약이 방법의 중심이다.** RUL의 기울기 −1 물리 제약을 타깃 변환으로 강제하고, 파일 단위 예측을 floor 후처리로 베어링 단위 수명 추정에 집약하는 구조는 CV와 LB 양쪽에서 일관되게 유효했다.
2. **자기 baseline 상대화가 OOD 일반화에 효과적이다.** 첫 3파일 기준 상대화는 센서와 개체 차이를 소거하는 가장 단순한 도메인 정렬이었고, 모든 모델 계열에서 효과가 유지되었다.
3. **소표본에서는 검증 설계가 모델 설계만큼 중요하다.** naive CV는 하이퍼파라미터 선택 편향 약 0.17을 포함했고, 4개 베어링 CV 0.90이 LB 0.31로 무너졌다. nested CV에 의한 편향 정량화와 예비 제출을 이용한 외부 검증이 없었다면 최종 방법 선택이 불가능했다.
4. **비대칭 채점식 아래에서도 예측 스케일은 데이터로 보정해야 한다.** 저예측이 안전하다는 직관은 Test RUL 분포가 높은 영역에서 성립하지 않았고, 분위수 손실과 floor 백분위를 보수성 손잡이로 두고 외부 증거로 스케일을 맞추는 절차가 결정적이었다.
5. **표현력 제한이 소표본에서는 정규화로 작동한다.** 딥러닝 계열은 CV에서 강했지만 일반화에 실패했고, 물리 피처와 트리 모델, 후처리 제약의 결합이 최종적으로 가장 강건했다.

남는 한계는 다음과 같다. Train 베어링이 4개뿐이어서 Test 베어링별 수명 순위의 식별력이 약하고, Test가 pre-knee 구간에 한정되어 열화 추세 정보가 제한적이며, 추가 원천 정보 없이는 도달 가능한 점수의 상한 자체가 데이터에 의해 제약된다. 향후에는 다수 베어링을 포괄하는 공개 run-to-failure 데이터로의 전이 학습과, 수명 분포에 대한 계층 베이즈 모델링이 자연스러운 확장이다.

---

*Author: Sujin Kim, KETI (2026-06)*
