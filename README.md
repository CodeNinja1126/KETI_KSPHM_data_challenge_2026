# KETI KSPHM 데이터 챌린지 2026
[링크](https://grey-sedum-702.notion.site/KSPHM-KIMM-2026-318320632f9e803d9346e2dd76d751c0)

# TDMS Vibration Data Analysis

이 프로젝트는 진동 데이터(`.tdms`) 및 운전 상태 데이터(`.csv`)를 분석하고 시각화하는 파이썬 코드들로 구성되어 있습니다.

## 주요 기능
- **`plot_tdms.ipynb`**: TDMS 형식의 시계열 진동 데이터를 로딩하고, 운전 상태(`Train1_Operation.csv`) 기록과 함께 서브플롯으로 시각화합니다.
- **`fft_3d.ipynb`**: 다수의 TDMS 파일을 순차적으로 읽어들여 Fast Fourier Transform (FFT)를 수행한 후, Plotly를 활용해 브라우저 상에서 인터랙티브하게 조작할 수 있는 **3D Waterfall Plot**으로 시각화합니다. (Frequency: 0~2000Hz 범위 포커스)

## 데이터 구조
프로젝트 루트 경로에 `data/` 폴더를 생성하고 아래와 같은 구조로 데이터를 배치해야 합니다. (데이터 파일들은 용량 및 보안 문제로 Git 저장소에 포함되지 않습니다.)
```text
data/
└── Train/
    ├── Train1_Operation.csv
    └── Train1_Vibration/
        ├── file1.tdms
        ├── file2.tdms
        └── ...
```

## 설치 및 실행 방법
1. 가상 환경 생성 및 활성화:
```bash
python -m venv .venv
source .venv/bin/activate
```
2. 필요 라이브러리 설치:
```bash
pip install -r requirements.txt
```
3. 주피터 환경 실행 및 노트북 열기:
```bash
jupyter notebook
```
