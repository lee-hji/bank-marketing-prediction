# 은행 텔레마케팅 정기예금 가입 예측

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lee-hji/bank-marketing-prediction/blob/main/bank_marketing_prediction.ipynb)

2026-2 기계학습실습 기말 개별 프로젝트입니다. 실습과제와 같은 형식(Tabular 데이터, `train` / `test_x` / `sample_submission`)의 문제를 직접 정의하고 머신러닝으로 해결했습니다.

- **발표 영상**: https://youtu.be/djSqTwnB81Y

---

## 1. 프로젝트 소개

### 풀려는 문제
포르투갈 은행이 전화 마케팅을 할 때, **전화를 걸기 전에** 고객 정보와 당시 경제 지표만 보고 그 고객이 정기예금에 **가입할지(1) 안 할지(0)** 를 예측합니다.
가입할 것으로 예측한 고객에게만 전화하면 상담 인력과 비용을 아낄 수 있습니다.

| 항목 | 내용 |
|---|---|
| 문제 유형 | 이진 분류 (0 = 미가입, 1 = 가입) |
| 평가 지표 | **F1-score** (가입 = 1 기준) |
| 제출 형식 | `sample_submission.csv`의 `target`에 **0 또는 1** |

### F1-score를 사용하는 이유
F1은 **정밀도**(1로 예측한 고객 중 실제 가입자 비율)와 **재현율**(전체 가입자 중 찾아낸 비율)의 조화평균입니다.
1. **클래스 불균형에 속지 않습니다.** 가입자가 11.3%뿐이라 모두 0으로 예측해도 정확도가 88.7%이지만, F1은 0점이 됩니다.
2. **문제의 목적과 맞습니다.** 가입자를 많이 찾으면서(재현율) 가입하지 않을 고객에게 전화를 낭비하지 않아야(정밀도) 하므로, 둘을 함께 평가합니다.
3. **0/1 제출과 맞습니다.** 실습과제처럼 0/1을 제출하고, 맞힌 것과 틀린 것을 세어 계산합니다.

자세한 문제 정의는 [문제정의.md](문제정의.md)에 있습니다.

---

## 2. 데이터

- **출처**: [UCI Machine Learning Repository – Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) (`bank-additional-full.csv`)
- **라이선스**: CC BY 4.0
- **원 논문**: S. Moro, P. Cortez, P. Rita (2014). *A Data-Driven Approach to Predict the Success of Bank Telemarketing.* Decision Support Systems, 62, 22–31.
- **규모**: 41,188행 (중복 12행 제거 후 41,176행), 입력 19개, 타깃 1개
- **출제 시 제거한 컬럼**: 원본의 `duration`(마지막 통화 시간)은 통화가 끝나야 알 수 있는 값이라 "전화를 걸기 전에 예측한다"는 문제 정의와 맞지 않아 출제할 때 제거했습니다.

### 데이터 파일
| 폴더 | 파일 | 행 × 열 | 내용 | 용도 |
|---|---|---|---|---|
| `data/` (문제) | `train.csv` | 32,940 × 20 | 입력 19개 + `target` | 학습 |
| | `test_x.csv` | 8,236 × 19 | 입력 19개, 정답 없음 | 예측 |
| | `sample_submission.csv` | 8,236 × 2 | `index`, `target`(-1로 채워진 제출 양식) | 제출 |
| `answer/` (정답) | `test_y.csv` | 8,236 × 2 | `test_x.csv`의 정답 (`index`, `target`) | **채점 전용** (노트북 마지막 단계에서만 사용) |
| `raw_data/` (원본) | `bank-additional-full.csv` | 41,188 × 21 | UCI 원본 데이터 (구분자 `;`) | 문제 생성용 |
| | `bank-additional-names.txt` | – | UCI 원본 컬럼 설명 | 참고 |

### 컬럼 설명
| 구분 | 컬럼 | 설명 |
|---|---|---|
| 고객 정보 | `age` | 나이 |
| | `job` | 직업 (admin., blue-collar, student, retired 등) |
| | `marital` | 결혼 여부 |
| | `education` | 최종 학력 |
| | `default` | 신용불량 여부 |
| | `housing` | 주택담보대출 여부 |
| | `loan` | 개인대출 여부 |
| 이번 캠페인 연락 정보 | `contact` | 연락 방식 (cellular = 휴대폰, telephone = 유선) |
| | `month` | 마지막으로 연락한 달 |
| | `day_of_week` | 마지막으로 연락한 요일 |
| | `campaign` | 이번 캠페인에서 이 고객에게 연락한 횟수 |
| 이전 캠페인 정보 | `pdays` | 이전 캠페인에서 마지막으로 연락한 뒤 지난 일수 (**999 = 이전 연락 없음**) |
| | `previous` | 이번 캠페인 전에 연락한 횟수 |
| | `poutcome` | 이전 캠페인 결과 (success, failure, nonexistent) |
| 경제 지표 | `emp.var.rate` | 고용 변동률 (분기) |
| | `cons.price.idx` | 소비자 물가지수 (월) |
| | `cons.conf.idx` | 소비자 신뢰지수 (월) |
| | `euribor3m` | 유리보 3개월 금리 (일) |
| | `nr.employed` | 고용자 수 (분기) |
| 타깃 | `target` | 정기예금 가입 여부 (1 = 가입, 0 = 미가입) |

범주형 컬럼의 결측값은 NaN이 아니라 `unknown`이라는 값으로 들어 있습니다.

---

## 3. 폴더 구조

```
.
├── README.md                          # 이 문서
├── 문제정의.md                         # 문제 정의, 평가 지표, 해결 계획
├── make_dataset.py                    # [출제] raw_data → data(문제) + answer(정답)
├── bank_marketing_prediction.ipynb    # [풀이] data → output, 마지막에 answer로 채점
│
├── raw_data/                          # 원본 데이터
│   ├── bank-additional-full.csv
│   └── bank-additional-names.txt
├── data/                              # 문제 (푸는 사람에게 주는 파일)
│   ├── train.csv
│   ├── test_x.csv
│   └── sample_submission.csv
├── answer/                            # 정답 (채점용)
│   └── test_y.csv
└── output/                            # 노트북 실행 결과
    ├── submission.csv                 # 제출 파일 (0 또는 1)
    └── figures/
        ├── 01_rate_by_category.png
        └── 02_feature_importance.png
```

- **출제**: `make_dataset.py`는 이미 실행해서 `data/`와 `answer/` 폴더에 결과가 들어 있으므로 **다시 실행할 필요가 없습니다.**
- **풀이**: 채점 시 실행할 파일은 **`bank_marketing_prediction.ipynb` 하나**입니다.

---

## 4. 실행 방법 (Colab 기준)

### 방법 1. Colab 버튼으로 실행 (권장)
1. 이 문서 맨 위의 **Open in Colab** 버튼을 누릅니다.
   (또는 Colab → `파일` → `노트북 열기` → `GitHub` 탭에 이 저장소 주소를 입력하고 `bank_marketing_prediction.ipynb`를 선택합니다.)
2. 메뉴에서 **`런타임` → `모두 실행`** 을 누릅니다.
3. 첫 번째 코드 셀(`[0] 실행 환경 준비`)이 이 저장소를 Colab에 자동으로 내려받고 그 폴더로 이동합니다.
   **따로 업로드할 파일은 없습니다.**
4. 실행은 약 1~2분 걸리며, 끝나면 `output/` 폴더에 다음 파일이 만들어집니다.
   - `output/submission.csv` : test 8,236명의 가입 예측(0 또는 1)
   - `output/figures/01_rate_by_category.png`, `output/figures/02_feature_importance.png`

### 방법 2. 파일을 직접 업로드해서 실행
GitHub에서 내려받기가 안 되는 경우에 사용합니다.
1. 이 저장소 페이지에서 `Code` → `Download ZIP`으로 내려받아 압축을 풉니다.
2. Colab에서 `bank_marketing_prediction.ipynb`를 엽니다 (`파일` → `노트북 업로드`).
3. Colab 왼쪽의 📁(파일) 패널에서 `data` 폴더와 `answer` 폴더를 만들고, 다음과 같이 파일을 올립니다.
   - `data/` 폴더: `train.csv`, `test_x.csv`, `sample_submission.csv`
   - `answer/` 폴더: `test_y.csv`

   폴더 구조가 `/content/data/train.csv`, `/content/answer/test_y.csv`가 되어야 합니다. `output/` 폴더는 노트북이 자동으로 만듭니다.
4. `런타임` → `모두 실행`을 누릅니다. `data/train.csv`가 이미 있으므로 첫 셀은 내려받기를 건너뜁니다.

### (참고) 로컬에서 실행하기
Colab 대신 자신의 컴퓨터에서 실행하는 방법입니다.

1. **실행 환경 준비**: Python 3.9 이상과 Jupyter가 필요합니다. [Anaconda](https://www.anaconda.com/download)를 설치하면 필요한 라이브러리가 모두 들어 있습니다.
   Anaconda가 아니라면 다음 명령으로 설치합니다.
   ```
   pip install pandas numpy scikit-learn matplotlib jupyter
   ```
2. **저장소 내려받기**: 저장소 페이지에서 `Code` → `Download ZIP`으로 받아 압축을 풀거나, git으로 복사합니다.
   ```
   git clone https://github.com/lee-hji/bank-marketing-prediction.git
   ```
3. **노트북 열기**: Jupyter Notebook이나 VS Code로 저장소 폴더에 있는 `bank_marketing_prediction.ipynb`를 엽니다.
   (저장소 폴더 이름은 git clone이면 `bank-marketing-prediction`, ZIP이면 `bank-marketing-prediction-main`입니다.)

   노트북은 자기 옆에 있는 `data/`, `answer/` 폴더에서 파일을 읽습니다.
   그래서 **노트북 파일을 저장소 폴더 밖으로 옮기지 말고, 내려받은 폴더 구조 그대로 열어야 합니다.**
4. **전체 실행**: `Run All`(모두 실행)을 누릅니다. 첫 셀은 `data/train.csv`가 이미 있으므로 내려받기를 건너뛰고,
   결과는 Colab과 같이 `output/submission.csv`와 `output/figures/`에 저장됩니다.

### 실행 환경
- Python 3.9 이상
- pandas, numpy, scikit-learn, matplotlib
- 로컬 검증 환경: Python 3.13, pandas 2.3.3, scikit-learn 1.7.2

---

## 5. 해결 과정

| 단계 | 내용 |
|---|---|
| [1] 데이터 불러오기 | `train.csv`, `test_x.csv`, `sample_submission.csv` 읽기 |
| [2] 데이터 살펴보기 | 타깃 불균형(가입 11.3%), `unknown` 값과 가입률, `pdays = 999`의 의미 확인 |
| [3] 파생 변수 생성 | `pdays` → `prev_contacted`(이전 연락 여부), `unknown`은 범주로 유지 |
| [4] Validation 생성 | train을 8:2로 층화 분할 |
| [5] Categorical 처리 | `LabelEncoder` |
| [6] Scaling | `StandardScaler` |
| [7] 모델 학습 및 임계값 조정 | Logistic Regression, RandomForest, HistGradientBoosting을 학습하고, 모델마다 Validation F1이 가장 높은 임계값을 찾아 가장 좋은 모델과 임계값 선택 (불균형 대응) |
| [8] 재학습 및 제출 | 전체 train으로 재학습 → 임계값으로 0/1을 정해 제출 |
| [9] 채점 및 분석 | `answer/test_y.csv`로 Test F1·정밀도·재현율 계산, 정확도 비교, 특성 중요도 |

---

## 6. 결과

| 모델 | Validation F1 (임계값 0.5) | Validation F1 (임계값 조정) |
|---|---|---|
| Logistic Regression | 0.3476 | 0.4789 (0.21) |
| **RandomForest** | 0.3759 | **0.5168 (0.29)** |
| HistGradientBoosting | 0.3849 | 0.5160 (0.21) |

| 항목 | 결과 |
|---|---|
| **Test F1 (최종)** | **0.5092** (정밀도 0.4995, 재현율 0.5194) |
| 임계값 0.5로 제출했을 때 | 0.3664 (임계값 조정이 필요한 이유) |
| 재현율 | 전체 가입자의 **51.9%** 를 찾음 |
| 정밀도 | 1로 예측한(전화할) 고객의 **49.9%** 가 실제 가입 (전체 가입률 11.3%의 약 4.4배) |
| 정확도 | 우리 모델 88.72%, 모두 0으로 제출 88.73% (정확도를 지표로 쓰지 않은 이유) |

- 가장 중요한 특성은 경제 지표(`nr.employed`, `emp.var.rate`)와 연락 시기(`month`, `day_of_week`), 연락 방식(`contact`)이었습니다.
  고객이 누구인지보다 **언제, 어떻게 연락하는가**가 가입에 더 큰 영향을 줍니다.
- 수치는 로컬(scikit-learn 1.7.2) 실행 기준이며, Colab의 라이브러리 버전에 따라 소수점 셋째 자리가 조금 다를 수 있습니다.
