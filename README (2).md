# Project 2-1: Naïve Bayes Outlier Detection (Energy Domain)

일별 기상(기온·습도)과 전력 사용량(power)으로 **이상 전력 사용일**을 탐지하는 Naïve Bayes를
외부 ML 라이브러리 없이 직접 구현했습니다. 제출 파일 `bayes.py`는 파이썬 표준 라이브러리만 사용하며,
교수님이 주신 스켈레톤(`report`, `load_raw_data`, `run`, `main`)을 그대로 유지하고
`training()` / `predict()`를 구현했습니다.

## 저장소 구성
| 파일 | 설명 |
|---|---|
| `bayes.py` | **제출 구현** (스켈레톤 + Naïve Bayes + 자동 선택 `--auto`) |
| `training.csv`, `testing.csv` | 데이터셋 (2021년 학습 / 2022년 테스트) |
| `experiment.py` | 피처 세트 비교, 하이퍼파라미터 그래프, 절제 실험 (matplotlib 필요) |
| `results/` | `hyperparameter_tuning.png`, `feature_selection.png`, `results.json` |

## 실행 방법
```bash
python bayes.py -t training.csv -u testing.csv            # 기본 모델
python bayes.py -t training.csv -u testing.csv --auto     # 피처·하이퍼파라미터 자동 선택
python bayes.py -t training.csv -u testing.csv -l DEBUG   # 디버그 로그
pip install matplotlib && python experiment.py -o results # 실험/그래프 재생성
```

## 실행 결과 (testing.csv, 365일 중 이상치 47일)
```
$ python bayes.py -t training.csv -u testing.csv
INFO:root:accuracy: 98.0%
INFO:root:precision: 93.0%
INFO:root:recall: 91.0%

$ python bayes.py -t training.csv -u testing.csv --auto
INFO:root:[auto] forward-selected features: ['heat_power', 'tmin']
INFO:root:[auto] A_weather        CV F1 = 0.793
INFO:root:[auto] B_weather_power  CV F1 = 0.786
INFO:root:[auto] C_engineered     CV F1 = 0.800
INFO:root:[auto] D_interaction    CV F1 = 0.849
INFO:root:[auto] auto_selected    CV F1 = 0.858
INFO:root:[auto] chosen model: auto_selected (CV F1 = 0.858)
INFO:root:accuracy: 98.0%
INFO:root:precision: 95.0%
INFO:root:recall: 89.0%
```
(`report()`의 표기는 스켈레톤대로 소수 둘째 자리 반올림 후 ×100이라 98.1%가 98.0%로 보입니다.)

## 1. 데이터 분석 (training.csv)
- 이상치(label=1)는 40/365일(11%)이며 **전부 6~9월**에만 존재.
- 최고기온 28℃ 이하이거나 전력 200 이하인 날은 이상치가 **한 번도 없음**.
- 즉 이상치 = "**더운 날 + 전력이 높은 날**"의 동시 발생. 전력만 보면 정밀도가 약 0.47에 그침.

## 2. 확률 계산 (Probabilities)
클래스 y∈{0 정상, 1 이상치}, 피처 x=(x₁..x_d)에 대해 Bayes 정리와 조건부 독립 가정으로

**P(y=c | x) ∝ P(y=c) · Π_j P(x_j | y=c)**

필요한 확률은 모두 **학습 데이터에서 최대우도(MLE)로 추정**합니다.

| 필요한 확률 | 추정 방법 |
|---|---|
| 사전확률 P(y=c) | N_c / N |
| 수치형 우도 P(x_j\|y=c) | 정규분포 N(μ_{c,j}, σ²_{c,j}). μ, σ²는 클래스 c 행들의 표본 평균·분산. σ²에 `var_smoothing × 최대 분산`을 더해 σ²→0 방지 |
| 범주형 우도 P(month=v\|y=c) | (count_{c,v} + α) / (N_c + α·K) — Laplace 스무딩 (K=월 개수) |

예측은 곱셈 대신 **로그 확률의 합**으로 계산하고, log-sum-exp로 정규화해 P(이상치\|x)를 얻습니다
(언더플로 방지). P(이상치\|x) ≥ `threshold`이면 1로 판정합니다.

### 실제 학습된 값 (D_interaction 모델, training.csv)
| | 정상 (c=0, N=325) | 이상치 (c=1, N=40) |
|---|---|---|
| 사전확률 P(y=c) | 0.8904 | 0.1096 |
| tmax: 평균 / 표준편차 | 16.53 / 9.78 | 32.28 / 2.08 |
| heat_power: 평균 / 표준편차 | 0.40 / 1.60 | 12.46 / 6.02 |
| P(month=7 \| y) | 0.0356 | 0.4038 |
| P(month=1 \| y) | 0.0950 | 0.0192 |

### 계산 예시 (testing.csv, log 값)
| 행 | 클래스 | log prior | tmax | heat_power | month | 합계 | P(이상치) |
|---|---|---|---|---|---|---|---|
| 2022-08-04 (tmax 32.5, power 282.65, 실제 이상치) | 정상 | −0.116 | −4.532 | −30.933 | −2.987 | −38.568 | **1.0000 → 이상치** |
| | 이상치 | −2.211 | −1.655 | −2.714 | −1.179 | −7.759 | |
| 2022-08-02 (tmax 28.4, power 394.97, 실제 정상) | 정상 | −0.116 | −3.936 | −1.662 | −2.987 | −8.700 | **0.0806 → 정상** |
| | 이상치 | −2.211 | −3.396 | −4.350 | −1.179 | −11.135 | |

두 번째 행은 전력이 매우 높아도 **기온이 높지 않으면 정상**임을 보여줍니다.

## 3. Feature engineering
스켈레톤의 `predict(instance, parameters)`는 행 하나만 받으므로, 다른 날을 참조하는 롤링 통계는 쓰지 않고
**한 행에서 계산 가능한 피처**만 사용했습니다. 4개 세트를 비교했습니다.

| 세트 | 피처 | 선택 이유 |
|---|---|---|
| A_weather | tavg,tmax,tmin,havg,hmax,hmin | 날씨만으로 얼마나 구분되는지 보는 기준선 |
| B_weather_power | A + power | 원본 컬럼 전체 |
| C_engineered | tmax, di, power, trange, month | 불쾌지수(DI, 기온+습도 열 스트레스), 일교차, 월(계절성) 추가 |
| **D_interaction** | tmax, **heat_power**, month | Naïve Bayes는 피처가 독립이라고 가정하므로 "더움 AND 전력 높음"을 표현하지 못함 → 둘의 **상호작용 피처**로 직접 표현 |

`heat_power = max(tmax − heat_base, 0) × power / 100`

### 자동 선택 (가산점: 피처·모델을 자동으로 선택하는 방법)
`bayes.py --auto`는 **학습 데이터만으로** 다음을 자동 수행합니다 (테스트 데이터는 사용하지 않음).
1. 후보 13개 피처에 대해 5-fold 층화 교차검증 F1 기준 **greedy forward feature selection**
2. 각 후보 세트의 `heat_base`, `var_smoothing`, `alpha`, `threshold`를 교차검증으로 **자동 튜닝**
3. A/B/C/D와 자동 선택 세트 중 CV F1이 가장 높은 **모델 선택** (0.01 이내 차이는 노이즈로 보고 피처가 적은 쪽 선택)

## 4. 하이퍼파라미터 튜닝 (`results/hyperparameter_tuning.png`)
| 하이퍼파라미터 | 의미 | 탐색 범위 |
|---|---|---|
| `heat_base` | heat_power의 기준 기온(℃) | 20~32 |
| `var_smoothing` | 분산 하한 비율 | 1e-9 ~ 1 |
| `alpha` | month의 Laplace 스무딩 | 0 ~ 10 |
| `threshold` | 이상치 판정 확률 기준 | 0.1 ~ 0.9 |

네 값을 바꿔 가며 **학습 데이터 5-fold CV F1**을 그래프로 그렸습니다 (피처 세트별 곡선).
- `heat_base`: 28℃에서 뚜렷한 정점(0.849), 양옆은 0.79 이하 → 가장 민감
- `threshold`: 이상치가 11%로 드물어 0.5보다 약간 높은 값에서 유리
- `var_smoothing`, `alpha`: 거의 평탄 (CV 차이 0.01 이하는 노이즈로 보고 기본값 유지)

![tuning](results/hyperparameter_tuning.png)
![selection](results/feature_selection.png)

**모든 선택은 training.csv의 CV로만** 했고, testing.csv는 최종 평가에만 사용했습니다.

## 5. 피처 세트별 테스트 결과
| 세트 | Acc | Precision | Recall | F1 |
|---|---|---|---|---|
| A_weather | 94.0% | 77.8% | 74.5% | 0.761 |
| B_weather_power | 94.8% | 75.9% | 87.2% | 0.812 |
| C_engineered | 96.4% | 90.5% | 80.9% | 0.854 |
| **D_interaction (기본값)** | **98.1%** | **93.5%** | **91.5%** | **0.925** |
| auto_selected (`--auto`) | 98.1% | 95.5% | 89.4% | 0.923 |

절제 실험(D에서 피처 제거, CV F1): `heat_power` 제거 0.849→**0.810**, `month` 제거 →0.839.
성능의 핵심은 상호작용 피처 `heat_power`입니다.

## 6. 한계
- 이상치가 여름에만 존재하는 1년치 데이터로 학습해 다른 계절·지역으로의 일반화는 보장되지 않음.
- `month`는 학습 데이터의 계절 패턴에 의존.
- 학습 365행이라 CV 점수는 ±0.01 정도 흔들릴 수 있음.
- 스켈레톤의 `report()`에서 0으로 나누는 경우(예측/정답에 이상치가 없을 때)만 0%로 처리하도록 방어 코드를 추가함. 그 외 동작은 원본과 동일.

## 7. 역할 분담 (Responsibility)
팀원 1명이 중도 이탈하여 **개인으로 진행**했습니다 (담당 교수님 확인 완료).
- 데이터 분석, 모델 구현, 피처 설계, 튜닝 실험, 자동 선택, 문서화 전체: <이름>
