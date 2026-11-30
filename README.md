# Financial Intelligence Stock Prediction

금융인텔리전스 수업의 월별 주식 수익률 예측 프로젝트입니다.

중간평가에서는 **계획과 코드 스켈레톤**을 보여주는 것이 목적이므로,
복잡한 실행 인프라보다 팀원 간 개발 환경과 함수 인터페이스를 맞추는 데 초점을 둡니다.

## 공통 환경

- Python 3.11
- pandas
- numpy
- scipy
- scikit-learn

설치:

```bash
pip install -r requirements.txt
```

테스트는 표준 라이브러리 unittest로 실행합니다. 저장소 루트에서 실행합니다.

```bash
python -m unittest discover -s tests -t . -v
```

## 과제 기준

- warm-up: 2000년
- train: 2001~2021년
- test: 2022~2025년
- 평가: 목표 월별 종목 단면의 예측값과 실제 조정수익률 간 Spearman IC

## 데이터 준비

데이터 준비 방법(파일 위치, 해시 대조, `.gitignore` 규칙)은 [`data/README.md`](data/README.md)를 참고하세요.

## 시간 기준 합의

팀 내 행 기준은 다음과 같이 통일합니다.

- `date = t`: **예측 대상 월**
- `target`: `t`월의 실제 조정수익률
- feature: 원칙적으로 **`t-1`까지 관측 가능한 정보만 사용**

교수님께 확인한 결과, 예측 시점에 이미 관측된 이전 월의 가격·수익률은 lag feature로 사용할 수 있습니다.

예: **2022-02 수익률 예측 시 2022-01 가격·수익률 사용 가능**

구간 구분은 `period` 컬럼으로 합니다.
 
| period | 기간 | 용도 |
|---|---|---|
| `warmup` | 2000년 | 2001년 초 lag/rolling feature 계산용. **학습·검증·평가 표본으로 쓰지 않음** |
| `train` | 2001~2021년 | 모델 학습과 시간순 validation |
| `test` | 2022~2025년 | 최종평가 전용. 기본 로드에서 제외됨 |


## 최종 중간보고서 확정 Factor 명세

팩터 선정과 경제적 가설은 최종 보고서 부록 A를 기준으로 고정합니다. 이 문서는 **확정 목록과 구현 예정 상태**를 구분하며, 팩터 정의를 새로 변경하지 않습니다.

### 종목 Factor

- 단기반전(REV): 직전 월 조정수익률
- 모멘텀: MOM3 / MOM6 / MOM12-2 / MOM12-6
- 규모: Size
- 가치·수익성: B/M / E/P / ROE
- 유동성·위험: Turnover / 변형 MAX(UpLHR−DownLHR) / CAPM Beta

### 거시 Factor

- CD 91일물 금리 변화 × 종목별 민감도
- USD/KRW 변화 × 종목별 민감도
- WTI 유가 변화 × 종목별 민감도

재무·일별 외부 자료와 공개 시점이 확인되어야 하는 Factor는 입력 원천 확보 및 시점 검증 이후 구현합니다. 뉴스·공시 텍스트의 추가 실험은 데이터 확보 가능성에 따라 결정하며, 사회관계망·실적발표문/콜·정치·정책·전쟁 관련 확장은 이번 확정 Factor 목록에 포함하지 않습니다.

중간평가 단계에서는 factor를 모두 완성하는 것이 아니라, **어떤 factor를 어떤 인터페이스로 구현할지 계획과 코드 틀을 맞추는 것**을 목표로 합니다.

## 모델링 계획

같은 factor를 두 가지 표현으로 만들어 이후 validation에서 비교합니다.

- **Raw factor**: 원래 factor 값에 월별 winsorize를 적용
- **Rank factor**: 원래 factor를 월별 종목 횡단면 기준으로 rank 변환
- 컬럼명은 `f_raw_<factor>`, `f_rank_<factor>` 형식으로 구분

기본 비교 대상은 다음과 같습니다.

1. **Rank Average**: 현재는 rank factor 단순 평균 함수만 구현. 최종 비교에서는 사전 가설 방향을 정렬한 뒤 동일 가중 평균하도록 확장 예정
2. **Raw + Ridge**: winsorize된 raw factor를 Ridge에 입력
3. **Rank + Ridge**: rank factor를 Ridge에 입력

이미 합의된 **3-Fold Expanding Window**를 `2001~2021` Train 내부에 구현할 계획입니다.

| Fold | Train | Validation |
|---|---|---|
| 1 | 2001~2009 | 2010~2013 |
| 2 | 2001~2013 | 2014~2017 |
| 3 | 2001~2017 | 2018~2021 |

각 Fold의 모델·학습 기반 전처리는 해당 Validation 동안 고정합니다. 하이퍼파라미터 선택용 Inner Validation의 적용 여부·기간은 미확정이며, 검증 결과 확인 전에 결정합니다. 공식 성능 비교는 **월별 Spearman IC**를 사용하고, 미정의 월의 처리 방법은 공식 채점 규칙에 따릅니다.
`2022~2025` test 구간은 모델 선택에 사용하지 않고 최종평가에만 사용합니다.

**사전에 정한 비교 후보**는 단일 Factor → Rank Average → Ridge → GBRT / RF / 작은 MLP입니다. Raw/Rank Feature와 Return/Rank Target 비교는 서로 구분하되, Rank Target 정규화 방법·탐색 범위·실험 예산·최종 선택 규칙은 Validation 결과를 보기 전에 합의·기록합니다.

현재(v2) 가설 방향 정렬, Factor/Lag 계산, 3-Fold 분할, 파이프라인 연결, IC 예외처리, 결과 저장이 구현되어 합성 데이터 테스트를 통과했습니다. 외부자료 기반 팩터는 실제 자료로 검증 전이며, 정책 값은 `docs/PIPELINE.md`의 사전 확정 기록 전까지 초안입니다. 실제 데이터 성능은 아직 확인하지 않았습니다.

## 코드 구조 (개편 버전, 2026-11-30)

11-23 파이프라인(`fdi-team08-factor-pipeline_2026-11-23.zip`)을 **첨부 저장소(`financial-intelligence-stock-prediction`)의
구조**로 다시 배치한 버전이다. 함수·클래스 본문은 11-23과 같고, 파일 배치와 import 경로만 바뀌었다.
기존 11-23 zip은 그대로 두었다.

```text
data/
  README.md, CHECKSUMS.txt
  raw/                      교수님 CSV (git 제외)
  external/standard/        표준 형식 CSV (git 제외, main.py --build-data 로 생성)
docs/                       PIPELINE.md(정책 확정 기록) 등 11-23 문서 그대로
src/
  data_loader.py            load_data · 컬럼명·표준 형식 · 정책 값(PipelineConfig) · 외부자료 로드(load_external)
                            · DataGuide/IVOL/거시 원본 -> 표준 형식 변환 · 합성 데이터
                            · 데이터 사용 범위: DATA_END = 2021-12-31, TEST_LOCKED = True
  features.py               make_features · 팩터 24개(기본 16개) · 공시일 기준 결합 · Raw/Rank 표현 · 커버리지 보고
  model.py                  rank_average_score · train_model · predict · 3-Fold/walk-forward 분할 · 학습 Target
  evaluation.py             calculate_monthly_ic · Newey-West · IC 요약·비교
main.py                     실행 진입점 (모델 실행, --build-data 원본 변환)
tests/                      합성 데이터 단위 테스트 + 전 팩터 누수 검사 + 데이터 사용 범위 검사
```

옛 파일 -> 새 파일

| 11-23 | 개편 버전 |
|---|---|
| `src/schema.py`, `src/config.py`, `src/data_loader.py`, `src/ingest/{standard,dataguide,dataguide_build,ivol_build,macro_csv}.py`, `src/synthetic.py`, `ExternalData` | `src/data_loader.py` |
| `src/asof.py`, `src/factors/*`(ExternalData 제외), `src/preprocess.py`, `src/pipeline.py`(feature table), `src/features.py`, `src/reports.py` | `src/features.py` |
| `src/folds.py`, `src/pipeline.py`(Target·분할), `src/model.py` | `src/model.py` |
| `src/evaluation.py` | `src/evaluation.py` |
| `python -m src.ingest.dataguide_build` · `ivol_build` · `macro_csv` | `python main.py --build-data ...` |

한 파일로 합치면서 이름이 겹친 것만 바꿨다: `build` -> `build_dataguide_standard` / `build_ivol_standard` /
`build_macro_standard`, `FILES` -> `STANDARD_FILES` / `DATAGUIDE_FILES` / `IVOL_FILES`.

개편 버전에 넣지 않은 것 (11-23 zip에서 그대로 실행): 연구·보고용 분석 도구
`src/{interaction,final25,screening,procedures,explore,sensitivity,noninferiority,compare,stage2_panel,analysis,audit,verify_ivol_timing,reconcile_ids}.py`,
`src/ingest/macro_fetch.py`(ECOS/FRED API), `experiments/`.

### 데이터 사용 범위 (개편 버전)

- 2021-12-31까지의 자료만 쓴다. DataGuide·IVOL 원본(일별·월별)과 거시 CSV는 **읽은 직후 메모리에서**
  2022-01-01 이후 행을 버린다. 원본 파일은 읽기만 하고 수정하거나 다시 저장하지 않는다.
- 발표일이 2022년 이후인 재무값(2021년 실적의 2022년 발표 등)은 표준 파일에 저장하지 않는다.
- `load_data(include_test=True)`, `load_external(include_test=True)`, `main.py --final` 은 `TEST_LOCKED` 로 거부된다.
  최종평가 단계에서 Test를 열려면 팀 합의 후 `src/data_loader.py` 의 `DATA_END`·`TEST_LOCKED` 를 바꿔야 한다.

### 빠른 실행

```bash
python -m unittest discover -s tests -t . -v
python verify_checksum.py                              # Warmup·Train 12개 해시 (Test는 SKIP)
# 원본 -> 표준 파일 (원본은 읽기만 함)
python main.py --build-data --shared1 <공유용1> --shared2 <공유용2> --ivol-dir <ivol> --macro-dir <월별거시변수csv>
python main.py --demo                                  # 합성 데이터로 전체 흐름
python main.py --experiment wf_1B --models rank_average,ridge,gbrt,rf,mlp --representations raw,rank --target rank
                                                       # 학습 2015-07~(Y-1)-12, 검증 2018·2019·2020·2021년 walk-forward
python main.py --experiment 3fold_from_2015_07 --models ridge --representations rank --target rank
```

외부자료가 없으면 교수님 자료만으로 계산 가능한 가격 팩터(REV, MOM3/6/12-2/12-6, SIZE)만 계산하고,
나머지 팩터는 `건너뜀`으로 표시한다. 표준 형식 파일이 들어오는 순간 같은 명령으로 함께 계산된다.

## 팀 공통 인터페이스

```python
df = load_data(path)
feature_df = make_features(df, external)          # external = load_external(...) (생략 시 가격 팩터만)
rank_score = rank_average_score(X_rank, signs)    # 가설 부호 정렬
model = train_model(X_train, y_train)
pred = predict(model, X)
monthly_ic = calculate_monthly_ic(result_df)
```

### `load_data` 출력 형식
 
한 행은 (월 `t`, 종목) 하나입니다. (월 x 종목) 전체 격자를 유지하며, 상장 전이거나 거래가 없던 칸은
`NaN`으로 두고 행을 지우거나 값을 채우지 않습니다. `groupby("asset_id").shift(1)`이 항상 바로 전달을
뜻하게 하기 위해서입니다. `asset_id`, `date` 순으로 정렬됩니다.
 
| 컬럼 | 설명 |
|---|---|
| `date` | 예측 대상 월 `t` (`"YYYY-MM"` 문자열) |
| `asset_id` | 6자리 종목코드 문자열 |
| `target` | `t`월의 실제 조정수익률 (소수, 0.05 = 5%). shift하지 않음 |
| `raw_price`, `raw_shares`, `raw_mcap` | 교수님이 제공한 **수정하지 않은** `t`월 말 값 (가격, 주식수, 시가총액) |
| `period` | `warmup` / `train` / `test` |
 
- `raw_*`는 입력 데이터 컬럼이고, `f_raw_<factor>`(Raw factor)와는 다른 것입니다.
- `raw_*`와 `target`은 `t`월 값이므로 **그대로 feature로 쓰지 않고**, `make_features`에서 종목별로
  lag(`t-1` 이전)한 뒤 사용합니다. 모델 입력은 `f_`로 시작하는 컬럼만 사용합니다.
- 수익률이 필요한 계산에는 수정하지 않은 `raw_price`가 아니라 조정수익률을 사용합니다.
  size에는 `raw_mcap`을 씁니다.
- 학습·평가 표본은 호출하는 쪽에서 `period == "train"`(최종평가는 `"test"`)로 거르고
  `target`이 `NaN`인 행을 제외해서 만듭니다.
- `include_test=False`(기본)이면 test 파일은 열지 않습니다. 최종평가 이전에는 사용하지 않습니다.


데이터/피처 담당과 모델/평가 담당이 위 인터페이스를 기준으로 독립적으로 구현한 뒤 합치는 것을 목표로 합니다.

**Factor 목록과 기본 3-Fold Validation 기간은 확정**되었으며, 실제 Factor 계산, Winsorize/Rank·결측 정책의 세부값, Inner Validation·하이퍼파라미터 설정 및 최종 모델은 이후 정해진 절차에 따라 구현·확정합니다.

## 제출용 실행 안내

- 원본 18개 CSV와 API 키는 GitHub/제출 ZIP에 포함하지 않습니다. 데이터는 원본을 제공받은 환경에서 `data/raw/`에 배치합니다.
- **실제 Test 원자료(2022~2025)는 최종평가 전 로드하거나 분석하지 않습니다.** `load_data()`는 `include_test=False`가 기본입니다.
- 데이터가 없는 환경에서는 합성 데이터만 사용하는 로더 테스트를 실행할 수 있으며, 실제 데이터 기반 테스트는 조건에 따라 건너뜁니다.
- `python main.py`는 `data/raw/`의 Warmup·Train 원본 CSV로 팩터 계산부터 3-Fold 월별 IC까지 실행합니다. 데이터 없이 흐름만 보려면 `python main.py --demo`.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -t . -v
# Warmup·Train 체크섬만 기본 확인 (실제 원본이 있는 환경)
python verify_checksum.py
# 원본이 준비된 경우에만: 팩터 계산 -> 3-Fold 학습 -> 월별 IC (결과는 outputs/)
python main.py
```

기본 체크섬 검사는 Warmup·Train 12개 파일만 읽습니다. Test 해시 확인은 최종평가 허용 시에만 별도로 명시적 옵션을 사용합니다. 실제 설치 버전과 Python 버전, Git 커밋을 실험 로그로 보존할 예정입니다.


## 2026-11-17 ~ 11-23 추가 도구

연구·보고용 분석 도구(`src.interaction`, `src.final25`, `src.screening` 등)는 개편 버전에 포함하지 않았다.
11-23 zip에서 그대로 실행한다. 규칙·결과 기록: `docs/PIPELINE.md`.
