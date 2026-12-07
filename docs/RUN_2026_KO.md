# 팀08 2026년 상반기 추가 평가 실행 안내 (교수님 실행용)

> **이 코드는 2026-12-07에 동결했습니다.** 입력(F35), 모델(Ridge alpha 100 + GBRT 기본값), 결측 처리, 배당 규칙은 Validation에서 정한 그대로입니다.
> - Test(2022~2025)·2026 결과를 보고 바꾸지 않습니다.
> - 동결 시점의 코드 해시는 맨 아래 표와 `docs/PIPELINE.md`에 있습니다.

---

## 1. 무엇을 하나

2026년 1~6월 각 달에 대해, KOSPI 종목의 **다음 달 수익률 순위**를 예측합니다.

| 항목 | 내용 |
|---|---|
| 학습 | 2015-07 ~ 2025-12 (수익률이 있는 종목·월) |
| 예측 | 2026-01 ~ 2026-06 각 달. t월 예측은 t−1월 말까지 공개된 정보만 사용 |
| 입력 | 팩터 24개 + 상호작용 항 11개 (월별 순위, 결측은 중립값 0) |
| 모델 | Ridge(alpha 100)와 GBRT(트리 200, 깊이 3, 학습률 0.05, 잎 최소 20)의 월별 순위 1:1 평균 |
| 결측 가드 | 한 달에 입력 묶음 결측률이 90% 이상이면, 그 묶음을 뺀 같은 모델로 그 달을 예측. 발동 내역을 결과에 기록 |

---

## 2. 실행 환경

- Python 3.11 이상 (팀은 3.13에서 검증)
- `pip install -r requirements_2026.txt`
- 메모리 8GB 이상 권장. 소요 시간: 원자료 읽기 20~40분 + 예측 5~10분

---

## 3. 필요한 자료

모든 파일은 **2000-01부터 2026-06까지** 한 파일에 이어져 있어야 하고, 이름과 형식은 팀이 쓴 파일과 같아야 합니다. 2026-07-01 이후 행은 코드가 읽지 않습니다.

**DataGuide 엑셀 (폴더 구조는 자유, 이름이 겹치지 않으면 됨)**

| 파일 | 시트 |
|---|---|
| ClosingPrice, UpperLimit, LowerLimit, CumulativeVolume, SharesOutstanding, MarketCap, CAPMBeta | 종목 수가 가장 많은 시트 |
| NI, EquityAll, AvailableAtN, AvailableAtE | 종목 수가 가장 많은 시트 |
| Netbuying | NetFor, NetIn, NetRe |
| OpenPrice | 첫 시트 |
| highlow | High, Low |
| GPOICF | GP, OI, CF |
| plus | Tassets |
| DividendP | DPS, Dividend |
| sector | KRXDn |
| DailyReturn, KospiReturn, smb, hml, cd | 첫 시트 (**다섯 파일은 같은 폴더**에) |

**거시 CSV 3개**
- 금리(CD91)·유가(WTI)·환율(원/달러) 월말 값
- 파일 이름에 `rate`/`금리`, `wti`/`유가`, `fx`/`환율`이 들어가야 합니다.
- `_cut_2021` 폴더 안의 파일은 읽지 않습니다.

**교수님 월별 CSV (한 폴더)**
- 기존: `warmup_2000__*`, `train_2001_2021__*`, `test_2022_2025__*` (각 4개 변수)
- 2026: 같은 형식의 `<접두사>__raw_month_end_price.csv`, `__raw_month_end_market_cap.csv`, `__raw_month_end_shares_outstanding.csv`
  - 접두사는 자유입니다(예: `extra_2026`).
  - **`__adjusted_monthly_return.csv`(수익률)는 없어도 됩니다.** 있으면 IC까지 계산합니다.

---

## 4. 실행 명령

**PowerShell (Windows)**
```powershell
$env:TEAM08_RAW_DIR = "D:\team08\raw"          # DataGuide 엑셀·거시 CSV 최상위 폴더
$env:TEAM08_PROF_DIR = "D:\team08\professor"   # 교수님 월별 CSV 폴더
$env:TEAM08_EXTRA_PREFIXES = "extra_2026"      # 2026 파일 접두사
$env:TEAM08_WORK_DIR = "D:\team08\work"        # 중간 파일·결과 폴더 (빈 폴더 권장)
$env:TEAM08_DATA_END = "2026-07-01"            # 이 날짜 이상 행은 읽지 않음
python -m src.s4_build ingest
python -m src.s4_build panel
python -m src.test_runner predict --year 2026 --confirm-extra-access
```

**bash (macOS/Linux)**
```bash
export TEAM08_RAW_DIR=/path/raw TEAM08_PROF_DIR=/path/professor TEAM08_EXTRA_PREFIXES=extra_2026 \
       TEAM08_WORK_DIR=/path/work TEAM08_DATA_END=2026-07-01
python -m src.s4_build ingest && python -m src.s4_build panel
python -m src.test_runner predict --year 2026 --confirm-extra-access
```

저장소 최상위 폴더에서 실행합니다.

---

## 5. 결과 (`<TEAM08_WORK_DIR>/predict_2026/`)

| 파일 | 내용 |
|---|---|
| `predictions_2026.csv` | `date`(예측 대상 월), `asset_id`, `prediction`(**클수록 다음 달 수익률 순위가 높을 것으로 예측**, −0.5~0.5), `model_cols`(그 달 쓴 모델: 보통 `F35`, 가드 발동 시 뺀 묶음 표시) |
| `raw_ridge_2026.csv`, `raw_gbrt_2026.csv` | 두 모델의 원 예측 (재계산용) |
| `predict_2026.json` | 예측 월, 건수, **예측 파일 SHA256**, 가드 발동 내역, (수익률이 있으면) 월별 IC와 평균 |
| `missing_2026.csv` | 입력별 월 결측률 |
| `monthly_ic_2026.csv` | 수익률 파일이 있을 때만 생성 |

**IC 계산 방법 (팀 Test와 같음)**
- 그 달 수익률이 있는 종목만 남깁니다.
- Ridge·GBRT 예측을 각각 순위로 바꿔 1:1 평균합니다.
- 실제 수익률과의 Spearman 순위상관을 구하고, 월별 값을 평균합니다.

`predictions_2026.csv`를 그대로 쓰면 수익률 없는 종목까지 포함한 순위라 값이 아주 조금 다를 수 있습니다. 2021년 시험에서 0.18744 vs 0.18723이었습니다.

---

## 6. 동결 전 점검 (2026-12-07, 팀 실행)

| 점검 | 결과 |
|---|---|
| 예측 전용 경로 = Test 경로 (2021년, 수익률 있는 종목) | 두 모델 원 예측 차이 0, IC 0.187230 동일 |
| 수익률 없는 가짜 2026년 1~6월 행 예측 | 6개월, 4,886건 예측 완료, 오류 없음 |
| 경로 설정 변경 후 기존 입력 재계산 | 2000~2021 입력 286,704행 완전히 같음 |
| 추가 접두사 읽기 (합성 자료, 수익률 없음) | 통과 (자동 테스트 123개 전부 통과) |

## 7. 문제가 생기면
- **"…를 하나만 찾아야 합니다"**: `TEAM08_RAW_DIR` 아래에 같은 이름 파일이 둘 이상이거나 없습니다. 중복 파일을 다른 폴더로 옮겨 주세요.
- **"자료 끝 이후 행이 있습니다"**: `TEAM08_DATA_END`가 2026-07-01인지 확인해 주세요.
- 중간 파일은 `TEAM08_WORK_DIR/s4/end_2026-07-01/`에 저장됩니다. 원자료를 바꿨다면 이 폴더를 지우고 다시 실행해 주세요.

## 8. 동결 코드 해시 (커밋 914cb52, SHA256 앞 16자리)

| 파일 | 해시 |
|---|---|
| `src/test_runner.py` | `084a1635b2dfe5bc` |
| `src/s4_build.py` | `3961cb8514e023f4` |
| `src/final_sets.py` | `749e9ffd91b0b43a` |
| `src/data_loader.py` | `a51a3c25abbff145` |
| `src/folds.py` | `64c99d993aadb5d4` |
| `src/factors/dividend.py` | `ef18c0d0b3d4e394` |
| `src/ingest/dataguide_build.py` | `68565efa3ca27f91` |
