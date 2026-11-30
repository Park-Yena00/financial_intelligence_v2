# Data Interface

실제 데이터 파일은 GitHub에 올리지 않고, 팀원끼리 동일한 원본 데이터를 사용합니다.

## 행 기준

- `date = t`: 예측 대상 월
- `asset_id`: 종목 식별자
- `target`: `t`월의 실제 조정수익률
- feature: `t`월을 예측할 때 `t-1`까지 관측 가능한 정보만 사용

예를 들어 `date = 2022-02`인 행의 target은 2022년 2월 조정수익률이고,
feature에는 2022년 1월까지 관측된 정보만 사용할 수 있습니다.

실제 교수님 제공 데이터의 컬럼명이 다르면 `src/data_loader.py`에서 한 번만 맞춰 공통 형식으로 변환합니다.

피처 함수는 공통 형식의 DataFrame을 입력받아 새로운 feature column을 추가한 DataFrame을 반환합니다.

## 데이터 준비
 
- 교수님이 제공한 CSV 18개(`<기간>__<변수>.csv`)는 GitHub에 올리지 않고,
  각자 로컬의 `data/raw/`에 둡니다. 모든 팀원이 **같은 원본**을 사용합니다.
- `data/raw/`에는 교수님이 제공한 원본만 둡니다. 추후 외부에서 수집한 데이터는
  별도 폴더(예: `data/external/`)에 두어 원본과 섞이지 않게 합니다.
- `data/CHECKSUMS.txt`에는 18개 파일의 SHA-256 목록이 있습니다. **개발 단계의 기본 검사는 Warmup·Train 12개만 읽으며 Test 6개는 건너뜁니다.** 최종평가가 허용된 뒤에만 Test 파일을 명시적으로 검사합니다. 엑셀로 열어 저장하는 등 파일을 변형하면 해시가 달라집니다.
- `.gitignore`는 `data/*`를 무시하되 `data/README.md`와 `data/CHECKSUMS.txt`만 예외로 둡니다.
```gitignore
data/*
!data/README.md
!data/CHECKSUMS.txt
outputs/
```
 
- 파일 인코딩은 UTF-8입니다. 종목코드는 항상 문자열로 다룹니다(앞자리 0, 영문 포함 코드 있음).
### 파일 구성
 
파일 이름은 `<기간>__<변수>.csv` 형식이며, 기간 3개와 변수 6개를 조합한 18개입니다.
 
| 기간 | 월 | 용도 |
|---|---|---|
| `warmup_2000` | 2000-01 ~ 2000-12 | lag/rolling feature 계산용 (학습·평가 표본으로 쓰지 않음) |
| `train_2001_2021` | 2001-01 ~ 2021-12 | 모델 학습과 시간순 validation |
| `test_2022_2025` | 2022-01 ~ 2025-12 | 최종평가 전용 |
 
변수: `adjusted_monthly_return`, `raw_month_end_price`, `raw_month_end_shares_outstanding`,
`raw_month_end_market_cap`, `isin`, `company_name`.
 
### 해시 대조 방법

저장소 루트에서 실행합니다. 기본적으로 Warmup·Train 12개가 모두 `OK`여야 합니다. Test 6개는 `SKIP`입니다.

```bash
python verify_checksum.py
```

**최종평가 단계에서 Test 접근이 공식 허용된 경우에만** 다음 명령을 사용합니다.

```bash
python verify_checksum.py --include-test
```

`FAIL`이 나오면 파일 변형·누락·버전 차이 여부를 점검합니다. 검사 과정의 출력만으로 Test 예측 또는 성능 분석을 수행하지 않습니다.

## 외부자료 (팩터 파이프라인 v2)

- `data/external/raw/`: DataGuide 등에서 받은 **원본 그대로** (엑셀에서 가공·재저장하지 않음). 파일별 SHA-256 기록.
- 원본과 함께 `docs/DATA_SPEC_TEMPLATE.csv` 양식의 명세(아이템코드, 단위, 연결/별도, 기간, 종목코드 형식, 공시일 아이템, 상장폐지 포함 여부)를 받는다.
- `data/external/standard/`: 파서가 만든 표준 형식 CSV (`fundamentals.csv`, `daily.csv`, `market_daily.csv`, `macro_monthly.csv`). 형식은 `src/data_loader.py`(옛 src/schema.py 부분), `docs/PIPELINE.md` 참고. 개편 버전은 `python main.py --build-data` 로 만든다.
- 외부자료도 2022-01 이후 정보는 `include_test=False`(기본)에서 로드 직후 제외된다.
