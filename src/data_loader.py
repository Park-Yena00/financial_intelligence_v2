from __future__ import annotations
 
from pathlib import Path
 
import pandas as pd
 
# ---------------------------------------------------------------------------
# 컬럼명 (README 인터페이스와 같은 문자열). 다른 모듈에서는 df["target"]처럼 그대로 쓴다.
# 외부 데이터가 추가되어 컬럼이 늘어나면 그때 schema.py로 분리한다.
# ---------------------------------------------------------------------------
DATE = "date"            # t: 예측 대상 월 ("YYYY-MM" 문자열)
ASSET = "asset_id"       # 종목코드 6자리 문자열 (영문 포함 코드가 있으므로 항상 str)
TARGET = "target"        # t월의 실제 조정수익률 (shift하지 않음)
PERIOD = "period"        # "warmup" | "train" | "test"
RAW_PRICE = "raw_price"      # 교수님 raw_month_end_price (수정하지 않은 값, t월 말)
RAW_SHARES = "raw_shares"    # 교수님 raw_month_end_shares_outstanding
RAW_MCAP = "raw_mcap"        # 교수님 raw_month_end_market_cap
 
PERIOD_WARMUP, PERIOD_TRAIN, PERIOD_TEST = "warmup", "train", "test"
 
DEFAULT_DATA_DIR = "data/raw"      # 저장소 루트에서 실행하는 것을 가정한 기본 위치
 
# 교수님 제공 파일의 변수명 -> 팀 공통 컬럼명 (원본 이름이 다르면 여기서만 고친다)
VARIABLES = {
    "adjusted_monthly_return": TARGET,
    "raw_month_end_price": RAW_PRICE,
    "raw_month_end_shares_outstanding": RAW_SHARES,
    "raw_month_end_market_cap": RAW_MCAP,
}
 
# 파일 접두사. test는 include_test=True일 때만 열어 본다.
LEARN_FILES = ("warmup_2000", "train_2001_2021")
TEST_FILES = ("test_2022_2025",)
# 2026 상반기 추가 평가(교수님 실행, 2026-12-07 결정): 추가 파일 접두사를 환경변수로 받는다(예: "extra_2026").
# include_test=True일 때만 읽는다. 수익률 파일이 없으면 target은 결측(예측만 하는 경우).
EXTRA_ENV = "TEAM08_EXTRA_PREFIXES"


def _extra_prefixes() -> tuple:
    import os
    v = os.environ.get(EXTRA_ENV, "").strip()
    return tuple(x.strip() for x in v.split(",") if x.strip())
TRAIN_START, TEST_START = "2001-01", "2022-01"
 
 
def _read_wide(data_dir: Path, file_prefix: str, variable: str) -> pd.DataFrame:
    """행=월(YYYY-MM), 열=6자리 종목코드(문자열) 표를 읽는다."""
    path = data_dir / f"{file_prefix}__{variable}.csv"
    if not path.exists():
        raise FileNotFoundError(f"데이터 파일이 없습니다: {path}")
    wide = pd.read_csv(path, encoding="utf-8", dtype={"month": str}).set_index("month")
    wide.columns = wide.columns.astype(str)
    return wide.astype("float64")          # 파일마다 int/float이 섞이는 것을 통일
 
 
def _period_label(months: pd.Series) -> pd.Series:
    return pd.Series(pd.NA, index=months.index, dtype="object") \
        .mask(months < TRAIN_START, PERIOD_WARMUP) \
        .mask((months >= TRAIN_START) & (months < TEST_START), PERIOD_TRAIN) \
        .mask(months >= TEST_START, PERIOD_TEST)
 
 
def load_data(path: str = DEFAULT_DATA_DIR, include_test: bool = False) -> pd.DataFrame:
    """원본 월별 데이터를 팀 공통 long 형식 DataFrame으로 반환한다.
 
    README 인터페이스: ``df = load_data(path)`` -> ``feature_df = make_features(df)``
    - 시간 기준: date = t(예측 대상 월), target = t월 실제 조정수익률.
    - feature는 t-1까지의 정보만 쓴다. 이 함수는 어떤 값도 shift하지 않으며,
      raw_* 는 t월 말 값이므로 make_features에서 반드시 종목별로 lag한 뒤 사용한다.
 
    Parameters
    ----------
    path : 교수님 제공 CSV 18개가 들어 있는 '폴더' (기본값 data/raw).
    include_test : False(기본)이면 test 파일은 열지도 않는다. 최종 평가 단계에서만 True.
 
    Returns
    -------
    컬럼: date, asset_id, target, raw_price, raw_shares, raw_mcap, period
    - (월 x 종목) 전체 격자를 유지한다. 상장 전/거래 없음은 NaN으로 두고 행을 지우지 않는다.
      (그래야 groupby('asset_id').shift(1)이 항상 '바로 전달'을 뜻한다.)
    - asset_id, date 순으로 정렬되어 있다.
    - period: 'warmup'(2000, lag/rolling 계산용이며 학습·검증 표본으로 쓰지 않음),
      'train'(2001~2021), 'test'(2022~2025, include_test=True일 때만 존재).
    - target이 NaN인 행(상장 전, 거래 없음 등)도 남아 있다. 학습·평가 표본을 만들 때
      period 필터와 target 결측 제거는 호출하는 쪽(main/model)에서 한다.
    - target은 t월 수정수익률 그대로이며 shift하지 않는다. t-1 처리는 features.py의 책임.
    """
    data_dir = Path(path)
    if data_dir.is_file():
        raise ValueError(
            f"path는 CSV 파일이 아니라 18개 CSV가 들어 있는 '폴더'여야 합니다: {data_dir}"
        )
    if not data_dir.is_dir():
        raise FileNotFoundError(f"데이터 폴더가 없습니다: {data_dir}")
    prefixes = LEARN_FILES + ((TEST_FILES + _extra_prefixes()) if include_test else ())
    extra = set(_extra_prefixes())

    def _read(p, variable):
        if p in extra and variable == "adjusted_monthly_return" and not (data_dir / f"{p}__{variable}.csv").exists():
            base = _read_wide(data_dir, p, "raw_month_end_price")         # 수익률 없음 → target 결측
            return base * float("nan")
        return _read_wide(data_dir, p, variable)

    columns = []
    for variable, name in VARIABLES.items():
        wide = pd.concat([_read(p, variable) for p in prefixes]).copy()
        if wide.index.duplicated().any() or not wide.index.is_monotonic_increasing:
            raise ValueError(f"{variable}: 월이 중복되었거나 정렬되어 있지 않습니다.")
        long = (
            wide.rename_axis(index=DATE, columns=ASSET)
            .reset_index()
            .melt(id_vars=DATE, var_name=ASSET, value_name=name)
            .set_index([DATE, ASSET])[name]
        )
        columns.append(long)
 
    df = pd.concat(columns, axis=1)
    if df.index.has_duplicates:
        raise ValueError("(date, asset_id) 중복이 있습니다.")
 
    df = df.reset_index()
    df[PERIOD] = _period_label(df[DATE])
    df = df.sort_values([ASSET, DATE]).reset_index(drop=True)
    return df[[DATE, ASSET, TARGET, RAW_PRICE, RAW_SHARES, RAW_MCAP, PERIOD]]