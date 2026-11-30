"""데이터 로드 (개편 버전: 첨부 저장소 구조의 src/data_loader.py).

README 인터페이스 ``df = load_data(path)`` 를 유지한다. 이 파일 하나가 '원본 -> 파이프라인 입력'을 모두 맡는다.
- 공통 컬럼명·표준 형식(옛 src/schema.py), 정책 값(옛 src/config.py)
- 교수님 CSV 로드(load_data), 외부자료 묶음(ExternalData)과 표준 형식 로드(load_external)
- DataGuide·IVOL·거시 원본 -> 표준 형식 변환(옛 src/ingest/*)
- 테스트·데모용 합성 데이터(옛 src/synthetic.py)

[개편 버전 데이터 사용 범위] 2021-12-31까지만 쓴다.
- DATA_END 이후 행은 원본을 읽은 직후 메모리에서 버린다(read_dataguide_sheet, 거시 CSV 읽기).
  원본 파일은 읽기만 하고 수정·저장하지 않는다.
- TEST_LOCKED=True 이면 load_data/load_external 의 include_test=True 를 거부한다(Test 2022~2025 미개봉).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Callable
import warnings

import numpy as np
import pandas as pd


# ===========================================================================
# 옛 src/schema.py
# ===========================================================================
# 팀 공통 컬럼명과 외부자료 '표준 중간 형식'.
#
# 원천(DataGuide, ECOS, FRED, OpenDART ...)마다 파서가 하는 일은 원본을 아래 표준 형식으로
# 바꾸는 것 하나뿐이다. 팩터 계산 이후 단계는 표준 형식만 본다.
# ---------------------------------------------------------------------------
# 기본 패널 (src/data_loader.py 출력과 같은 이름)
# ---------------------------------------------------------------------------
DATE = "date"            # 예측 대상 월 t ("YYYY-MM")
ASSET = "asset_id"       # 6자리 종목코드 문자열
TARGET = "target"        # t월 실제 조정수익률
PERIOD = "period"        # warmup | train | test
RAW_PRICE, RAW_SHARES, RAW_MCAP = "raw_price", "raw_shares", "raw_mcap"
BASE_COLUMNS = [DATE, ASSET, TARGET, RAW_PRICE, RAW_SHARES, RAW_MCAP, PERIOD]

TEST_START = "2022-01"   # test 격리 경계. 외부자료도 이 날짜 이후 정보는 기본 로드에서 제외

# 컬럼 접두사
BASE_PREFIX = "x_"       # 변환 전 base factor 값 (모델 입력 아님)
RAW_PREFIX = "f_raw_"    # 월별 winsorize 된 Raw factor (모델 입력)
RANK_PREFIX = "f_rank_"  # 월별 횡단면 rank factor (모델 입력)
MISS_PREFIX = "m_"       # 결측 지시변수 (선택)

# ---------------------------------------------------------------------------
# 외부자료 표준 형식
# ---------------------------------------------------------------------------
# 재무 (분기/연간, 종목 x 회계기간 x 항목). value 단위는 '원'으로 통일한다.
FUNDAMENTAL_COLUMNS = {
    "asset_id": "6자리 종목코드 (문자열)",
    "fiscal_year": "회계연도 (int, 결산월 기준 연도)",
    "fiscal_quarter": "회계분기 1~4 (int, 4 = 연간/사업보고서)",
    "period_end": "회계기간 말일 (YYYY-MM-DD)",
    "item": "표준 항목명 (FUNDAMENTAL_ITEMS 참고)",
    "value": "값 (원 단위, float)",
    "is_cumulative": "flow 항목이 연초부터 누적값인지 (bool)",
    "basis": "consolidated | separate | primary(주재무제표: 연결 있으면 연결, 없으면 별도)",
    "available_at": "최초 공시일 (YYYY-MM-DD, 모르면 비움 -> 보수적 대체 규칙 적용)",
    "source": "원천 식별 (예: dataguide:FP50000500)",
}
FUNDAMENTAL_ITEMS = {
    "ni_parent": ("flow", "지배주주 귀속 순이익"),
    "equity_parent": ("stock", "지배주주 자본"),
}

# 종목 일별 자료
DAILY_COLUMNS = {
    "date": "거래일 (YYYY-MM-DD)",
    "asset_id": "6자리 종목코드",
    "ret": "일별 조정수익률 (소수)",
    "volume": "거래량 (주)",
    # 선택 컬럼
    "shares": "(선택) 상장주식수. 없으면 월말 raw_shares 사용",
    "upper_hit": "(선택) 상한가 도달 여부 bool. 없으면 ret과 가격제한폭으로 근사 판정",
    "lower_hit": "(선택) 하한가 도달 여부 bool",
    "raw_ret": "(선택) 수정 전 종가 기준 일별 수익률. 상하한가 근사 판정에 우선 사용",
}
DAILY_REQUIRED = ["date", "asset_id", "ret", "volume"]

# 시장 일별 자료 (Beta 계산)
MARKET_DAILY_COLUMNS = {
    "date": "거래일 (YYYY-MM-DD)",
    "mkt_ret": "KOSPI 일별 수익률 (소수)",
    "rf_annual_pct": "CD 91일물 연율 (%, 예: 3.5)",
}

# 거시 월별 자료 (월말 값)
MACRO_COLUMNS = {
    "date": "월 (YYYY-MM)",
    "cd91": "CD 91일물 금리 (%, 월말)",
    "usdkrw": "원/달러 환율 (월말)",
    "wti": "WTI 현물 (USD/bbl, 월말)",
}


def require_columns(df: pd.DataFrame, columns, name: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: 필수 컬럼 누락 {missing}. 표준 형식은 src/schema.py 참고")


def normalize_asset_id(s: pd.Series) -> pd.Series:
    """'A005930', '5930', 5930 -> '005930'. 영문 포함 코드는 대문자로 유지."""
    uniq = pd.Series(pd.unique(s.astype(str)))          # 고유값에만 정규식 적용 (일별 자료 속도)
    out = uniq.str.strip().str.upper()
    out = out.str.replace(r"^A(?=[0-9A-Z]{6}$)", "", regex=True)
    out = out.str.replace(r"\.0$", "", regex=True)
    out = out.where(~out.str.fullmatch(r"\d{1,6}"), out.str.zfill(6))
    return s.astype(str).map(dict(zip(uniq, out)))


def to_bool(s: pd.Series, default: bool | None = None) -> pd.Series:
    """'TRUE'/'false'/'Y'/'N'/1/0/True -> bool. 해석 불가·결측은 default (None이면 오류).

    pandas의 astype(bool)은 NaN과 문자열 'False'를 True로 바꾸므로 쓰지 않는다.
    """
    m = {"true": True, "t": True, "y": True, "yes": True, "1": True, "1.0": True,
         "false": False, "f": False, "n": False, "no": False, "0": False, "0.0": False}
    key = s.astype(str).str.strip().str.lower()
    out = key.map(m)
    bad = out.isna()
    if bad.any():
        if default is None:
            raise ValueError(f"bool로 해석할 수 없는 값: {sorted(set(s[bad].astype(str)))[:5]}")
        out = out.where(~bad, default)
    return out.astype(bool)


def month_str(d: pd.Series) -> pd.Series:
    """날짜 -> 'YYYY-MM' 문자열."""
    return pd.to_datetime(d).dt.strftime("%Y-%m")


def month_no(m: pd.Series) -> pd.Series:
    """'YYYY-MM' -> 정수 월 번호 (연*12 + 월-1). 월 산술에 사용."""
    m = m.astype(str)
    return m.str[:4].astype(int) * 12 + m.str[5:7].astype(int) - 1


def month_from_no(n) -> pd.Series:
    n = pd.Series(n).astype(int)
    return (n // 12).astype(str) + "-" + (n % 12 + 1).astype(str).str.zfill(2)


# ===========================================================================
# 옛 src/config.py
# ===========================================================================
# 파이프라인 정책 설정.
#
# 1단계 재실행 전(2026-11-12) 아래 값을 docs/PIPELINE.md '사전 확정 기록'에 확정했다(주석 '확정').
# 이후 Validation 결과를 이유로 바꾸지 않는다. Beta 관련 값(beta_*)은 BETA_DG를 그대로 쓰므로 실행에 쓰이지 않는다.
# 2단계 공시 관련 값(disclosure_*)은 아직 초안(DRAFT)이다.
# 실험마다 실제로 쓴 값은 ``PipelineConfig.to_dict()``로 결과 폴더에 저장된다.
@dataclass(frozen=True)
class PipelineConfig:
    # ---- 월별 횡단면 표현 (Raw / Rank) ----
    winsor_lower: float = 0.01            # 확정(11/12): 월별 하위 절단 분위
    winsor_upper: float = 0.99            # 확정(11/12): 월별 상위 절단 분위
    rank_low: float = -0.5                # 확정(11/12): Rank 범위 하한 (중립값 = 범위 중앙)
    rank_high: float = 0.5                # 확정(11/12): Rank 범위 상한
    add_missing_flags: bool = False       # 확정(11/12): m_<factor> 결측 지시변수 생성 여부

    # ---- Fold 내부 결측 대체 (학습 기간에서만 적합) ----
    raw_impute_strategy: str = "median"   # 확정(11/12): Raw 입력 결측 대체 (fold train 통계)
    # Rank 입력 결측은 범위 중앙(중립값)으로 채운다. 학습 통계를 쓰지 않는다.

    # ---- 재무자료 이용 가능 시점 ----
    fallback_lag_days_quarter: int = 45   # 확정(11/12): 공시일 없는 분기·반기 자료의 보수적 지연
    fallback_lag_days_annual: int = 90    # 확정(11/12): 공시일 없는 사업보고서(연간)의 보수적 지연
    month_end_shift: bool = True          # 월말 당일 공개는 포함 여부가 불확실하므로 다음 달로 미룬다
    max_fundamental_age_months: int = 18  # 확정(11/12): 이보다 오래된 재무값은 사용하지 않음(NaN)
    negative_book: str = "nan"            # 확정(11/12): 자본<=0 인 B/M·ROE 처리 ("nan" | "keep")
    fundamental_basis: str = "consolidated_first"  # 확정(11/12, 원천이 주재무제표 basis='primary'이면 그대로 사용): "consolidated_first" | "consolidated" | "separate"

    # ---- 일별 자료 기반 팩터 ----
    beta_window_months: int = 12          # 미사용(BETA_DG 사용): CAPM Beta 추정창(개월, 일별 수익률)
    beta_min_days: int = 120              # 미사용(BETA_DG 사용): Beta 추정 최소 공통 관측일 수
    rf_day_count: int = 365               # 미사용(BETA 직접 계산용, IVOL은 252일): CD 연율(%) -> 일별 무위험수익률 환산 일수
    limit_change_date: str = "2015-06-15"  # 가격제한폭 확대 시행일 (±15% -> ±30%)
    limit_before: float = 0.15
    limit_after: float = 0.30
    limit_tolerance: float = 0.005        # 미사용(상하한가 가격 플래그 사용): 플래그 없이 수익률로 상하한가를 판정할 때의 허용오차
    min_trading_days: int = 10            # 확정(11/12): Turnover·MAX 계산 최소 거래일 수

    # ---- 거시 민감도 ----
    macro_beta_window_months: int = 60    # 확정(11/12): 거시 민감도 추정창(개월, 월별 수익률)
    macro_beta_min_months: int = 36       # 확정(11/12): 거시 민감도 최소 관측 개월 수

    # ---- 2단계 공시 위험 ----
    disclosure_window_months: int = 12            # DRAFT: 최근 N개월 공시 중 가장 위험한 값 (DISC 는 최솟값)
    disclosure_available_from: str = "2015-07"    # DRAFT: 공시 점수 원천이 있는 첫 target 월 (이전은 NaN)

    # ---- 평가 ----
    ic_min_assets: int = 30               # 확정(11/12): 월별 IC를 정의할 최소 유효 종목 수
    newey_west_lags: int = 3              # 확정(11/12): 월별 IC 차이 검정의 Newey-West lag

    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_CONFIG = PipelineConfig()


# ===========================================================================
# 개편 버전 데이터 사용 범위 (2026-11-30)
# ===========================================================================
# 학습·검증에 쓰는 마지막 날짜. DataGuide·IVOL·거시 원본에는 2022~2025년 값도 들어 있으므로
# 원본을 읽은 직후 메모리에서 이 날짜 이후 행을 버린다(원본 파일은 읽기만 하고 수정·저장하지 않는다).
DATA_END = "2021-12-31"
# True 이면 Test(2022~2025) 개봉을 막는다: load_data/load_external 의 include_test=True 를 거부한다.
TEST_LOCKED = True


def check_test_lock(include_test: bool, where: str) -> None:
    """Test 잠금 상태에서 include_test=True 요청을 거부한다."""
    if include_test and TEST_LOCKED:
        raise PermissionError(f"{where}: 개편 버전은 {DATA_END}까지의 자료만 사용합니다. "
                              "Test(2022~2025) 개봉은 TEST_LOCKED 해제(팀 합의 후 코드 수정)가 필요합니다.")


def cut_after_data_end(df: pd.DataFrame) -> pd.DataFrame:
    """날짜 index(DataGuide 원본) 중 DATA_END 이후 행을 버린다."""
    return df[df.index <= pd.Timestamp(DATA_END)]


def cut_month_after_data_end(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    """'YYYY-MM' 열(거시 월별 CSV) 기준으로 DATA_END 이후 월을 버린다."""
    return df[df[col].astype(str) <= DATA_END[:7]].reset_index(drop=True)


# ===========================================================================
# 옛 src/data_loader.py
# ===========================================================================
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
    check_test_lock(include_test, "load_data")
    data_dir = Path(path)
    if data_dir.is_file():
        raise ValueError(
            f"path는 CSV 파일이 아니라 18개 CSV가 들어 있는 '폴더'여야 합니다: {data_dir}"
        )
    if not data_dir.is_dir():
        raise FileNotFoundError(f"데이터 폴더가 없습니다: {data_dir}")
    prefixes = LEARN_FILES + (TEST_FILES if include_test else ())
 
    columns = []
    for variable, name in VARIABLES.items():
        wide = pd.concat([_read_wide(data_dir, p, variable) for p in prefixes]).copy()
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


# ===========================================================================
# 옛 src/factors/registry.py (ExternalData)
# ===========================================================================
# 팩터 레지스트리.
#
# 팩터 하나 = 이름, 가설 부호(부록 A1), 필요한 외부자료, 계산 builder.
# 새 팩터(예: 2단계 공시 위험도)는 builder를 만들고 ``register``만 하면 파이프라인에 들어간다.
#
# builder 규약
# ------------
# ``builder(panel, external, config) -> pd.DataFrame``
# - panel: load_data() 출력 (asset_id, date 정렬, 월 x 종목 전체 격자)
# - 반환: panel과 같은 index, 컬럼은 builder가 담당하는 factor 이름들 (접두사 없이)
# - 행 t의 값은 t-1월 말까지 관측 가능한 정보만으로 계산되어야 한다.
#   (tests/test_leakage.py가 모든 등록 팩터에 대해 이를 검사한다)
@dataclass
class ExternalData:
    """표준 형식으로 변환된 외부자료 묶음. 없는 자료는 None."""
    fundamentals: pd.DataFrame | None = None
    daily: pd.DataFrame | None = None
    market_daily: pd.DataFrame | None = None
    macro: pd.DataFrame | None = None
    extra: dict = field(default_factory=dict)   # 공시 등 추후 원천

    def available(self) -> tuple[str, ...]:
        out = [k for k in ("fundamentals", "daily", "market_daily", "macro")
               if getattr(self, k) is not None]
        out += [k for k, v in self.extra.items() if v is not None and not k.startswith("_")]
        return tuple(out)


# ===========================================================================
# 옛 src/ingest/standard.py
# ===========================================================================
# 표준 형식 외부자료 로드.
#
# 폴더 구조 (기본 data/external/standard/). 파일이 없으면 해당 자료는 None -> 관련 팩터는 건너뜀.
#   fundamentals.csv   src/schema.FUNDAMENTAL_COLUMNS
#   daily.csv          src/schema.DAILY_COLUMNS
#   market_daily.csv   src/schema.MARKET_DAILY_COLUMNS
#   macro_monthly.csv  src/schema.MACRO_COLUMNS
#   beta_monthly.csv   date(YYYY-MM), asset_id, beta  (DataGuide 산출 월말 베타 등 외부 계산 베타)
#   ivol_monthly.csv   date(YYYY-MM = 잔차 월 m), asset_id, ivol, n_obs  (src.ingest.ivol_build, FF3 일별 회귀)
#   disclosure_scores.csv  asset_id, available_at, score_name, value[, rcept_no]  (2단계 공시 위험도)
#
# test 격리: include_test=False(기본)이면 2022-01-01 이후 날짜/공시의 정보는 읽은 직후 버린다.
DEFAULT_EXTERNAL_DIR = "data/external/standard"
STANDARD_FILES = {"fundamentals": "fundamentals.csv", "daily": "daily.csv",
         "market_daily": "market_daily.csv", "macro": "macro_monthly.csv",
         "beta_monthly": "beta_monthly.csv", "ivol_monthly": "ivol_monthly.csv",
         "disclosure": "disclosure_scores.csv"}
CUTOFF = pd.Timestamp(TEST_START + "-01")


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"asset_id": str}, encoding="utf-8")


def cut_test(name: str, df: pd.DataFrame) -> pd.DataFrame:
    if name == "disclosure":
        return df[pd.to_datetime(df["available_at"]) < CUTOFF]
    if name == "fundamentals":
        pe = pd.to_datetime(df["period_end"])
        av = pd.to_datetime(df["available_at"], errors="coerce")
        return df[(pe < CUTOFF) & (av.isna() | (av < CUTOFF))]
    if name in ("macro", "beta_monthly", "ivol_monthly"):
        return df[df["date"].astype(str).str[:7] < TEST_START]
    return df[pd.to_datetime(df["date"]) < CUTOFF]


def validate(name: str, df: pd.DataFrame) -> pd.DataFrame:
    required = {"fundamentals": [c for c in FUNDAMENTAL_COLUMNS if c not in ("is_cumulative", "basis", "source")],
                "daily": DAILY_REQUIRED, "market_daily": list(MARKET_DAILY_COLUMNS),
                "macro": list(MACRO_COLUMNS), "beta_monthly": ["date", "asset_id", "beta"],
                "ivol_monthly": ["date", "asset_id", "ivol"],
                "disclosure": ["asset_id", "available_at", "score_name", "value"]}[name]
    require_columns(df, required, name)
    if "asset_id" in df:
        df = df.assign(asset_id=normalize_asset_id(df["asset_id"]))
    return df


def load_external(path: str = DEFAULT_EXTERNAL_DIR, include_test: bool = False, verbose: bool = True) -> ExternalData:
    check_test_lock(include_test, "load_external")
    folder = Path(path)
    out = {}
    for name, fname in STANDARD_FILES.items():
        p = folder / fname
        if not p.exists():
            out[name] = None
            continue
        df = validate(name, _read(p))
        n0 = len(df)
        if not include_test:
            df = cut_test(name, df)
        if verbose:
            print(f"[external] {name}: {len(df):,}행 (test 격리로 제외 {n0 - len(df):,}행)")
        out[name] = df.reset_index(drop=True)
    extra = {}
    for k in ("beta_monthly", "ivol_monthly", "disclosure"):
        v = out.pop(k, None)
        if v is not None:
            extra[k] = v
    return ExternalData(**out, extra=extra)


def save_standard(df: pd.DataFrame, name: str, path: str = DEFAULT_EXTERNAL_DIR) -> Path:
    """파서 결과를 표준 위치에 저장(검증 후)."""
    df = validate(name, df)
    folder = Path(path)
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / STANDARD_FILES[name]
    df.to_csv(p, index=False, encoding="utf-8")
    return p


# ===========================================================================
# 옛 src/ingest/dataguide.py
# ===========================================================================
# DataGuide 원본 -> 표준 형식.
#
# 지금 구현된 것 (원본 형식과 무관)
# - 값 정리: 콤마·공백·'N/A'·'-' -> float, 엑셀 날짜 시리얼 -> 날짜, 단위 환산(원/천원/백만원/억원)
# - 종목코드 정리: 'A005930' -> '005930'
# - 명세표(docs/DATA_SPEC_TEMPLATE.csv) 로드·검증
# - wide 시트(행=날짜, 열=종목) -> long 변환기: 'Symbol' 같은 라벨 행을 찾아 헤더로 쓰는 파라미터형
#
# 원본 수령 후 할 일 (TODO, 파일을 직접 보고 확정)
# 1. read_dataguide_wide()의 label 값·헤더 위치가 실제 파일과 맞는지 확인 (필요시 인자만 조정)
# 2. to_fundamentals_standard(): 아이템 코드 -> 표준 항목(ni_parent, equity_parent), 회계기간·분기 해석,
#    공시일 아이템(FP50000500) 결합 규칙 확정
# 3. to_daily_standard(): 수정주가 수익률·거래량·상장주식수·상하한가 아이템 매핑 확정
# 4. tests/test_dataguide_parser.py 에 실제 파일 일부를 손검산한 테스트 추가
# 5. src/reports.reconcile()로 경영학우 가공본과 대조
UNIT_SCALE = {"원": 1.0, "천원": 1e3, "백만원": 1e6, "억원": 1e8, "주": 1.0, "천주": 1e3,
              "%": 1.0, "배": 1.0, "": 1.0}
NA_TOKENS = {"", "N/A", "NA", "#N/A", "-", "nan", "NaN", "None"}

SPEC_COLUMNS = ["file", "sheet", "item_code", "item_name", "standard_item", "unit", "basis",
                "frequency", "period_start", "period_end", "is_cumulative", "includes_delisted",
                "adjusted", "disclosure_date_item", "asset_id_format", "extracted_at", "notes"]


def to_number(s: pd.Series) -> pd.Series:
    x = s.astype(str).str.strip().str.replace(",", "", regex=False)
    x = x.where(~x.isin(NA_TOKENS))
    return pd.to_numeric(x, errors="coerce")


def to_date(s: pd.Series) -> pd.Series:
    """'2020-03-31', '20200331', 2020-03-31 00:00:00, 엑셀 시리얼(43921) 모두 처리."""
    num = pd.to_numeric(s, errors="coerce")
    serial = num.between(20000, 80000)
    out = pd.to_datetime(s.where(~serial).astype(str).str.strip(), errors="coerce", format="mixed")
    out[serial] = pd.Timestamp("1899-12-30") + pd.to_timedelta(num[serial], unit="D")
    return out


def scale_unit(values: pd.Series, unit: str) -> pd.Series:
    if unit not in UNIT_SCALE:
        raise ValueError(f"알 수 없는 단위 '{unit}'. UNIT_SCALE에 추가하세요.")
    return values * UNIT_SCALE[unit]


def load_spec(path: str = "docs/DATA_SPEC_TEMPLATE.csv") -> pd.DataFrame:
    spec = pd.read_csv(path, dtype=str, encoding="utf-8").fillna("")
    missing = [c for c in SPEC_COLUMNS if c not in spec.columns]
    if missing:
        raise ValueError(f"명세표 컬럼 누락: {missing}")
    bad_unit = sorted(set(spec["unit"]) - set(UNIT_SCALE))
    if bad_unit:
        raise ValueError(f"명세표 단위 확인 필요: {bad_unit}")
    return spec


def read_dataguide_wide(path: str | Path, sheet=0, symbol_label: str = "Symbol",
                        item_label: str | None = "Item", date_label: str | None = None,
                        max_header_rows: int = 30) -> pd.DataFrame:
    """DataGuide식 wide 시트를 long(date, asset_id, item, value)으로 바꾼다.

    가정(원본 확인 후 검증 필요): 첫 열에 'Symbol' 라벨이 있는 행이 종목코드 행이고,
    'Item' 라벨 행이 아이템 코드 행이며, 그 아래 첫 열이 날짜인 데이터 행이 이어진다.
    """
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        raw = pd.read_excel(path, sheet_name=sheet, header=None, dtype=object)
    else:
        raw = None
        for enc in ("utf-8-sig", "cp949"):
            try:
                raw = pd.read_csv(path, header=None, dtype=object, encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        if raw is None:
            raise ValueError(f"인코딩을 알 수 없습니다: {path}")
    first = raw.iloc[:max_header_rows, 0].astype(str).str.strip()

    def row_of(label):
        hits = first.index[first == label]
        if len(hits) == 0:
            raise ValueError(f"{path.name}: 첫 열에서 '{label}' 행을 찾지 못했습니다. 인자를 조정하세요.")
        return hits[0]

    sym_row = row_of(symbol_label)
    item_row = row_of(item_label) if item_label else None
    data_start = (row_of(date_label) + 1) if date_label else max(sym_row, item_row or 0) + 1
    while data_start < len(raw) and to_date(raw.iloc[[data_start], 0]).isna().iloc[0]:
        data_start += 1                                   # 나머지 메타 행 건너뛰기

    codes = normalize_asset_id(raw.iloc[sym_row, 1:].astype(str))
    items = raw.iloc[item_row, 1:].astype(str).str.strip() if item_row is not None else pd.Series("", index=codes.index)
    body = raw.iloc[data_start:, :]
    dates = to_date(body.iloc[:, 0])
    vals = body.iloc[:, 1:]
    vals.columns = pd.MultiIndex.from_arrays([codes.values, items.values], names=["asset_id", "item"])
    vals.index = dates.values
    vals.index.name = "date"
    long = vals.stack(["asset_id", "item"], future_stack=True).rename("raw_value").reset_index()
    long["value"] = to_number(long["raw_value"])
    long = long.dropna(subset=["date"])
    dup = long.duplicated(["date", "asset_id", "item"])
    if dup.any():
        raise ValueError(f"{path.name}: (date, asset_id, item) 중복 {int(dup.sum())}건")
    return long[["date", "asset_id", "item", "value"]]


def to_fundamentals_standard(long: pd.DataFrame, spec: pd.DataFrame) -> pd.DataFrame:  # pragma: no cover
    """TODO(원본 수령 후): DataGuide 재무 long -> src/schema.FUNDAMENTAL_COLUMNS."""
    raise NotImplementedError("DataGuide 재무 원본과 명세 수령 후 작성 (모듈 docstring의 TODO 2)")


def to_daily_standard(long: pd.DataFrame, spec: pd.DataFrame) -> pd.DataFrame:  # pragma: no cover
    """TODO(원본 수령 후): DataGuide 일별 long -> src/schema.DAILY_COLUMNS."""
    raise NotImplementedError("DataGuide 일별 원본과 명세 수령 후 작성 (모듈 docstring의 TODO 3)")


# ===========================================================================
# 옛 src/ingest/dataguide_build.py
# ===========================================================================
# DataGuide 실제 추출본(2026-11 경영학우 수집본) -> 표준 형식.
#
# 원본 레이아웃 (모든 파일 공통, 확인 완료)
#   1~8행  : Refresh / 달력기준 / 코드 포트폴리오 / 아이템 포트폴리오 / 출력주기 / 비영업일 / 주말포함 / 기간
#   9행    : '코드'        A005930 ...  (A + 6자리)
#   10행   : '코드명'
#   11행   : '유형'        (예: NFS-IFRS(M) 주재무제표, NFS-IFRS(C) 연결, FSP-IFRS(M))
#   12행   : '아이템코드'
#   13행   : '아이템명'
#   14행   : '집계주기'    (일간 / 3=분기 단독 / 결산=연간)
#   15행~  : 첫 열 날짜, 이후 종목별 값
# 여러 시트가 있으면 '코드' 열 수가 가장 많은 시트(전 종목)를 쓴다.
#
# 파일 -> 용도
#   ClosingPrice(=DailyEnd) 일별 종가(원, 수정 전) / UpperLimit·LowerLimit 일별 상·하한가(원, 거래정지일 0)
#   CumulativeVolume 일별 거래량(주) / SharesOutstanding 일별 상장주식수(보통주)
#   MarketCap 월말 시가총액(백만원) / CAPMBeta 월말 52주 로그베타(DataGuide 산출)
#   NI 당기순이익(지배, 천원, 분기 단독, 달력월 -> 그 월이 속한 분기 값)
#   EquityAll 자본총계(지배, 천원, 주재무제표 M000903003, 집계주기 3=분기 말 잔액, 달력월 -> 그 월이 속한 분기 말 값)
#            2026-11-11 재추출본. 있으면 우선 사용한다.
#   Equity   자본총계(지배, 천원, 연결 6000903003, 결산=연간). EquityAll이 없을 때만 사용(11/10 이전 결과 재현용).
#            연결재무제표가 없는 기업은 비어 있어 B/M 69%, ROE 62%만 계산됐다.
#   AvailableAtN / AvailableAtE  위 값의 발표일(YYYYMMDD, 달력월 -> 그 월이 속한 분기의 발표일)
#
# 일별 수정 수익률 (Beta 등 일별 계산용, 교수님 월별 target 과는 별개)
#   거래소 기준가 = (상한가 + 하한가) / 2 로 복원하여, 기준가가 직전 종가와 3% 넘게 다른 날
#   (액면분할·병합·무상증자·유상증자 권리락 등)에는 수익률을 종가/기준가 - 1 로 계산한다.
#   현금배당은 반영하지 않는 '가격' 수익률이다.
LABELS = ("코드", "코드명", "유형", "아이템코드", "아이템명", "집계주기")
EVENT_THRESHOLD = 0.03          # 기준가/직전종가 괴리가 이보다 크면 권리·분할 이벤트로 본다


# ---------------------------------------------------------------------------
# 1. 원본 읽기
# ---------------------------------------------------------------------------
def read_dataguide_sheet(path: str | Path, sheet: str | None = None, numeric: bool = True) -> tuple[dict, pd.DataFrame]:
    """DataGuide 엑셀 1개 -> (메타, wide DataFrame[index=날짜, columns='A'+6자리]).

    numeric=False: 값 변환 없이 원값 유지(ISIN·상장폐지일 같은 식별자 파일용).
    """
    import openpyxl

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        if sheet is None:                      # 종목 수가 가장 많은 시트
            best, best_n = None, -1
            for ws in wb.worksheets:
                for r in ws.iter_rows(min_row=1, max_row=12, values_only=True):
                    if r and r[0] == "코드":
                        n = sum(v is not None for v in r[1:])
                        if n > best_n:
                            best, best_n = ws, n
                        break
            ws = best if best is not None else wb.worksheets[0]
        else:
            ws = wb[sheet]
        meta, body = {}, []
        for r in ws.iter_rows(values_only=True):
            if not body and isinstance(r[0], str):
                meta[r[0]] = r[1:]
                continue
            if r[0] is None:
                continue
            body.append(r)
    finally:
        wb.close()
    if "코드" not in meta:
        raise ValueError(f"{path}: '코드' 행을 찾지 못했습니다 (DataGuide 레이아웃이 아님).")
    codes = [str(c).strip() for c in meta["코드"]]
    keep = [i for i, c in enumerate(codes) if c and c != "None"]
    codes = [codes[i] for i in keep]
    if len(set(codes)) != len(codes):
        raise ValueError(f"{path}: 같은 코드 열이 중복됩니다 (집계주기만 다른 열이 섞인 시트일 수 있음).")
    idx = pd.to_datetime([b[0] for b in body])
    vals = pd.DataFrame([[b[1 + i] for i in keep] for b in body], index=idx, columns=codes)
    if numeric:
        vals = vals.apply(pd.to_numeric, errors="coerce")
    meta = {k: [v for i, v in enumerate(meta[k]) if i in keep] if k in LABELS else meta[k] for k in meta}
    meta["sheet"] = ws.title
    return meta, cut_after_data_end(vals)       # 개편 버전: DATA_END(2021-12-31) 이후 행은 읽은 직후 버린다


def strip_code(cols) -> list[str]:
    return [c[1:] if c.startswith("A") and len(c) == 7 else c for c in cols]


# ---------------------------------------------------------------------------
# 2. 일별: 수정 수익률(proxy), 상·하한가 도달
# ---------------------------------------------------------------------------
def exchange_base_price(upper: pd.DataFrame, lower: pd.DataFrame) -> pd.DataFrame:
    """상·하한가의 중간값 = 거래소 기준가 근사 (거래정지일의 0은 결측 처리)."""
    return (upper.where(upper > 0) + lower.where(lower > 0)) / 2


def adjusted_daily_return(close: pd.DataFrame, upper: pd.DataFrame, lower: pd.DataFrame,
                          threshold: float = EVENT_THRESHOLD, shares: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """일별 수정 수익률과 이벤트(기준가 조정일) 표시.

    r_d = 종가_d / 기준_d - 1, 기준_d = 직전 유효 종가 (이벤트일에는 거래소 기준가).
    """
    prev = close.ffill().shift(1)
    base = exchange_base_price(upper, lower)
    # 기준가가 직전 종가와 다르고, 그날 종가가 상·하한가 범위 안에 있을 때만 기준가를 믿는다
    in_band = (close <= upper.where(upper > 0)) & (close >= lower.where(lower > 0))
    event = ((base / prev - 1).abs() > threshold) & base.notna() & in_band
    ref = prev.where(~event, base)
    if shares is not None:
        # 감자·병합 후 재상장일처럼 상·하한가가 갱신되지 않은 날: 주식수 변화 비율로 보정
        k = (shares / shares.ffill().shift(1)).where(lambda x: x > 0)
        raw = (close / prev).where(lambda x: x > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            lk, lr = np.log(k), np.log(raw)
            split_like = (~event) & (lk.abs() > 0.05) & ((lr + lk).abs() < lr.abs() - 0.5 * lk.abs())
        ref = ref.where(~split_like, prev / k)
        event = event | split_like.fillna(False)
    r = close / ref - 1
    return r.where(close.notna()), event


def limit_hits(close, upper, lower):
    """종가 == 그날 상한가(하한가). 

    '>=' 로 판정하면 안 된다: 감자·병합 후 재상장일처럼 가격제한이 없거나 상·하한가가 갱신되지 않은 날은
    종가가 표시된 상한가를 넘어서도 상한가 도달이 아니다. 상·하한가 0(거래정지)도 판정하지 않는다.
    """
    up = (close == upper.where(upper > 0)) & close.notna()
    down = (close == lower.where(lower > 0)) & close.notna()
    return up, down


# ---------------------------------------------------------------------------
# 3. 월별 패널 (교수님 파일 형식으로 저장 -> load_data() 그대로 사용)
# ---------------------------------------------------------------------------
def monthly_panel(close, ret_d, shares, mcap_m) -> dict[str, pd.DataFrame]:
    month = close.index.to_period("M")
    last_rows = pd.Series(close.index, index=close.index).groupby(month).max()
    price_m = close.loc[last_rows.values]
    shares_m = shares.loc[last_rows.values]
    gross = (1 + ret_d).groupby(month).prod(min_count=1)
    # 월말 종가가 있고 직전 월말 종가도 있어야 월 수익률 정의
    has_prev = price_m.shift(1).notna().values
    ret_m = gross.where(price_m.notna().values & has_prev) - 1
    out_idx = [str(p) for p in last_rows.index]
    mc = mcap_m.copy()
    mc.index = mc.index.to_period("M").astype(str)
    frames = {
        "adjusted_monthly_return": ret_m.set_axis(out_idx),
        "raw_month_end_price": price_m.set_axis(out_idx),
        "raw_month_end_shares_outstanding": shares_m.set_axis(out_idx),
        "raw_month_end_market_cap": (mc * 1e6).reindex(out_idx),       # 백만원 -> 원
    }
    return {k: v.set_axis(strip_code(v.columns), axis=1).rename_axis("month") for k, v in frames.items()}


def write_professor_format(frames: dict, out_dir: str | Path, include_test: bool = False) -> Path:
    """교수님 파일 형식으로 저장 (대조용). Test 구간은 기본적으로 쓰지 않는다."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    spans = {"warmup_2000": ("2000-01", "2000-12"), "train_2001_2021": ("2001-01", "2021-12")}
    if include_test:
        spans["test_2022_2025"] = ("2022-01", "2025-12")
    for prefix, (s, e) in spans.items():
        for var, wide in frames.items():
            wide.loc[s:e].reset_index().to_csv(out / f"{prefix}__{var}.csv", index=False, encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# 4. 재무 (NI 분기 단독, Equity 연간) + 발표일
# ---------------------------------------------------------------------------
def _yyyymmdd(x: pd.DataFrame) -> pd.DataFrame:
    s = x.stack().dropna()
    d = pd.to_datetime(s.astype("int64").astype(str), format="%Y%m%d", errors="coerce")
    return d.unstack()


def _runs(values: pd.Series, avail: pd.Series | None, length: int) -> pd.Series:
    """한 종목의 월별 값 -> 회계기간 번호. 값(또는 발표일)이 바뀌는 곳에서 새 기간이 시작한다.

    DataGuide '달력기준' 월별 출력은 그 달이 속한 회계기간 값을 반복해서 보여 준다.
    결산월이 12월이 아닌 기업(3월·6월 결산 등)은 달력 분기·연도와 기간이 어긋나므로,
    달력으로 자르지 않고 '값이 바뀌는 지점'으로 기간을 나눈다. 같은 값이 length 개월보다 길게
    이어지면(연속 기간 값이 우연히 같은 경우) 끝에서부터 length 개월씩 자른다.
    """
    key = values.astype("float64").fillna(np.inf).astype(str)
    if avail is not None:
        key = key + "|" + avail.astype("float64").fillna(-1).astype(str)
    run = (key != key.shift()).cumsum()
    pos_from_end = run.groupby(run).cumcount(ascending=False)
    return run.astype(str) + "_" + (pos_from_end // length).astype(str)


def _quarter_frame(values: pd.DataFrame, avail: pd.DataFrame, item: str, scale: float,
                   annual: bool, fy_end_month: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """달력월 행 -> (종목, 회계기간) 레코드. 기간은 값·발표일이 바뀌는 지점으로 나눈다(_runs).

    period_end = 기간 마지막 달의 말일, available_at = 그 달 행의 발표일.
    분기 레코드의 회계분기 번호는 종목별 결산월(fy_end_month, 연간 자료에서 추정)로 매긴다.
    """
    length = 12 if annual else 3
    a = avail.reindex(index=values.index, columns=values.columns)
    a_num = a.apply(pd.to_numeric, errors="coerce")
    rows, irregular = [], 0
    month_end = values.index.to_period("M").to_timestamp(how="end").normalize()
    for code in values.columns:
        v = values[code]
        if v.notna().sum() == 0:
            continue
        av = a_num[code]
        # 연간 값(자본)은 발표일 자료가 분기별이라 발표일로 나누면 안 된다 -> 값만으로 기간을 나누고,
        # 발표일은 기간 마지막 달(결산월) 행의 값(= 사업보고서 발표일)을 쓴다.
        seg = _runs(v, None if annual else av, length)
        df = pd.DataFrame({"value": v.values, "avail": av.values, "seg": seg.values, "pe": month_end})
        last = df.groupby("seg", sort=False).tail(1)
        size = df.groupby("seg", sort=False).size().reindex(last["seg"]).values
        last = last.assign(n_months=size)
        last = last[last["value"].notna()]
        last["code"] = code
        rows.append(last)
    rec = pd.concat(rows, ignore_index=True)
    # 데이터 시작(2000-01)·끝에서 잘린 기간은 period_end 가 틀릴 수 있다 -> 기간 길이가 맞는 것만 사용
    first_month = values.index.min().to_period("M")
    starts_at_data_begin = (rec["pe"].dt.to_period("M") - first_month).apply(lambda x: x.n) + 1 == rec["n_months"]
    truncated = (rec["n_months"] < length) & starts_at_data_begin
    rec = rec[~truncated]
    pe_month = rec["pe"].dt.month
    if annual:
        rec["fiscal_quarter"] = 4
        rec["fiscal_year"] = rec["pe"].dt.year
    else:
        # 결산월을 모르는 종목(연간 자본 자료 없음): 분기 말 달의 위상(월 % 3)으로 추정해 분기 번호가 연속되게 한다
        phase = rec.groupby("code")["pe"].agg(lambda x: int((x.dt.month % 3).mode().iloc[0]))
        guess = phase.map({0: 12, 1: 10, 2: 11})
        fy_end = rec["code"].map(fy_end_month or {}).fillna(rec["code"].map(guess)).fillna(12).astype(int)
        k = (pe_month - fy_end) % 12
        irregular = int((k % 3 != 0).sum())
        rec = rec[k % 3 == 0]
        k = k[k % 3 == 0]
        rec["fiscal_quarter"] = np.where(k == 0, 4, k // 3)
        # 회계연도 = 그 분기가 속한 결산월의 연도
        months_to_fy_end = (12 - k) % 12
        rec["fiscal_year"] = (rec["pe"].dt.year * 12 + rec["pe"].dt.month - 1 + months_to_fy_end) // 12
    d = pd.to_datetime(rec["avail"].dropna().astype("int64").astype(str), format="%Y%m%d", errors="coerce")
    rec["available_at"] = d.reindex(rec.index).dt.strftime("%Y-%m-%d")
    rec["period_end"] = rec["pe"].dt.strftime("%Y-%m-%d")
    rec["asset_id"] = strip_code(rec["code"].tolist())
    rec["item"] = item
    rec["value"] = rec["value"] * scale
    rec["is_cumulative"] = annual          # 연간 값은 그 자체로 누적(=연간), 분기 NI는 단독
    rec["basis"] = "consolidated"
    rec["source"] = f"dataguide:{item}"
    stats = {"records": int(len(rec)), "irregular_period_end": irregular,
             "truncated_at_data_start": int(truncated.sum()),
             "available_missing": float(rec["available_at"].isna().mean())}
    cols = ["asset_id", "fiscal_year", "fiscal_quarter", "period_end", "item", "value",
            "is_cumulative", "basis", "available_at", "source"]
    return rec[cols].reset_index(drop=True), stats


def fiscal_year_end_months(equity: pd.DataFrame) -> dict:
    """연간 자본 값이 바뀌기 직전 달 = 결산월. 종목별 최빈값."""
    out = {}
    for code in equity.columns:
        v = equity[code].dropna()
        if len(v) < 13:
            continue
        chg = v.index[1:][v.values[1:] != v.values[:-1]]
        if len(chg) == 0:
            continue
        months = pd.Series([(d - pd.offsets.MonthEnd(1)).month for d in chg])
        out[code] = int(months.mode().iloc[0])
    return out


def fiscal_year_end_from_lag(values: pd.DataFrame, avail: pd.DataFrame, min_margin_days: float = 10.0) -> dict:
    """분기 자료의 '회계기간 말 -> 발표일' 간격으로 결산월을 추정한다.

    법정 제출 기한이 사업보고서(연간) 90일, 분기·반기보고서 45일이므로, 종목별로 분기 말 달(월)마다
    간격 중앙값을 구해 가장 긴 달을 결산월로 본다. 1위와 2위 차이가 min_margin_days 미만이면 추정하지 않는다
    (호출 측에서 12월로 간주). 결산월을 바꾼 기업(예: 2013년 3월 -> 12월)은 기간 전체의 대표값 하나만 나온다.
    """
    rec, _ = _quarter_frame(values, avail, "_fy", 1.0, annual=False)
    back = dict(zip(strip_code(list(values.columns)), values.columns))     # asset_id -> 원래 열 이름
    rec["asset_id"] = rec["asset_id"].map(back)
    pe = pd.to_datetime(rec["period_end"])
    lag = (pd.to_datetime(rec["available_at"]) - pe).dt.days
    d = pd.DataFrame({"code": rec["asset_id"], "m": pe.dt.month, "lag": lag})
    d = d[(d["lag"] > 0) & (d["lag"] < 200)]
    med = d.groupby(["code", "m"])["lag"].median().unstack()
    out = {}
    for code, r in med.iterrows():
        r = r.dropna().sort_values(ascending=False)
        if len(r) >= 2 and r.iloc[0] - r.iloc[1] >= min_margin_days:
            out[code] = int(r.index[0])
    return out


def fundamentals_standard(ni, avail_n, equity, avail_e, equity_annual: bool = True) -> tuple[pd.DataFrame, dict]:
    """equity_annual=True: 결산 자본(Equity, 연결). False: 분기 자본(EquityAll, 주재무제표)."""
    if equity_annual:
        fy = fiscal_year_end_months(equity)
        fy_source = "equity_value_change"
    else:
        fy = fiscal_year_end_from_lag(equity, avail_e)
        fy_source = "report_lag(AvailableAtE)"
    n, sn = _quarter_frame(ni, avail_n, "ni_parent", 1e3, annual=False, fy_end_month=fy)
    e, se = _quarter_frame(equity, avail_e, "equity_parent", 1e3, annual=equity_annual, fy_end_month=fy)
    e["is_cumulative"] = True            # 잔액(stock)이라 누적 여부와 무관. 연간·분기 모두 그 시점 값
    basis = "consolidated" if equity_annual else "primary"
    n["basis"] = "primary"               # NI는 주재무제표(M000908004)
    e["basis"] = basis
    stats = {"ni_parent": sn, "equity_parent": se, "equity_periodicity": "annual" if equity_annual else "quarterly",
             "fiscal_year_end_source": fy_source,
             "fiscal_year_end_month_counts": pd.Series(fy).value_counts().sort_index().to_dict()}
    return pd.concat([n, e], ignore_index=True), stats


# ---------------------------------------------------------------------------
# 5. 전체 빌드
# ---------------------------------------------------------------------------
DATAGUIDE_FILES = {"close": "ClosingPrice", "upper": "UpperLimit", "lower": "LowerLimit", "volume": "CumulativeVolume",
         "shares": "SharesOutstanding", "mcap": "MarketCap", "beta": "CAPMBeta", "ni": "NI",
         "equity": ("EquityAll", "Equity"), "avail_n": "AvailableAtN", "avail_e": "AvailableAtE"}
# 값이 튜플이면 앞쪽 파일을 우선 사용한다 (EquityAll = 주재무제표 분기 자본, 2026-11-11 재추출본)


def load_all(src_dirs, cache_dir: str | Path | None = None, verbose: bool = True) -> dict[str, pd.DataFrame]:
    """원본 엑셀들을 읽는다 (cache_dir 가 있으면 pickle 캐시 사용)."""
    cache = Path(cache_dir) if cache_dir else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    out, hashes, metas = {}, {}, {}
    for key, stems in DATAGUIDE_FILES.items():
        stems = stems if isinstance(stems, tuple) else (stems,)
        path = next((Path(d) / f"{st}.xlsx" for st in stems for d in src_dirs if (Path(d) / f"{st}.xlsx").exists()), None)
        if path is None:
            raise FileNotFoundError(f"{' 또는 '.join(s + '.xlsx' for s in stems)} 를 {src_dirs} 에서 찾지 못했습니다.")
        stem = path.stem
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hashes[stem] = digest
        cp = cache / f"{stem}.pkl" if cache else None
        hp = cache / f"{stem}.sha256" if cache else None
        mp = cache / f"{stem}.meta.json" if cache else None
        # 캐시는 원본 해시가 같을 때만 쓴다 (원본을 새로 받았는데 옛 캐시를 읽는 사고 방지)
        if cp is not None and cp.exists() and hp.exists() and mp.exists() and hp.read_text().strip() == digest:
            out[key] = pd.read_pickle(cp)
            metas[key] = json.loads(mp.read_text())
            continue
        meta, v = read_dataguide_sheet(path)
        m = {"file": path.name, "아이템코드": str(meta["아이템코드"][0]), "아이템명": str(meta["아이템명"][0]),
             "집계주기": sorted({str(x) for x in meta["집계주기"]}), "유형": sorted({str(x) for x in meta.get("유형", [])})}
        if verbose:
            print(f"[dataguide] {stem}: {v.shape}, 시트 {meta['sheet']}, 아이템 {m['아이템명']}, 집계주기 {m['집계주기']}")
        if cp is not None:
            v.to_pickle(cp)
            hp.write_text(digest)
            mp.write_text(json.dumps(m, ensure_ascii=False))
        out[key] = v
        metas[key] = m
    codes = out["close"].columns
    for k, v in out.items():
        if not v.columns.equals(codes):
            extra = sorted(set(v.columns) - set(codes))
            if extra:
                warnings.warn(f"{DATAGUIDE_FILES[k]}: 종가 파일에 없는 코드 {len(extra)}개는 버립니다 (예: {extra[:5]})")
            out[k] = v.reindex(columns=codes)
    out["_source_sha256"] = hashes
    out["_meta"] = metas
    return out


def build_dataguide_standard(src_dirs, out_root: str | Path = "data", cache_dir: str | Path | None = "data/external/cache",
          verbose: bool = True) -> dict:
    """원본 -> data/external/standard/*.csv (+ 교수님 자료 대조용 월별 패널 data/external/dataguide_monthly/)."""

    d = load_all(src_dirs, cache_dir, verbose)
    source_hashes = d.pop("_source_sha256")
    metas = d.pop("_meta")
    out_root = Path(out_root)
    ret_d, event = adjusted_daily_return(d["close"], d["upper"], d["lower"], shares=d["shares"])
    up, down = limit_hits(d["close"], d["upper"], d["lower"])
    report = {"source_sha256": source_hashes, "source_items": metas,
              "n_assets": int(d["close"].shape[1]), "n_days": int(d["close"].shape[0]),
              "event_days": int(event.sum().sum())}

    frames = monthly_panel(d["close"], ret_d, d["shares"], d["mcap"])
    write_professor_format(frames, out_root / "external" / "dataguide_monthly")   # 대조용 (target 아님)

    # 일별 표준 형식 (종가가 있는 날만)
    mask = d["close"].notna()
    long = pd.DataFrame({
        "ret": ret_d.where(mask).stack(future_stack=True),
        "volume": d["volume"].where(mask).stack(future_stack=True),
        "shares": d["shares"].where(mask).stack(future_stack=True),
        "upper_hit": up.where(mask).stack(future_stack=True),
        "lower_hit": down.where(mask).stack(future_stack=True),
    })
    long = long[mask.stack(future_stack=True).values].reset_index()
    long.columns = ["date", "code", "ret", "volume", "shares", "upper_hit", "lower_hit"]
    long["asset_id"] = strip_code(long["code"].tolist())
    long["date"] = long["date"].dt.strftime("%Y-%m-%d")
    std = out_root / "external" / "standard"
    save_standard(long[["date", "asset_id", "ret", "volume", "shares", "upper_hit", "lower_hit"]], "daily", std)

    eq_cycle = metas["equity"]["집계주기"]
    if eq_cycle == ["결산"]:
        equity_annual = True
    elif eq_cycle == ["3"]:
        equity_annual = False
    else:
        raise ValueError(f"자본 파일 집계주기를 해석할 수 없습니다: {eq_cycle} (결산 또는 3=분기만 지원)")
    fund, fstats = fundamentals_standard(d["ni"], d["avail_n"], d["equity"], d["avail_e"], equity_annual=equity_annual)
    # 개편 버전: 발표일이 DATA_END 이후인 재무값(예: 2021년 4분기 실적의 2022년 발표)은 저장하지 않는다.
    # (load_external 의 Test 격리도 같은 행을 버리므로 모델 입력은 같다. 저장 파일에도 2022년 정보를 남기지 않기 위함)
    av = pd.to_datetime(fund["available_at"], errors="coerce")
    report_cut = int((av > pd.Timestamp(DATA_END)).sum())
    fund = fund[av.isna() | (av <= pd.Timestamp(DATA_END))].reset_index(drop=True)
    fstats["dropped_available_after_data_end"] = report_cut
    save_standard(fund, "fundamentals", std)

    beta = d["beta"].copy()
    beta.index = beta.index.to_period("M").astype(str)
    bl = beta.stack().dropna().rename("beta").reset_index()
    bl.columns = ["date", "code", "beta"]
    bl["asset_id"] = strip_code(bl["code"].tolist())
    save_standard(bl[["date", "asset_id", "beta"]], "beta_monthly", std)

    report.update({"daily_rows": len(long), "fundamentals": fstats, "beta_rows": len(bl)})
    (std / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    if verbose:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


# ===========================================================================
# 옛 src/ingest/ivol_build.py
# ===========================================================================
# IVOL(고유변동성) 원천 자료 -> data/external/standard/ivol_monthly.csv
#
# 경영 팀 제공 자료(2026-11-11, 폴더 'ivol')와 'IVOL 논문 기반 회귀식' 문서의 계산 기준을 따른다.
#
# 입력 (DataGuide 원본 엑셀, 일별 2000-01-04 ~ 2025-12-30)
# - DailyReturn.xlsx : 종목별 일별 수정주가수익률(%)       S41000170F
# - KospiReturn.xlsx : KOSPI 일별 수익률(%)                 I.001
# - smb.xlsx, hml.xlsx: DataGuide 2x3 SMB·HML 일별 수익률(%) 3FM.2B3.SMB / HML
# - cd.xlsx          : 무위험수익률, CD 91일물 유통수익률(연 %) E11.02.003.005 '시장금리:CD유통수익률(91)(%)'
#                      (2026-11-12 교체. 회귀식 문서 기준과 일치. 아이템명에 'CD'가 없으면 중단)
#   참고: cd_CP91_기존.xlsx = 11/11~11/12 결과에 쓴 CP(91일) E11.02.003.017. 재현·비교용으로 보관
#         (python -m src.ingest.ivol_build <ivol 폴더> --volume <공유용1> --rf-file cd_CP91_기존.xlsx --allow-non-cd --out <다른 폴더>)
# - (선택) CumulativeVolume.xlsx(공유용1): 거래량 0인 날(거래정지)을 회귀에서 제외하는 데 사용
#
# 계산 (월 m, 종목 i)
#   R_i,d − Rf,d = α + β_M (R_M,d − Rf,d) + β_S SMB_d + β_H HML_d + ε_i,d    (OLS, 상수항 포함)
#   IVOL_i,m = 잔차 ε의 표본표준편차(ddof=1),  관측일 수 N_m < 15 이면 결측
#   % -> 소수(/100),  Rf,d = (금리/100)/252
#   월 m 값은 파이프라인에서 다음 달 t = m+1 행에 붙는다(src/factors/ivol.py).
#
# 거래정지일 처리 — 확정 규칙(2026-11-12, 경영 팀 합의):
#   회귀식 문서의 '해당 월의 일별 거래일'은 '그 종목이 실제로 거래된 날(거래량 > 0)'로 해석한다.
#   DataGuide 수정주가수익률은 거래량 0인 날에도 0%로 채워져 있어(11/11 확인, 약 7.2만 셀) 이 날을 넣으면
#   잔차가 인위적으로 작아진다. 따라서 거래량 0인 날은 그 종목 회귀에서만 제외하고(요인 자료·다른 날은 그대로),
#   제외 후 유효 거래일이 15일 미만이면 결측으로 둔다. 파이프라인의 Beta·MAX·Turnover '유효 거래일'
#   (수익률 관측 + 거래량 > 0, src/factors/daily.py) 원칙과 같다.
#   exclude_nontrading=False(--keep-nontrading)는 경영 팀 원 코드(calculate.py) 재현·비교용이며 확정 규칙이 아니다.
#
# 실행: python -m src.ingest.ivol_build <ivol 폴더> [--volume <공유용1 폴더>]
MIN_OBS = 15
DAYS_PER_YEAR = 252
IVOL_FILES = {"ret": "DailyReturn", "mkt": "KospiReturn", "smb": "smb", "hml": "hml", "rf": "cd"}
RF_FILE = "cd.xlsx"
RF_REQUIRED = "CD"   # 무위험수익률 아이템명에 반드시 포함 (2026-11-12 결정: CD 91일물)


def check_rf_item(item_name: str, allow_non_cd: bool = False) -> None:
    """무위험수익률 아이템이 CD인지 확인한다. CP 등 다른 금리가 들어오면 조용히 쓰이지 않도록 중단."""
    if RF_REQUIRED not in item_name and not allow_non_cd:
        raise ValueError(f"무위험수익률 아이템이 CD가 아닙니다: '{item_name}'. 확정 기준은 CD 91일물입니다. "
                         "비교·재현용이면 --allow-non-cd 를 쓰고 --out 을 표준 폴더가 아닌 곳으로 지정하세요.")


def _series(path) -> tuple[pd.Series, dict]:
    meta, df = read_dataguide_sheet(path)
    if df.shape[1] != 1:
        raise ValueError(f"{path}: 단일 시계열이어야 합니다 (열 {df.shape[1]}개).")
    return df.iloc[:, 0], {"코드": str(meta["코드"][0]), "아이템코드": str(meta["아이템코드"][0]),
                           "아이템명": str(meta["아이템명"][0])}


def monthly_ivol(ret_pct: pd.DataFrame, mkt_pct: pd.Series, smb_pct: pd.Series, hml_pct: pd.Series,
                 rf_annual_pct: pd.Series, traded: pd.DataFrame | None = None,
                 min_obs: int = MIN_OBS) -> pd.DataFrame:
    """일별 wide(%) -> long DataFrame[month(YYYY-MM), code, ivol, n_obs, ...].

    traded: 같은 모양의 bool(거래량 > 0). 주어지면 False인 날은 그 종목 회귀에서 제외한다.
    """
    idx = ret_pct.index
    fac = pd.DataFrame({"mkt": mkt_pct, "smb": smb_pct, "hml": hml_pct, "rf": rf_annual_pct}).reindex(idx)
    fac = fac.apply(pd.to_numeric, errors="coerce")
    rf_d = fac["rf"] / 100 / DAYS_PER_YEAR
    X_all = np.column_stack([np.ones(len(idx)), fac["mkt"] / 100 - rf_d, fac["smb"] / 100, fac["hml"] / 100])
    Y_all = ret_pct.to_numpy(dtype=float) / 100 - rf_d.to_numpy()[:, None]
    ok_all = np.isfinite(Y_all) & np.isfinite(X_all).all(axis=1)[:, None]
    if traded is not None:
        ok_all &= traded.reindex(index=idx, columns=ret_pct.columns).fillna(False).to_numpy(dtype=bool)
    months = idx.to_period("M")
    rows = []
    codes = list(ret_pct.columns)
    for m in months.unique():
        sel = np.where(months == m)[0]
        X, Y, OK = X_all[sel], Y_all[sel], ok_all[sel]
        n_obs = OK.sum(axis=0)
        for j in np.where(n_obs >= min_obs)[0]:
            v = OK[:, j]
            x, y = X[v], Y[v, j]
            if np.linalg.matrix_rank(x) < x.shape[1]:
                continue
            b = np.linalg.lstsq(x, y, rcond=None)[0]
            e = y - x @ b
            rows.append((str(m), codes[j], float(np.std(e, ddof=1)), int(v.sum())))
    out = pd.DataFrame(rows, columns=["date", "code", "ivol", "n_obs"])
    return out


def build_ivol_standard(ivol_dir, volume_dir=None, out: str | Path = DEFAULT_EXTERNAL_DIR, exclude_nontrading: bool = True,
          verbose: bool = True, rf_file: str = RF_FILE, allow_non_cd: bool = False) -> dict:
    if exclude_nontrading and volume_dir is None:
        raise ValueError("확정 규칙(거래량 0인 날 제외)에는 거래량 폴더(--volume, 공유용1)가 필요합니다. "
                         "경영 팀 원 코드 재현(비교용)만 하려면 --keep-nontrading 을 쓰세요.")
    d = Path(ivol_dir)
    paths = {k: d / f"{v}.xlsx" for k, v in IVOL_FILES.items()}
    paths["rf"] = d / rf_file
    _, ret = read_dataguide_sheet(paths["ret"])
    series, metas = {}, {}
    for k in ("mkt", "smb", "hml", "rf"):
        series[k], metas[k] = _series(paths[k])
        if not series[k].index.equals(ret.index):
            raise ValueError(f"{paths[k].name}: 날짜가 DailyReturn과 다릅니다.")
    check_rf_item(metas["rf"]["아이템명"], allow_non_cd)
    traded = None
    if exclude_nontrading:
        _, vol = read_dataguide_sheet(Path(volume_dir) / "CumulativeVolume.xlsx")
        traded = vol.reindex(index=ret.index, columns=ret.columns) > 0
    long = monthly_ivol(ret, series["mkt"], series["smb"], series["hml"], series["rf"], traded)
    long["asset_id"] = strip_code(long["code"].tolist())
    std = Path(out)
    save_standard(long[["date", "asset_id", "ivol", "n_obs"]], "ivol_monthly", std)
    src = list(paths.values()) + ([Path(volume_dir) / "CumulativeVolume.xlsx"] if traded is not None else [])
    meta = {"rule": "월별 일별 FF3 OLS(상수항) 잔차 표본표준편차, 최소 15일, % -> 소수, Rf=(금리/100)/252, 월 m -> t=m+1",
            "exclude_nontrading_days": exclude_nontrading, "min_obs": MIN_OBS,
            "decision": ("확정 규칙(2026-11-12 경영 팀 합의): 거래량 0인 날 제외, 15일 미만 결측" if exclude_nontrading
                         else "비교용 실행: 거래량 0인 날 포함(경영 팀 원 코드 재현), 확정 규칙 아님"),
            "rf_source_item": metas["rf"]["아이템명"], "rf_source_code": metas["rf"]["아이템코드"],
            "rf_file": paths["rf"].name, "series": metas,
            "months": [long["date"].min(), long["date"].max()], "rows": int(len(long)),
            "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in src}}
    (std / "ivol_monthly.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    if verbose:
        print(json.dumps({k: meta[k] for k in ("months", "rows", "rf_file", "rf_source_item", "rf_source_code",
                                                    "exclude_nontrading_days")},
                         ensure_ascii=False))
    return meta


# ===========================================================================
# 옛 src/ingest/macro_csv.py
# ===========================================================================
# 팀 수집 거시 CSV(경영 팀원 제공, ECOS·FRED 원자료) -> data/external/standard/macro_monthly.csv
#
# 입력 3개 (파일명은 인자로 받음, 원본은 수정하지 않음)
# - 금리: 년월, 기준일, 월말값, 월평균            (CD 91일물, 연 %)
# - 유가: 월, 월말기준일, WTI_말일, WTI_월평균     (USD/bbl)
# - 환율: (빈 열), 월평균, 말일  + 2행째 '변환,원자료,원자료'  (원/달러, 천 단위 쉼표)
#
# 부록 A2의 ΔX는 월말 수준의 변화이므로 기본은 '월말' 열을 쓴다(level="end").
# 월평균(level="avg")은 민감도 점검용으로만 둔다.
# 월말 기준일이 그 달 25일 이전이면(월말 값이 아님) 중단한다.
# 원본 SHA-256과 사용 열은 macro_monthly.meta.json에 남긴다.
#
# 실행: python -m src.ingest.macro_csv --rate <금리.csv> --wti <유가.csv> --fx <환율.csv>
def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _check_month_end(dates: pd.Series, ym: pd.Series, name: str) -> None:
    d = pd.to_datetime(dates)
    if (d.dt.strftime("%Y-%m") != ym.astype(str)).any():
        raise ValueError(f"{name}: 기준일의 연월이 행의 연월과 다릅니다.")
    if (d.dt.day < 25).any():
        raise ValueError(f"{name}: 월말 기준일이 25일 이전인 행이 있습니다(월말 값이 아님).")


def read_rate(path) -> pd.DataFrame:
    r = pd.read_csv(path, encoding="utf-8-sig")
    _check_month_end(r["기준일"], r["년월"], "금리")
    return cut_month_after_data_end(pd.DataFrame({"date": r["년월"].astype(str), "end": pd.to_numeric(r["월말값"]),
                                                  "avg": pd.to_numeric(r["월평균"])}))


def read_wti(path) -> pd.DataFrame:
    w = pd.read_csv(path, encoding="utf-8-sig")
    _check_month_end(w["월말기준일"], w["월"], "유가")
    return cut_month_after_data_end(pd.DataFrame({"date": w["월"].astype(str), "end": pd.to_numeric(w["WTI_말일"]),
                                                  "avg": pd.to_numeric(w["WTI_월평균"])}))


def read_fx(path) -> pd.DataFrame:
    f = pd.read_csv(path, encoding="utf-8-sig", thousands=",")
    f = f[f.iloc[:, 0].astype(str).str.match(r"^\d{4}-\d{2}$")]      # '변환' 행 제거
    cols = {c.strip(): c for c in f.columns}
    num = lambda c: pd.to_numeric(f[cols[c]].astype(str).str.replace(",", ""))
    return cut_month_after_data_end(pd.DataFrame({"date": f.iloc[:, 0].astype(str), "end": num("말일"),
                                                  "avg": num("월평균")}))


def build_macro_standard(rate, wti, fx, level: str = "end") -> pd.DataFrame:
    if level not in ("end", "avg"):
        raise ValueError("level은 'end' 또는 'avg'")
    parts = {"cd91": read_rate(rate), "usdkrw": read_fx(fx), "wti": read_wti(wti)}
    out = None
    for name, d in parts.items():
        if d["date"].duplicated().any():
            raise ValueError(f"{name}: 월 중복")
        s = d.set_index("date")[level].rename(name)
        out = s.to_frame() if out is None else out.join(s, how="outer")
    out = out.sort_index()
    if (out[["usdkrw", "wti"]] <= 0).any().any():
        raise ValueError("환율·유가에 0 이하 값이 있어 로그 변화율을 만들 수 없습니다.")
    if out["cd91"].max() < 0.5 and out["cd91"].max() > 0:
        raise ValueError("cd91이 소수(0.035)로 보입니다. % 단위(3.5)여야 합니다.")
    return out.rename_axis("date").reset_index()[["date", "cd91", "usdkrw", "wti"]]


# ===========================================================================
# 옛 src/synthetic.py
# ===========================================================================
# 합성 데이터 생성기 (테스트·데모용). 실제 데이터 없이 파이프라인 전체를 돌려 보기 위함.
#
# - write_raw_dir(): 교수님 원본과 같은 형식의 CSV(<기간>__<변수>.csv) 생성
# - make_external(): 표준 형식 외부자료(재무·일별·시장·거시) 생성
# 수익률에는 약한 단기반전 신호를 심어 두어 파이프라인이 신호를 잡는지 대략 확인할 수 있다.
PERIODS = {"warmup_2000": ("2000-01", "2000-12"), "train_2001_2021": ("2001-01", "2021-12"),
           "test_2022_2025": ("2022-01", "2025-12")}


def _months(start: str, end: str) -> list[str]:
    return list(pd.period_range(start, end, freq="M").astype(str))


def synthetic_monthly(n_assets: int = 40, start: str = "2000-01", end: str = "2025-12", seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    months = _months(start, end)
    codes = [f"{i * 10 + 20:06d}" for i in range(n_assets - 1)] + ["00A0B0"]   # 영문 포함 코드 1개
    T, N = len(months), n_assets
    ret = np.zeros((T, N))
    eps = rng.normal(0, 0.08, (T, N))
    for t in range(T):
        ret[t] = eps[t] - (0.15 * ret[t - 1] if t else 0)          # 단기반전 신호
    shares = rng.integers(1_000_000, 50_000_000, N).astype(float) * np.ones((T, 1))
    price = 10_000 * np.exp(np.cumsum(np.log1p(ret), axis=0)) * rng.uniform(0.5, 5, N)
    listing = rng.integers(0, T // 3, N)                            # 늦게 상장한 종목
    listing[:N // 2] = 0
    for j in range(N):
        ret[:listing[j], j] = np.nan
        price[:listing[j], j] = np.nan
        shares[:listing[j], j] = np.nan
    mcap = price * shares
    f = lambda a: pd.DataFrame(a, index=pd.Index(months, name="month"), columns=codes)
    return {"adjusted_monthly_return": f(ret), "raw_month_end_price": f(price),
            "raw_month_end_shares_outstanding": f(shares), "raw_month_end_market_cap": f(mcap),
            "isin": f(np.where(np.isnan(price), np.nan, 1.0)).astype(object),
            "company_name": f(np.where(np.isnan(price), np.nan, 1.0)).astype(object)}


def write_raw_dir(path: str | Path, n_assets: int = 40, seed: int = 0, include_test: bool = True) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    data = synthetic_monthly(n_assets, seed=seed)
    for prefix, (s, e) in PERIODS.items():
        if prefix.startswith("test") and not include_test:
            continue
        for var, wide in data.items():
            wide.loc[s:e].reset_index().to_csv(path / f"{prefix}__{var}.csv", index=False, encoding="utf-8")
    return path


def make_external(panel: pd.DataFrame, seed: int = 1, daily_start: str = "2000-01-01",
                  daily_end: str = "2004-12-31") -> ExternalData:
    rng = np.random.default_rng(seed)
    codes = sorted(panel["asset_id"].unique())

    # 재무: 분기 누적 순이익, 분기말 자본. 일부 공시일 결측(대체 규칙 검사용)
    rows = []
    for c in codes:
        eq = rng.uniform(1e10, 1e12)
        for fy in range(1999, 2026):
            q_ni = rng.normal(eq * 0.02, eq * 0.02, 4)
            for q in range(1, 5):
                pe = pd.Timestamp(year=fy, month=3 * q, day=1) + pd.offsets.MonthEnd(0)
                av = pe + pd.Timedelta(days=int(rng.integers(30, 80)))
                av = None if rng.random() < 0.05 else av.strftime("%Y-%m-%d")
                eq = eq * (1 + rng.normal(0.01, 0.03))
                for item, val in (("ni_parent", q_ni[:q].sum()), ("equity_parent", eq)):
                    rows.append((c, fy, q, pe.strftime("%Y-%m-%d"), item, val, item == "ni_parent",
                                 "consolidated", av, "synthetic"))
    fund = pd.DataFrame(rows, columns=["asset_id", "fiscal_year", "fiscal_quarter", "period_end", "item",
                                       "value", "is_cumulative", "basis", "available_at", "source"])

    days = pd.bdate_range(daily_start, daily_end)
    mkt = rng.normal(0.0003, 0.012, len(days))
    market = pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "mkt_ret": mkt,
                           "rf_annual_pct": 4.0 + 0.5 * np.sin(np.arange(len(days)) / 200)})
    betas = rng.uniform(0.5, 1.5, len(codes))
    r = mkt[:, None] * betas + rng.normal(0, 0.02, (len(days), len(codes)))
    r[rng.random(r.shape) < 0.003] = 0.15                         # 상한가 근사 이벤트
    vol = rng.integers(10_000, 1_000_000, r.shape).astype(float)
    daily = pd.DataFrame({"date": np.repeat(days.strftime("%Y-%m-%d"), len(codes)),
                          "asset_id": np.tile(codes, len(days)),
                          "ret": r.ravel(), "volume": vol.ravel()})

    mon = _months("1999-01", "2025-12")
    macro = pd.DataFrame({"date": mon,
                          "cd91": 4 + np.cumsum(rng.normal(0, 0.1, len(mon))),
                          "usdkrw": 1100 * np.exp(np.cumsum(rng.normal(0, 0.02, len(mon)))),
                          "wti": 50 * np.exp(np.cumsum(rng.normal(0, 0.08, len(mon))))})
    beta = pd.DataFrame([(m, c, b) for m in mon for c, b in zip(codes, betas + rng.normal(0, 0.1, len(codes)))],
                        columns=["date", "asset_id", "beta"])
    n_disc = len(codes) * 20
    disc = pd.DataFrame({
        "asset_id": rng.choice(codes, n_disc),
        "available_at": (pd.Timestamp("2000-01-01") + pd.to_timedelta(rng.integers(0, 26 * 365, n_disc), "D"))
        .strftime("%Y-%m-%d"),
        "score_name": rng.choice(["event", "risk_dict", "disc"], n_disc),
        "value": rng.integers(0, 5, n_disc).astype(float),
    })
    ivol = pd.DataFrame([(m, c, abs(v)) for m in mon for c, v in zip(codes, rng.normal(0.02, 0.01, len(codes)))],
                        columns=["date", "asset_id", "ivol"])
    return ExternalData(fundamentals=fund, daily=daily, market_daily=market, macro=macro,
                        extra={"beta_monthly": beta, "ivol_monthly": ivol, "disclosure": disc})
