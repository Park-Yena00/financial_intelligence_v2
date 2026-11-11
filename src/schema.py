"""팀 공통 컬럼명과 외부자료 '표준 중간 형식'.

원천(DataGuide, ECOS, FRED, OpenDART ...)마다 파서가 하는 일은 원본을 아래 표준 형식으로
바꾸는 것 하나뿐이다. 팩터 계산 이후 단계는 표준 형식만 본다.
"""
from __future__ import annotations

import pandas as pd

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
