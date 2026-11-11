"""재무 팩터: B/M, E/P, ROE (부록 A2).

입력: 표준 재무 형식(src/schema.FUNDAMENTAL_COLUMNS). 필요한 항목
- ni_parent    : 지배주주 순이익 (flow, 누적 또는 단독분기)
- equity_parent: 지배주주 자본 (stock)

정의
- B/M = 공개된 지배주주자본 / MC_{t-1}
- E/P = 공개된 TTM 지배주주순이익 / MC_{t-1}
- ROE = NI_parent,TTM / [(Equity_q + Equity_{q-4}) / 2]
TTM = 누적(fy,q) + 누적(fy-1,4) - 누적(fy-1,q)  (q=4 이면 연간 누적값 그대로)
파생값의 available_at은 계산에 쓴 레코드들의 available_at 중 가장 늦은 날짜다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.asof import asof_to_panel, first_usable_month, impute_available_at
from src.config import DEFAULT_CONFIG, PipelineConfig
import warnings

from src.schema import ASSET, RAW_MCAP, normalize_asset_id, require_columns, to_bool

KEY = [ASSET, "fiscal_year", "fiscal_quarter"]


def prepare_fundamentals(fund: pd.DataFrame, config: PipelineConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    """표준 재무자료 정리: 형식 통일, 회계기준 선택, 최초 공시본만 유지, 공시일 대체."""
    require_columns(fund, ["asset_id", "fiscal_year", "fiscal_quarter", "period_end", "item",
                           "value", "available_at"], "fundamentals")
    df = fund.copy()
    df[ASSET] = normalize_asset_id(df[ASSET])
    df["fiscal_year"] = df["fiscal_year"].astype(int)
    df["fiscal_quarter"] = df["fiscal_quarter"].astype(int)
    if not df["fiscal_quarter"].between(1, 4).all():
        raise ValueError("fiscal_quarter는 1~4 이어야 합니다.")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    if "is_cumulative" not in df:
        df["is_cumulative"] = True
    df["is_cumulative"] = to_bool(df["is_cumulative"], default=True)
    df["item"] = df["item"].astype(str).str.strip()
    unknown = sorted(set(df["item"]) - {"ni_parent", "equity_parent"})
    if unknown:
        warnings.warn(f"fundamentals: 사용하지 않는 항목 {unknown[:10]} (표준 항목명은 schema.FUNDAMENTAL_ITEMS)")
    if "basis" not in df:
        df["basis"] = "consolidated"

    pref = config.fundamental_basis
    if pref in ("consolidated", "separate"):
        if (df["basis"] == "primary").any():
            warnings.warn("fundamentals: 주재무제표(primary) 자료는 fundamental_basis='consolidated'/'separate'에서 제외됩니다.")
        df = df[df["basis"] == pref]
    elif pref == "consolidated_first":
        # primary = 주재무제표(연결이 있으면 연결, 없으면 별도) -> 이미 '연결 우선' 결과이므로 연결과 같은 순위
        order = df["basis"].map({"consolidated": 0, "primary": 0, "separate": 1}).fillna(2)
        df = df.assign(_o=order).sort_values("_o")
        best = df.groupby(KEY + ["period_end", "item"])["_o"].transform("min")
        df = df[df["_o"] == best].drop(columns="_o")
    else:
        raise ValueError(f"fundamental_basis 알 수 없음: {pref}")

    eq = df.loc[df["item"] == "equity_parent", "value"].abs().median()
    if pd.notna(eq) and eq < 1e8:
        warnings.warn(f"equity_parent 중앙값이 {eq:,.0f} 입니다. 값은 '원' 단위여야 합니다 "
                      "(천원·백만원이면 파서에서 scale_unit으로 환산). 시가총액(원)과 단위가 다르면 B/M·E/P가 틀립니다.")
    # 회계기간 말 이전·당일 '발표일'은 원천 오류로 보고 결측 처리(-> 보수적 대체 규칙)
    av = pd.to_datetime(df["available_at"], errors="coerce")
    bad = av.notna() & (av <= pd.to_datetime(df["period_end"]))
    if bad.any():
        warnings.warn(f"fundamentals: 발표일이 회계기간 말 이전·당일인 {int(bad.sum())}건은 발표일 결측으로 처리")
        df["available_at"] = av.where(~bad).dt.strftime("%Y-%m-%d")
    df = impute_available_at(df, config)
    # 정정 이력이 여러 행으로 들어오면 최초 공시본만 사용 (정정값 소급 금지, 보수적).
    # 같은 (회계연도, 분기) 라벨이라도 회계기간 말이 다르면 다른 기간이다(결산월 변경 기업: 2013-03, 2013-12).
    df = df.sort_values("available_at").drop_duplicates(KEY + ["period_end", "item"], keep="first")
    return df.reset_index(drop=True)


def _cumulative_flow(df: pd.DataFrame, item: str) -> pd.DataFrame:
    """flow 항목을 연초부터의 누적값으로 통일. 반환: KEY, period_end, cum, avail."""
    x = df[df["item"] == item].sort_values(KEY).copy()
    if x.empty:
        return pd.DataFrame(columns=KEY + ["period_end", "cum", "avail"])
    disc = x[~x["is_cumulative"]].copy()
    if not disc.empty:
        g = disc.groupby([ASSET, "fiscal_year"])
        disc["cum_v"] = g["value"].cumsum()
        disc["cum_a"] = g["available_at"].cummax()
        complete = g.cumcount() + 1 == disc["fiscal_quarter"]   # 1분기부터 빠짐없이 있어야 누적 가능
        disc.loc[~complete, "cum_v"] = np.nan
        if (~complete).any():
            warnings.warn(f"{item}: 단독분기(is_cumulative=False)인데 앞 분기가 없어 누적 불가 {int((~complete).sum())}건. "
                          "연간 실적(4분기=연간)은 is_cumulative=True로 표기해야 합니다.")
        x.loc[disc.index, "value"] = disc["cum_v"]
        x.loc[disc.index, "available_at"] = disc["cum_a"]
    return x.rename(columns={"value": "cum", "available_at": "avail"})[KEY + ["period_end", "cum", "avail"]]


def ttm_from_discrete(df: pd.DataFrame, item: str = "ni_parent") -> pd.DataFrame:
    """단독분기 4개(회계기간 말이 정확히 3개월씩 이어지는 분기)의 합. 회계연도 라벨에 의존하지 않는다."""
    x = df[(df["item"] == item)][[ASSET, "period_end", "value", "available_at"]].copy()
    x["pe_no"] = x["period_end"].dt.year * 12 + x["period_end"].dt.month - 1
    acc = x.rename(columns={"value": "v0", "available_at": "a0"})
    for k in (1, 2, 3):
        lag = x[[ASSET, "pe_no", "value", "available_at"]].assign(pe_no=x["pe_no"] + 3 * k) \
            .rename(columns={"value": f"v{k}", "available_at": f"a{k}"})
        acc = acc.merge(lag, on=[ASSET, "pe_no"], how="left")
    acc["value"] = acc[["v0", "v1", "v2", "v3"]].sum(axis=1, min_count=4)
    acc["available_at"] = acc[["a0", "a1", "a2", "a3"]].max(axis=1)
    return acc[[ASSET, "period_end", "value", "available_at"]].dropna(subset=["value"])


def ttm_flow(df: pd.DataFrame, item: str = "ni_parent") -> pd.DataFrame:
    """TTM. 항목이 전부 단독분기면 연속 4분기 합(ttm_from_discrete), 아니면 누적값 공식."""
    sub = df[df["item"] == item]
    if len(sub) and not sub["is_cumulative"].any():
        return ttm_from_discrete(df, item)
    c = _cumulative_flow(df, item)
    if c.empty:
        return pd.DataFrame(columns=[ASSET, "period_end", "value", "available_at"])
    prev = c.assign(fiscal_year=c["fiscal_year"] + 1)
    annual_prev = prev[prev["fiscal_quarter"] == 4][[ASSET, "fiscal_year", "cum", "avail"]] \
        .rename(columns={"cum": "a_cum", "avail": "a_avail"})
    same_q_prev = prev[[ASSET, "fiscal_year", "fiscal_quarter", "cum", "avail"]] \
        .rename(columns={"cum": "p_cum", "avail": "p_avail"})
    m = c.merge(annual_prev, on=[ASSET, "fiscal_year"], how="left") \
         .merge(same_q_prev, on=KEY, how="left")
    is_annual = m["fiscal_quarter"] == 4
    m["value"] = np.where(is_annual, m["cum"], m["cum"] + m["a_cum"] - m["p_cum"])
    m["available_at"] = m["avail"]
    late = m[["avail", "a_avail", "p_avail"]].max(axis=1)
    m.loc[~is_annual, "available_at"] = late[~is_annual]
    return m[[ASSET, "period_end", "value", "available_at"]].dropna(subset=["value"])


def stock_item(df: pd.DataFrame, item: str = "equity_parent", average_with_year_ago: bool = False) -> pd.DataFrame:
    """stock 항목. average_with_year_ago=True 이면 (값_q + 값_{q-4}) / 2.

    '1년 전'은 회계기간 말이 정확히 12개월 앞선 레코드로 찾는다(회계연도 라벨이 아니라 날짜 기준).
    결산월을 바꾼 기업처럼 12개월 전 기간이 없으면 NaN.
    """
    x = df[df["item"] == item][[ASSET, "period_end", "value", "available_at"]].copy()
    if not average_with_year_ago:
        return x.dropna(subset=["value"])
    x["pe_no"] = x["period_end"].dt.year * 12 + x["period_end"].dt.month - 1
    prev = x[[ASSET, "pe_no", "value", "available_at"]].assign(pe_no=x["pe_no"] + 12) \
        .rename(columns={"value": "p_v", "available_at": "p_a"})
    m = x.merge(prev, on=[ASSET, "pe_no"], how="left")
    m["value"] = (m["value"] + m["p_v"]) / 2
    m["available_at"] = m[["available_at", "p_a"]].max(axis=1)
    return m[[ASSET, "period_end", "value", "available_at"]].dropna(subset=["value"])


def _to_panel(panel, recs, config):
    recs = recs.copy()
    recs["usable_month"] = first_usable_month(recs["available_at"], config)
    return asof_to_panel(panel, recs, config=config)


def build_fundamental_factors(panel: pd.DataFrame, external, config: PipelineConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    fund = prepare_fundamentals(external.fundamentals, config)
    equity = _to_panel(panel, stock_item(fund, "equity_parent"), config)
    avg_equity = _to_panel(panel, stock_item(fund, "equity_parent", average_with_year_ago=True), config)
    ni_ttm = _to_panel(panel, ttm_flow(fund, "ni_parent"), config)
    mcap_lag = panel.groupby(panel[ASSET].values)[RAW_MCAP].shift(1)
    mcap_lag = mcap_lag.where(mcap_lag > 0)

    if config.negative_book == "nan":
        equity = equity.where(equity > 0)
        avg_equity = avg_equity.where(avg_equity > 0)
    out = pd.DataFrame(index=panel.index)
    out["BM"] = equity / mcap_lag
    out["EP"] = ni_ttm / mcap_lag
    out["ROE"] = ni_ttm / avg_equity
    return out
