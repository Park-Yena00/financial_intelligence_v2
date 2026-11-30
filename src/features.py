"""팩터 계산과 모델 입력 표현 (개편 버전: 첨부 저장소 구조의 src/features.py).

README 인터페이스 ``feature_df = make_features(df)`` 를 유지한다.
- 공시일 기준 point-in-time 결합(옛 src/asof.py)
- 팩터 24개 builder와 레지스트리(옛 src/factors/*). 기본 실행은 확정 16개(FROZEN_FACTORS)
- 월별 winsorize(Raw) / rank(Rank) 표현(옛 src/preprocess.py), feature table 조립(옛 src/pipeline.py 일부)
- 커버리지·매핑 보고(옛 src/reports.py)
행 t의 feature는 t-1월 말까지 관측 가능한 정보만 사용한다(tests/test_leakage.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable
import warnings

import numpy as np
import pandas as pd

from src.data_loader import ASSET, BASE_COLUMNS, BASE_PREFIX, DAILY_REQUIRED, DATE, DEFAULT_CONFIG, ExternalData, MISS_PREFIX, PERIOD, PipelineConfig, RANK_PREFIX, RAW_MCAP, RAW_PREFIX, RAW_SHARES, TARGET, month_no, normalize_asset_id, require_columns, to_bool


# ===========================================================================
# 옛 src/asof.py
# ===========================================================================
# Point-in-time(as-of) 결합.
#
# 규칙 (중간보고서 2절)
# - 회계기간 말은 공개일이 아니다. available_at(최초 공시일) 기준으로만 사용한다.
# - 행 t(예측 대상 월)에는 available_at <= t-1월 말 인 정보만 붙는다.
#   => '처음 사용할 수 있는 target 월' = available_at의 월 + 1
# - 날짜만 있는 자료가 월말 당일 공개되면 포함 여부가 불확실하므로 한 달 더 미룬다(month_end_shift).
# - available_at이 없으면 회계기간 말 + 보수적 지연(분기 45일, 연간 90일; DRAFT)으로 대체하고 플래그를 남긴다.
# - 정정공시는 원래 공개일로 소급 적용하지 않는다. 이 모듈은 레코드별 available_at만 믿는다.
def impute_available_at(df: pd.DataFrame, config: PipelineConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    """available_at 결측을 보수적 지연으로 채우고 available_imputed 플래그를 추가한다."""
    out = df.copy()
    avail = pd.to_datetime(out["available_at"], errors="coerce")
    period_end = pd.to_datetime(out["period_end"])
    annual = out["fiscal_quarter"].astype(int).to_numpy() == 4
    # 연간: 결산일 + N일을 '그 달 말'로 맞춰 윤년 여부에 따라 사용 시작월이 달라지지 않게 한다
    fb_annual = (period_end + pd.to_timedelta(config.fallback_lag_days_annual, unit="D")) + pd.offsets.MonthEnd(0)
    fb_quarter = period_end + pd.to_timedelta(config.fallback_lag_days_quarter, unit="D")
    fallback = fb_annual.where(annual, fb_quarter)
    out["available_imputed"] = avail.isna()
    out["available_at"] = avail.fillna(fallback)
    out["period_end"] = period_end
    return out


def first_usable_month(available_at: pd.Series, config: PipelineConfig = DEFAULT_CONFIG) -> pd.Series:
    """available_at -> 그 정보를 처음 쓸 수 있는 target 월 번호(month_no)."""
    d = pd.to_datetime(available_at)
    m = month_no(d.dt.strftime("%Y-%m")) + 1
    if config.month_end_shift:
        m = m + d.dt.is_month_end.astype(int)
    return m


def asof_to_panel(
    panel: pd.DataFrame,
    records: pd.DataFrame,
    value_col: str = "value",
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
    max_age_months: int | None = None,
) -> pd.Series:
    """레코드(asset_id, usable_month, period_end, value)를 panel 행(asset_id, date=t)에 as-of 결합.

    - usable_month <= t 인 레코드 중 '회계기간이 가장 최근'인 값을 쓴다.
      (오래된 기간의 지연 공시가 더 최신 기간 값을 덮어쓰지 않도록, 기간이 역행하는 레코드는 버린다)
    - max_age_months: t - (회계기간 말 월) 이 이보다 크면 NaN.
    """
    if max_age_months is None:
        max_age_months = config.max_fundamental_age_months
    rec = records[[ASSET, "usable_month", "period_end", value_col]].copy()
    rec["pe_no"] = month_no(pd.to_datetime(rec["period_end"]).dt.strftime("%Y-%m"))
    rec = rec.sort_values([ASSET, "usable_month", "pe_no"])
    running_max = rec.groupby(ASSET)["pe_no"].cummax()
    rec = rec[rec["pe_no"] >= running_max]
    rec = rec.drop_duplicates([ASSET, "usable_month"], keep="last")
    rec = rec.rename(columns={value_col: "_v"}).sort_values("usable_month")
    rec["usable_month"] = rec["usable_month"].astype("int64")

    left = pd.DataFrame({ASSET: panel[ASSET].values, "t_no": month_no(panel[DATE]).values.astype("int64"),
                         "_row": np.arange(len(panel))}).sort_values("t_no")
    merged = pd.merge_asof(left, rec[[ASSET, "usable_month", "pe_no", "_v"]],
                           left_on="t_no", right_on="usable_month", by=ASSET, direction="backward")
    too_old = (merged["t_no"] - merged["pe_no"]) > max_age_months
    merged.loc[too_old, "_v"] = np.nan
    merged = merged.sort_values("_row")
    return pd.Series(merged["_v"].to_numpy(dtype="float64"), index=panel.index)


# ===========================================================================
# 옛 src/factors/price.py
# ===========================================================================
# 교수님 제공 월별 자료만으로 계산하는 가격 팩터 (부록 A2).
#
# 행 t(예측 대상 월)의 값은 t-1월 말까지의 수익률·시가총액만 사용한다.
# 모멘텀은 구간 내 모든 월 수익률이 관측될 때만 계산한다(0으로 채우지 않음).
def assert_full_grid(panel: pd.DataFrame) -> None:
    """groupby(asset).shift(k)가 'k개월 전'을 뜻하려면 월 간격이 끊기지 않아야 한다."""
    if not pd.MultiIndex.from_frame(panel[[ASSET, DATE]]).is_monotonic_increasing:
        raise ValueError("panel은 asset_id, date 순으로 정렬되어 있어야 합니다.")
    steps = month_no(panel[DATE]).groupby(panel[ASSET].values).diff().dropna()
    if not (steps == 1).all():
        raise ValueError("panel에 월 공백이 있습니다. load_data()의 전체 격자를 사용하세요.")


def compound_return(panel: pd.DataFrame, start_lag: int, end_lag: int) -> pd.Series:
    """t-start_lag ~ t-end_lag 월(양끝 포함) 수익률의 복리 누적. start_lag >= end_lag >= 1."""
    if end_lag < 1 or start_lag < end_lag:
        raise ValueError("1 <= end_lag <= start_lag 이어야 합니다 (t월 정보 사용 금지).")
    n = start_lag - end_lag + 1
    logr = np.log1p(panel[TARGET].where(panel[TARGET] > -1))
    summed = logr.groupby(panel[ASSET].values).transform(
        lambda s: s.shift(end_lag).rolling(n, min_periods=n).sum()
    )
    return np.expm1(summed)


def build_price_factors(panel: pd.DataFrame, external=None, config=None) -> pd.DataFrame:
    assert_full_grid(panel)
    g = panel.groupby(panel[ASSET].values)
    mcap_lag = g[RAW_MCAP].shift(1)
    out = pd.DataFrame(index=panel.index)
    out["REV"] = g[TARGET].shift(1)                    # r_{t-1}
    out["MOM3"] = compound_return(panel, 3, 1)         # t-3 ~ t-1
    out["MOM6"] = compound_return(panel, 6, 1)         # t-6 ~ t-1
    out["MOM12_2"] = compound_return(panel, 12, 2)     # t-12 ~ t-2 (11개월)
    out["MOM12_6"] = compound_return(panel, 12, 7)     # t-12 ~ t-7 (6개월)
    # 진단용(aux): 직전 월(t-1)을 뺀 단기 모멘텀. 확정 팩터(MOM3·MOM6)를 대체하지 않는다.
    out["MOM3_S"] = compound_return(panel, 3, 2)       # t-3 ~ t-2
    out["MOM6_S"] = compound_return(panel, 6, 2)       # t-6 ~ t-2
    out["SIZE"] = np.log(mcap_lag.where(mcap_lag > 0))  # ln(MC_{t-1}), 원 단위
    return out


# ===========================================================================
# 옛 src/factors/fundamental.py
# ===========================================================================
# 재무 팩터: B/M, E/P, ROE (부록 A2).
#
# 입력: 표준 재무 형식(src/schema.FUNDAMENTAL_COLUMNS). 필요한 항목
# - ni_parent    : 지배주주 순이익 (flow, 누적 또는 단독분기)
# - equity_parent: 지배주주 자본 (stock)
#
# 정의
# - B/M = 공개된 지배주주자본 / MC_{t-1}
# - E/P = 공개된 TTM 지배주주순이익 / MC_{t-1}
# - ROE = NI_parent,TTM / [(Equity_q + Equity_{q-4}) / 2]
# TTM = 누적(fy,q) + 누적(fy-1,4) - 누적(fy-1,q)  (q=4 이면 연간 누적값 그대로)
# 파생값의 available_at은 계산에 쓴 레코드들의 available_at 중 가장 늦은 날짜다.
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


# ===========================================================================
# 옛 src/factors/daily.py
# ===========================================================================
# 일별 자료 기반 팩터: Turnover, MAX(UpLHR - DownLHR), CAPM Beta (부록 A2).
#
# 월 m의 일별 자료로 만든 값은 target 월 t = m + 1 행에 붙는다 (t-1월 말까지 관측 완료).
#
# - Turnover_t = Σ_{d∈t-1} 거래량_d / 상장주식수_d
#   (일별 shares가 없으면 t-1월 말 raw_shares로 근사. 근사 여부는 build 결과 info에 기록)
# - MAX_t = UpLHR - DownLHR,  LHR = 상(하)한가 도달 일수 / 유효 거래일수 (t-1월)
#   상하한가 플래그(upper_hit/lower_hit)가 있으면 그것을 쓰고, 없으면 raw_ret(없으면 ret)이
#   가격제한폭(2015-06-15 이전 ±15%, 이후 ±30%) - 허용오차 이상인지로 근사 판정한다.
# - Beta_t = Cov(R_i - R_f, R_m - R_f) / Var(R_m - R_f), t-1월 말까지 beta_window_months 개월 일별 자료
#   최소 공통 관측일 beta_min_days 미만이면 NaN.
def check_return_scale(r: pd.Series, name: str) -> None:
    """수익률이 소수(0.05)가 아니라 %(5.0)로 들어온 실수를 막는다."""
    r = pd.to_numeric(r, errors="coerce").dropna()
    if len(r) and (r.abs() > 1.0).mean() > 0.001:
        raise ValueError(f"{name}: |수익률|>1 비율이 {(r.abs() > 1.0).mean():.2%} 입니다. "
                         "% 단위라면 파서에서 100으로 나눠 소수로 저장하세요.")


def prepare_daily(daily: pd.DataFrame) -> pd.DataFrame:
    require_columns(daily, DAILY_REQUIRED, "daily")
    d = daily.copy()
    d[ASSET] = normalize_asset_id(d[ASSET])
    d["date"] = pd.to_datetime(d["date"])
    for c in ["ret", "volume", "shares", "raw_ret"]:
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in ["ret", "raw_ret"]:
        if c in d:
            check_return_scale(d[c], f"daily.{c}")
    for c in ["upper_hit", "lower_hit"]:
        if c in d:
            d[c] = to_bool(d[c], default=False)          # NaN -> False (astype(bool)은 NaN을 True로 만듦)
    d["traded"] = d["ret"].notna() & (d["volume"] > 0)   # 유효 거래일: 수익률 관측 + 거래량 > 0
    if d.duplicated([ASSET, "date"]).any():
        raise ValueError("daily: (asset_id, date) 중복이 있습니다.")
    d["m_no"] = d["date"].dt.year * 12 + d["date"].dt.month - 1
    return d


def _prepared_daily(external) -> pd.DataFrame:
    """같은 ExternalData에 대해 일별 자료 정리를 한 번만 한다."""
    cached = external.extra.get("_daily_prepared")
    if cached is None or cached[0] is not external.daily:
        cached = (external.daily, prepare_daily(external.daily))
        external.extra["_daily_prepared"] = cached
    return cached[1]


def _price_limit(dates: pd.Series, config: PipelineConfig) -> pd.Series:
    change = pd.Timestamp(config.limit_change_date)
    return pd.Series(np.where(dates >= change, config.limit_after, config.limit_before), index=dates.index)


def _attach_next_month(panel: pd.DataFrame, monthly: pd.DataFrame, cols) -> pd.DataFrame:
    """월 m 값 -> panel 행 t = m+1."""
    m = monthly.copy()
    m["t_no"] = m["m_no"] + 1
    left = pd.DataFrame({ASSET: panel[ASSET].values, "t_no": month_no(panel[DATE]).values})
    out = left.merge(m[[ASSET, "t_no"] + list(cols)], on=[ASSET, "t_no"], how="left")
    out.index = panel.index
    return out[list(cols)]


def monthly_turnover_max(panel: pd.DataFrame, d: pd.DataFrame, config: PipelineConfig) -> pd.DataFrame:
    d = d.copy()
    traded = d["traded"]
    if "shares" in d:
        d["turn_d"] = d["volume"] / d["shares"].where(d["shares"] > 0)
    else:
        d["turn_d"] = np.nan
    if {"upper_hit", "lower_hit"} <= set(d.columns):
        up, down = d["upper_hit"], d["lower_hit"]
    else:
        r = d["raw_ret"] if "raw_ret" in d else d["ret"]
        lim = _price_limit(d["date"], config) - config.limit_tolerance
        up, down = r >= lim, r <= -lim
    d["up"] = (up & traded).astype(float)
    d["down"] = (down & traded).astype(float)
    d["traded"] = traded.astype(float)
    d["vol_traded"] = d["volume"].where(traded, 0.0)

    agg = d.groupby([ASSET, "m_no"]).agg(
        n_days=("traded", "sum"), up=("up", "sum"), down=("down", "sum"),
        vol=("vol_traded", "sum"),
    )
    agg["turn_sum"] = d.groupby([ASSET, "m_no"])["turn_d"].sum(min_count=1)
    agg = agg.reset_index()

    # 일별 상장주식수가 없으면 월말 raw_shares(교수님 자료, 같은 월 m)로 근사
    shares_m = pd.DataFrame({ASSET: panel[ASSET].values, "m_no": month_no(panel[DATE]).values,
                             "shares_m": panel[RAW_SHARES].values})
    agg = agg.merge(shares_m, on=[ASSET, "m_no"], how="left")
    approx = agg["vol"] / agg["shares_m"].where(agg["shares_m"] > 0)
    agg["TURNOVER"] = agg["turn_sum"].fillna(approx)
    ok = agg["n_days"] >= config.min_trading_days
    days = agg["n_days"].where(ok)
    agg["UP_LHR"] = agg["up"] / days
    agg["DOWN_LHR"] = agg["down"] / days
    agg["MAX"] = agg["UP_LHR"] - agg["DOWN_LHR"]
    agg.loc[~ok, "TURNOVER"] = np.nan
    return _attach_next_month(panel, agg, ["TURNOVER", "MAX", "UP_LHR", "DOWN_LHR"])


def monthly_beta(panel: pd.DataFrame, d: pd.DataFrame, market: pd.DataFrame, config: PipelineConfig) -> pd.Series:
    require_columns(market, ["date", "mkt_ret", "rf_annual_pct"], "market_daily")
    mk = market.copy()
    mk["date"] = pd.to_datetime(mk["date"])
    check_return_scale(mk["mkt_ret"], "market_daily.mkt_ret")
    rf = pd.to_numeric(mk["rf_annual_pct"], errors="coerce").dropna()
    if len(rf) and rf.abs().max() < 0.3:
        raise ValueError("market_daily.rf_annual_pct는 % 단위(예: 3.5)여야 합니다. 소수(0.035)로 보입니다.")
    mk["rf_d"] = pd.to_numeric(mk["rf_annual_pct"], errors="coerce") / 100 / config.rf_day_count
    mk["x"] = pd.to_numeric(mk["mkt_ret"], errors="coerce") - mk["rf_d"]
    # 거래정지·거래량 0일(수익률 0으로 기록되기 쉬움)은 Beta를 0쪽으로 끌어내리므로 제외
    j = d.loc[d["traded"], [ASSET, "date", "m_no", "ret"]].merge(mk[["date", "x", "rf_d"]], on="date", how="inner")
    j["y"] = j["ret"] - j["rf_d"]
    j = j.dropna(subset=["x", "y"])
    j["xy"], j["xx"] = j["x"] * j["y"], j["x"] * j["x"]
    s = j.groupby([ASSET, "m_no"]).agg(n=("x", "size"), sx=("x", "sum"), sy=("y", "sum"),
                                       sxy=("xy", "sum"), sxx=("xx", "sum"))
    # 월 공백을 0으로 채운 격자 위에서 rolling 합 (창 = 달력 기준 beta_window_months 개월)
    grid = pd.MultiIndex.from_arrays([panel[ASSET].values, month_no(panel[DATE]).values], names=[ASSET, "m_no"])
    s = s.reindex(s.index.union(grid), fill_value=0.0).sort_index()
    w = config.beta_window_months
    roll = s.groupby(level=ASSET).rolling(w, min_periods=1).sum().droplevel(0)
    n = roll["n"]
    beta = (n * roll["sxy"] - roll["sx"] * roll["sy"]) / (n * roll["sxx"] - roll["sx"] ** 2)
    beta = beta.where(n >= config.beta_min_days).replace([np.inf, -np.inf], np.nan)
    monthly = beta.rename("BETA").reset_index()
    return _attach_next_month(panel, monthly, ["BETA"])["BETA"]


def build_turnover_max(panel, external, config: PipelineConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    return monthly_turnover_max(panel, _prepared_daily(external), config)


def build_beta(panel, external, config: PipelineConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    beta = monthly_beta(panel, _prepared_daily(external), external.market_daily, config)
    return pd.DataFrame({"BETA": beta}, index=panel.index)


def build_beta_external(panel, external, config: PipelineConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    """외부에서 계산된 월말 베타(예: DataGuide 52주 로그베타) -> 다음 달 행 t = m + 1.

    부록 A2의 정의(무위험이자율 차감 초과수익률 회귀)와 산식이 다를 수 있으므로 BETA와 별도 이름으로 둔다.
    """
    b = external.extra["beta_monthly"].copy()
    require_columns(b, ["date", "asset_id", "beta"], "beta_monthly")
    b[ASSET] = normalize_asset_id(b[ASSET])
    b["m_no"] = month_no(b["date"].astype(str).str[:7])
    b["BETA_DG"] = pd.to_numeric(b["beta"], errors="coerce")
    if b.duplicated([ASSET, "m_no"]).any():
        raise ValueError("beta_monthly: (asset_id, 월) 중복")
    return _attach_next_month(panel, b, ["BETA_DG"])


# ===========================================================================
# 옛 src/factors/ivol.py
# ===========================================================================
# IVOL: 고유변동성 (2026-11-11 경영 팀 제안으로 추가).
#
# 정의 (Ang et al. 방식, 경영 팀 제공 'IVOL 논문 기반 회귀식' 문서 기준)
#   월 m 일별 FF3 회귀  R_i,d − Rf,d = α + β_M(R_M,d − Rf,d) + β_S SMB_d + β_H HML_d + ε_i,d
#   IVOL_i,m = 잔차 표본표준편차. 그 종목의 거래량 > 0인 날만 쓰고, 15일 미만이면 결측
#   (확정 규칙 2026-11-12, 경영 팀 합의: Beta·MAX·Turnover의 '유효 거래일' 원칙과 같음)
#   행 t(예측 대상 월)에는 월 m = t−1 값을 붙인다 -> t−1월 말까지의 정보만 사용.
# 계산은 src.ingest.ivol_build 가 표준 파일 ivol_monthly.csv 로 미리 해 둔다.
# 가설 부호: 음(−). 고유변동성이 높은 종목의 다음 달 수익률이 낮다(Ang et al. 2006).
def build_ivol(panel: pd.DataFrame, external, config: PipelineConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    v = external.extra["ivol_monthly"].copy()
    require_columns(v, ["date", "asset_id", "ivol"], "ivol_monthly")
    v[ASSET] = normalize_asset_id(v[ASSET])
    v["m_no"] = month_no(v["date"].astype(str).str[:7])
    v["IVOL"] = pd.to_numeric(v["ivol"], errors="coerce")
    if v.duplicated([ASSET, "m_no"]).any():
        raise ValueError("ivol_monthly: (asset_id, 월) 중복")
    return _attach_next_month(panel, v, ["IVOL"])


# ===========================================================================
# 옛 src/factors/macro.py
# ===========================================================================
# 거시 노출 팩터 (부록 A2).
#
# X_Exp_{i,t} = ΔX_{t-1} × β^X_{i,t-1}
# - ΔIR_m  = IR_m - IR_{m-1}           (CD 91일물, %p)
# - ΔFX_m  = ln(FX_m / FX_{m-1})        (원/달러)
# - ΔOil_m = ln(WTI_m / WTI_{m-1})
# - β^X_{i,m}: 월 m까지 macro_beta_window_months 개월의 월별 조정수익률 r_i를 ΔX에 단순회귀한 기울기
#   (최소 macro_beta_min_months 개월). β와 ΔX 모두 t-1월 말까지 관측 가능.
#
# 주의: ΔX_{t-1}은 같은 달 모든 종목에 공통이므로 월별 횡단면 Rank는 β의 순위(ΔX<0이면 역순)와 같다.
MACRO_FACTORS = {"IR_EXP": "cd91", "FX_EXP": "usdkrw", "OIL_EXP": "wti"}


def macro_changes(macro: pd.DataFrame) -> pd.DataFrame:
    """월말 수준 -> 월별 변화. index = month_no (월 공백은 NaN으로 남김)."""
    require_columns(macro, ["date", "cd91", "usdkrw", "wti"], "macro")
    m = macro.copy()
    m["m_no"] = month_no(m["date"].astype(str).str[:7])
    if m["m_no"].duplicated().any():
        raise ValueError("macro: 월 중복이 있습니다. 월말 값 한 행만 남기세요.")
    m = m.set_index("m_no").sort_index()
    m = m.reindex(range(m.index.min(), m.index.max() + 1))
    lvl = m[["cd91", "usdkrw", "wti"]].apply(pd.to_numeric, errors="coerce")
    return pd.DataFrame({
        "cd91": lvl["cd91"].diff(),
        "usdkrw": np.log(lvl["usdkrw"]).diff(),
        "wti": np.log(lvl["wti"]).diff(),
    })


def build_macro_factors(panel: pd.DataFrame, external, config: PipelineConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    chg = macro_changes(external.macro)
    t_no = month_no(panel[DATE])
    asset = panel[ASSET].values
    r = panel[TARGET]
    out = pd.DataFrame(index=panel.index)
    w, k = config.macro_beta_window_months, config.macro_beta_min_months
    for name, col in MACRO_FACTORS.items():
        x = pd.Series(t_no.map(chg[col]).values, index=panel.index)   # 같은 월 m의 ΔX_m
        ok = x.notna() & r.notna()
        xs, ys = x.where(ok), r.where(ok)
        parts = pd.DataFrame({"n": ok.astype(float), "sx": xs.fillna(0), "sy": ys.fillna(0),
                              "sxy": (xs * ys).fillna(0), "sxx": (xs * xs).fillna(0)})
        roll = parts.groupby(asset).rolling(w, min_periods=1).sum().droplevel(0).reindex(panel.index)
        n = roll["n"]
        beta_m = (n * roll["sxy"] - roll["sx"] * roll["sy"]) / (n * roll["sxx"] - roll["sx"] ** 2)
        beta_m = beta_m.where(n >= k).replace([np.inf, -np.inf], np.nan)
        expo_m = beta_m * x                                    # 월 m 기준 값
        out[name] = expo_m.groupby(asset).shift(1)             # -> 행 t = m + 1
    return out


# ===========================================================================
# 옛 src/factors/disclosure.py
# ===========================================================================
# 2단계(OpenDART 공시 위험도) 팩터 연결부.
#
# 표준 형식 data/external/standard/disclosure_scores.csv
#   asset_id     6자리 종목코드
#   available_at 공시 접수일(rcept_dt, YYYY-MM-DD). 이 날짜 기준으로만 사용한다
#   score_name   점수 이름 (disc, event, risk_dict)
#   value        점수. disc = 데사 팀 TF-IDF·로지스틱 회귀 기대점수 Σk·P(k), 0~5
#                (데사 확정 척도: 0 = 높은 위험, 5 = 뚜렷한 위험 신호 없음 → 값이 클수록 안전)
#                0벡터 등으로 유효한 추정이 어려운 문맥은 NaN (위험도 0점과 구분)
#   rcept_no     (선택) 공시 접수번호 — 근거 추적용
#
# 규칙
# - 행 t에는 available_at <= t-1월 말(월말 당일 공시는 한 달 더 지연)인 공시만 쓴다 (src/asof.first_usable_month).
# - 같은 종목·점수에 대해 최근 config.disclosure_window_months 개월 안에 공개된 공시들 중 '가장 위험한 값'을 쓴다
#   (위험 공시가 하나라도 있으면 위험으로 본다). 점수 방향에 따라
#     disc (클수록 안전)          -> 최솟값, 창 안에 공시가 없으면 5(뚜렷한 위험 신호 없음)
#     event·risk_dict (클수록 위험) -> 최댓값, 창 안에 공시가 없으면 0
#   창 안 공시가 모두 NaN(유효 추정 불가)이면 NaN. 원천 자체가 없는 기간(available_from 이전)도 NaN.
# - 집계 함수·창 길이·공시 없음 채움값은 DRAFT (데사 팀 확정 대기, DISCLOSURE_SPECS 에서 변경).
def disclosure_scores_to_panel(panel: pd.DataFrame, scores: pd.DataFrame, score_name: str,
                               config: PipelineConfig = DEFAULT_CONFIG,
                               window: int | None = None, available_from: str | None = None,
                               agg: str = "max", empty: float = 0.0) -> pd.Series:
    """agg: 'max'(클수록 위험한 점수) | 'min'(클수록 안전한 점수). empty: 창 안에 공시가 없을 때 값."""
    if agg not in ("max", "min"):
        raise ValueError(f"agg must be 'max' or 'min': {agg}")
    reduce = np.nanmax if agg == "max" else np.nanmin
    window = window or config.disclosure_window_months
    available_from = available_from or config.disclosure_available_from
    require_columns(scores, ["asset_id", "available_at", "score_name", "value"], "disclosure_scores")
    s = scores[scores["score_name"] == score_name].copy()
    s[ASSET] = normalize_asset_id(s[ASSET])
    s["u"] = first_usable_month(pd.to_datetime(s["available_at"]), config)
    s["value"] = pd.to_numeric(s["value"], errors="coerce")
    t_no = month_no(panel[DATE]).to_numpy()
    out = np.full(len(panel), float(empty))
    # 종목별로 [t-window+1 .. t] 사이에 처음 사용 가능해진 공시 중 가장 위험한 값
    by_asset = {a: g[["u", "value"]].to_numpy() for a, g in s.groupby(ASSET)}
    assets = panel[ASSET].to_numpy()
    for i in range(len(panel)):
        g = by_asset.get(assets[i])
        if g is None:
            continue
        m = (g[:, 0] <= t_no[i]) & (g[:, 0] > t_no[i] - window)
        if m.any():
            v = g[m, 1].astype(float)
            out[i] = reduce(v) if np.isfinite(v).any() else np.nan
    res = pd.Series(out, index=panel.index)
    return res.where(panel[DATE] >= available_from)


# 팩터 이름 -> (score_name, 집계, 공시 없음 채움값)
# DISC: 데사 팀 확정 방법(인간 라벨 + 문자 n-gram TF-IDF + 다중분류 LR, 기대점수 0~5, 0 = 고위험)
# LLM 직접 채점(DISC_RISK_LLM)은 데사 팀 결정(LLM은 품질검사 보조만)에 따라 삭제
DISCLOSURE_SPECS = {
    "DISC": ("disc", "min", 5.0),
    "DISC_EVENT": ("event", "max", 0.0),
    "DISC_RISK_DICT": ("risk_dict", "max", 0.0),
}
DISCLOSURE_FACTORS = {f: v[0] for f, v in DISCLOSURE_SPECS.items()}


def build_disclosure_factors(panel, external, config: PipelineConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    scores = external.extra["disclosure"]
    out = pd.DataFrame(index=panel.index)
    have = set(scores["score_name"].astype(str))
    for factor, (name, agg, empty) in DISCLOSURE_SPECS.items():
        out[factor] = (disclosure_scores_to_panel(panel, scores, name, config, agg=agg, empty=empty)
                       if name in have else np.nan)
    return out


# ===========================================================================
# 옛 src/factors/registry.py (ExternalData 제외)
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
Builder = Callable[..., pd.DataFrame]


@dataclass(frozen=True)
class FactorSpec:
    name: str
    sign: int                      # 가설 부호: +1 양(+), -1 음(-)
    builder: str                   # BUILDERS 키. 같은 builder의 팩터는 한 번에 계산된다
    requires: tuple = ()           # 필요한 외부자료: fundamentals | daily | market_daily | macro
    group: str = "stock"           # stock | macro | disclosure | aux(기본 실행 제외)
    description: str = ""
    available_from: str | None = None   # 이 월 이전에는 원천이 없음(문서화용, 계산은 builder가 NaN 처리)


REGISTRY: dict[str, FactorSpec] = {}
BUILDERS: dict[str, Builder] = {}


def register_builder(name: str, func: Builder) -> None:
    BUILDERS[name] = func


def register(spec: FactorSpec) -> None:
    if spec.sign not in (1, -1):
        raise ValueError(f"{spec.name}: sign은 +1 또는 -1")
    REGISTRY[spec.name] = spec


def signs(names) -> dict[str, int]:
    return {n: REGISTRY[n].sign for n in names}


def resolve(names=None, available_sources=()) -> tuple[list[str], dict[str, str]]:
    """계산 가능한 팩터 목록과, 건너뛴 팩터 -> 사유를 반환한다."""
    # 기본 실행 = 확정 팩터(aux 제외). aux는 이름을 지정했을 때만 계산
    names = [n for n, s in REGISTRY.items() if s.group != "aux"] if names is None else list(names)
    unknown = [n for n in names if n not in REGISTRY]
    if unknown:
        raise KeyError(f"등록되지 않은 팩터: {unknown}. 등록 목록: {list(REGISTRY)}")
    ok, skipped = [], {}
    for n in names:
        missing = [r for r in REGISTRY[n].requires if r not in available_sources]
        if missing:
            skipped[n] = f"외부자료 없음: {', '.join(missing)}"
        else:
            ok.append(n)
    return ok, skipped


def registry_table() -> pd.DataFrame:
    return pd.DataFrame([
        {"factor": s.name, "sign": s.sign, "group": s.group, "builder": s.builder,
         "requires": ",".join(s.requires) or "-", "description": s.description}
        for s in REGISTRY.values()
    ])


# ===========================================================================
# 옛 src/factors/__init__.py
# ===========================================================================
# 확정 팩터 등록 (중간보고서 부록 A1 가설 부호).
#
# 새 팩터 추가 방법
# 1. builder(panel, external, config) -> DataFrame 작성 (행 t는 t-1월 말까지 정보만)
# 2. register_builder("<builder>", func); register(FactorSpec(...))
# 3. tests/test_leakage.py 가 자동으로 누수 검사 대상에 포함한다.
register_builder("price", build_price_factors)
register_builder("fundamental", build_fundamental_factors)
register_builder("turnover_max", build_turnover_max)
register_builder("beta", build_beta)
register_builder("beta_dg", build_beta_external)
register_builder("ivol", build_ivol)
register_builder("macro", build_macro_factors)
register_builder("disclosure", build_disclosure_factors)

_F = ("fundamentals",)
for spec in [
    FactorSpec("REV", -1, "price", description="단기반전: r_{t-1}"),
    FactorSpec("MOM3", +1, "price", description="3개월 모멘텀 t-3~t-1"),
    FactorSpec("MOM6", +1, "price", description="6개월 모멘텀 t-6~t-1"),
    FactorSpec("MOM12_2", +1, "price", description="12-2 모멘텀 t-12~t-2"),
    FactorSpec("MOM12_6", +1, "price", description="12-6 모멘텀 t-12~t-7"),
    # 진단용 비교(기본 실행 제외): 직전 월을 뺀 단기 모멘텀 (11/11 탐색적 분석)
    FactorSpec("MOM3_S", +1, "price", group="aux", description="3개월 모멘텀 t-3~t-2 (직전 월 제외, 진단용)"),
    FactorSpec("MOM6_S", +1, "price", group="aux", description="6개월 모멘텀 t-6~t-2 (직전 월 제외, 진단용)"),
    FactorSpec("SIZE", -1, "price", description="ln(MC_{t-1})"),
    FactorSpec("BM", +1, "fundamental", _F, description="지배자본 / MC_{t-1}"),
    FactorSpec("EP", +1, "fundamental", _F, description="TTM 지배순이익 / MC_{t-1}"),
    FactorSpec("ROE", +1, "fundamental", _F, description="TTM 지배순이익 / 평균 지배자본"),
    FactorSpec("TURNOVER", -1, "turnover_max", ("daily",), description="Σ 거래량/상장주식수 (t-1월)"),
    FactorSpec("MAX", -1, "turnover_max", ("daily",), description="UpLHR - DownLHR (t-1월)"),
    # 부록 A2 'MAX 두 변수는 별도로 비교' 용 보조 팩터 (기본 실행에서는 제외, --factors 로 지정)
    FactorSpec("UP_LHR", -1, "turnover_max", ("daily",), group="aux", description="상한가 도달일/유효거래일 (t-1월)"),
    FactorSpec("DOWN_LHR", +1, "turnover_max", ("daily",), group="aux",
               description="하한가 도달일/유효거래일 (t-1월). 부호는 MAX=Up-Down 의 음(-) 가설에서 유도"),
    FactorSpec("BETA", +1, "beta", ("daily", "market_daily"), description="CAPM Beta (일별, t-1월 말까지)"),
    FactorSpec("BETA_DG", +1, "beta_dg", ("beta_monthly",),
               description="DataGuide 52주 로그베타 그대로 사용 (월말 m -> t=m+1). 본 연구 Beta 팩터(교수님 확인)"),
    # 2026-11-11 추가 (경영 팀 제안, 중간보고서에서는 Turnover 통제 시 비유의로 제외했던 팩터)
    FactorSpec("IVOL", -1, "ivol", ("ivol_monthly",),
               description="고유변동성: 월 m 일별 FF3 회귀 잔차 표준편차(거래량>0인 날만, 최소 15일, 미달 결측) -> t=m+1"),
    FactorSpec("IR_EXP", -1, "macro", ("macro",), group="macro", description="ΔCD91_{t-1} × β"),
    FactorSpec("FX_EXP", -1, "macro", ("macro",), group="macro", description="ΔlnFX_{t-1} × β"),
    FactorSpec("OIL_EXP", -1, "macro", ("macro",), group="macro", description="ΔlnWTI_{t-1} × β"),
    # 2단계: OpenDART 공시 (disclosure_scores.csv 가 있을 때만). 가설: 위험 높을수록 다음 달 수익률 낮음
    # DISC 는 데사 팀 척도(0 = 고위험, 5 = 위험 신호 없음)라 값이 클수록 안전 -> 가설 부호 +
    FactorSpec("DISC", +1, "disclosure", ("disclosure",), group="disclosure",
               description="공시 위험도 기대점수 Σk·P(k) 0~5 (0 = 고위험), 최근 12개월 최솟값, 공시 없음 5"),
    FactorSpec("DISC_EVENT", -1, "disclosure", ("disclosure",), group="disclosure",
               description="정형 위험 공시 이벤트 (최근 12개월 최댓값, Model B0)"),
    FactorSpec("DISC_RISK_DICT", -1, "disclosure", ("disclosure",), group="disclosure",
               description="사전 기반 공시 위험도 (Model B)"),
]:
    register(spec)

PRICE_FACTORS = ["REV", "MOM3", "MOM6", "MOM12_2", "MOM12_6", "SIZE"]


# 1단계에서 확정(2026-11-12)한 정형 팩터 16개. main.py 기본 실행은 이 목록만 쓴다(모델 A).
# 공시 팩터(DISC 등)는 --add-factors 로 이름을 지정했을 때만 더한다(모델 A+X).
FROZEN_FACTORS = ("REV", "MOM3", "MOM6", "MOM12_2", "MOM12_6", "SIZE", "BM", "EP", "ROE",
                  "TURNOVER", "MAX", "BETA_DG", "IVOL", "IR_EXP", "FX_EXP", "OIL_EXP")


# ===========================================================================
# 옛 src/preprocess.py
# ===========================================================================
# 월별 횡단면 표현(Raw / Rank)과 결측 지시변수.
#
# - 같은 월(date) 횡단면만 쓰므로 시간 방향 누수가 없다 -> 전체 기간에 한 번에 계산해도 된다.
# - 순위·절단은 그 월에 팩터 값이 관측된 모든 종목 기준이다(target 보유 여부로 거르지 않음).
# - 결측은 여기서 채우지 않는다. 대체는 fold 학습 단계(src/model.py)에서 한다.
def winsorize_by_month(x: pd.Series, dates: pd.Series, lower: float, upper: float) -> pd.Series:
    g = x.groupby(dates.values)
    lo = pd.Series(dates.map(g.quantile(lower)).values, index=x.index)
    hi = pd.Series(dates.map(g.quantile(upper)).values, index=x.index)
    return x.clip(lower=lo, upper=hi)


def rank_by_month(x: pd.Series, dates: pd.Series, low: float = -0.5, high: float = 0.5) -> pd.Series:
    """평균순위(동률) -> [low, high] 선형 변환. 관측 1개뿐이면 중앙값."""
    g = x.groupby(dates.values)
    r = g.rank(method="average")
    n = g.transform("count")
    scaled = (r - 1) / (n - 1)
    scaled = scaled.where(n > 1, 0.5)
    return low + (high - low) * scaled


def add_representations(df: pd.DataFrame, factors, config: PipelineConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    out = df.copy()
    new = {}
    for f in factors:
        x = out[BASE_PREFIX + f].replace([np.inf, -np.inf], np.nan)
        new[RAW_PREFIX + f] = winsorize_by_month(x, out[DATE], config.winsor_lower, config.winsor_upper)
        new[RANK_PREFIX + f] = rank_by_month(x, out[DATE], config.rank_low, config.rank_high)
        if config.add_missing_flags:
            new[MISS_PREFIX + f] = x.isna().astype(float)
    return pd.concat([out, pd.DataFrame(new, index=out.index)], axis=1)


def feature_columns(df: pd.DataFrame, representation: str, factors=None, with_missing_flags: bool = False) -> list[str]:
    prefix = {"raw": RAW_PREFIX, "rank": RANK_PREFIX}[representation]
    cols = [c for c in df.columns if c.startswith(prefix)]
    if factors is not None:
        cols = [prefix + f for f in factors if prefix + f in df.columns]
    if with_missing_flags:
        names = [c[len(prefix):] for c in cols]
        cols += [MISS_PREFIX + n for n in names if MISS_PREFIX + n in df.columns]
    return cols


# ===========================================================================
# 옛 src/pipeline.py (FeatureInfo, build_feature_table, compute_base_factors)
# ===========================================================================
# 팩터 데이터 처리 -> 모델 입력까지의 파이프라인.
#
# panel = load_data("data/raw")
# external = load_external("data/external/standard")      # 없는 자료는 자동으로 건너뜀
# feat, info = build_feature_table(panel, external)
# for fold in get_folds("3fold"):
#     data = split_fold(feat, fold, feature_columns(feat, "rank"))
#     ...
@dataclass
class FeatureInfo:
    computed: list[str]
    skipped: dict[str, str]
    config: dict
    notes: list[str] = field(default_factory=list)


def compute_base_factors(panel: pd.DataFrame, external: ExternalData | None = None, factors=None,
                         config: PipelineConfig = DEFAULT_CONFIG) -> tuple[pd.DataFrame, FeatureInfo]:
    external = external or ExternalData()
    names, skipped = resolve(factors, external.available())
    builders = list(dict.fromkeys(REGISTRY[n].builder for n in names))
    parts = []
    for b in builders:
        res = BUILDERS[b](panel, external, config)
        if not res.index.equals(panel.index):
            raise ValueError(f"builder '{b}'가 panel과 다른 index를 반환했습니다.")
        parts.append(res[[c for c in res.columns if c in names]])
    base = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=panel.index)
    base = base[names].add_prefix(BASE_PREFIX)
    notes = []
    if "TURNOVER" in names and external.daily is not None and "shares" not in external.daily:
        notes.append("TURNOVER: 일별 상장주식수가 없어 월말 raw_shares로 근사")
    if "MAX" in names and external.daily is not None and not {"upper_hit", "lower_hit"} <= set(external.daily):
        notes.append("MAX: 상하한가 플래그가 없어 수익률·가격제한폭으로 근사 판정")
    return base, FeatureInfo(names, skipped, config.to_dict(), notes)


def build_feature_table(panel: pd.DataFrame, external: ExternalData | None = None, factors=None,
                        config: PipelineConfig = DEFAULT_CONFIG, verbose: bool = True
                        ) -> tuple[pd.DataFrame, FeatureInfo]:
    """panel(load_data 출력) -> 기본 컬럼 + x_<factor> + f_raw_<factor> + f_rank_<factor>."""
    base, info = compute_base_factors(panel, external, factors, config)
    df = pd.concat([panel[BASE_COLUMNS], base], axis=1)
    df = add_representations(df, info.computed, config)
    if verbose:
        print(f"[features] 계산: {info.computed}")
        for k, v in info.skipped.items():
            print(f"[features] 건너뜀 {k}: {v}")
        for n in info.notes:
            print(f"[features] 주의 {n}")
    return df, info


# ===========================================================================
# 옛 src/features.py
# ===========================================================================
def make_features(df: pd.DataFrame, external: ExternalData | None = None, factors=None,
                  config: PipelineConfig = DEFAULT_CONFIG, verbose: bool = False) -> pd.DataFrame:
    """README 인터페이스 ``feature_df = make_features(df)`` 유지.

    - 입력: load_data() 출력 (월 x 종목 전체 격자, asset_id·date 정렬)
    - 출력: 기본 컬럼 + x_<factor>(변환 전) + f_raw_<factor> + f_rank_<factor>
    - 행 t의 feature는 t-1월 말까지 관측 가능한 정보만 사용한다 (tests/test_leakage.py로 검사)
    - external이 없으면 교수님 자료만으로 계산 가능한 가격 팩터만 만든다.
    자세한 결과(건너뛴 팩터 등)가 필요하면 src.pipeline.build_feature_table을 쓴다.
    """
    feat, _ = build_feature_table(df, external, factors, config, verbose=verbose)
    return feat


# ===========================================================================
# 옛 src/reports.py
# ===========================================================================
# 데이터 점검 리포트: 커버리지(매핑·누락)와 가공본 대조.
def coverage_report(df: pd.DataFrame, factors, periods=("train",)) -> dict[str, pd.DataFrame]:
    """target이 있는 (종목, 월) 중 각 팩터 값이 있는 비율.

    반환: {'by_month': 월 x 팩터, 'by_year': 연 x 팩터, 'overall': 팩터별 요약}
    """
    d = df[df[PERIOD].isin(periods) & df[TARGET].notna()]
    cols = [BASE_PREFIX + f for f in factors]
    have = d[cols].notna().rename(columns=lambda c: c[len(BASE_PREFIX):])
    by_month = have.groupby(d[DATE].values).mean()
    by_month.insert(0, "n_assets", d.groupby(DATE).size().values)
    by_year = have.groupby(d[DATE].str[:4].values).mean()
    first = {f: (d.loc[have[f].values, DATE].min() if have[f].any() else None) for f in have.columns}
    overall = pd.DataFrame({"coverage": have.mean(), "first_month": pd.Series(first)})
    return {"by_month": by_month, "by_year": by_year, "overall": overall}


def mapping_report(panel: pd.DataFrame, external_ids: pd.Series, source: str) -> pd.DataFrame:
    """교수님 유니버스 종목 중 외부자료에 등장하는 종목 비율과 누락 목록."""
    universe = set(panel.loc[panel[TARGET].notna(), ASSET])
    ext = set(external_ids.dropna().astype(str))
    missing = sorted(universe - ext)
    extra = len(ext - universe)
    print(f"[{source}] 유니버스 {len(universe)}종목 중 {len(universe) - len(missing)} 매핑, "
          f"누락 {len(missing)}, 유니버스 밖 코드 {extra}")
    return pd.DataFrame({ASSET: missing, "source": source, "reason": "외부자료에 코드 없음"})


def reconcile(auto: pd.DataFrame, reference: pd.DataFrame, keys, value_cols,
              rtol: float = 1e-6, atol: float = 1e-9) -> tuple[pd.DataFrame, pd.DataFrame]:
    """자동화 결과와 경영학우 가공본(기준값) 대조.

    반환 (summary, mismatches). mismatches의 kind: only_auto | only_reference | value_diff | nan_mismatch
    """
    keys = list(keys)
    a = auto[keys + list(value_cols)]
    r = reference[keys + list(value_cols)]
    m = a.merge(r, on=keys, how="outer", suffixes=("_auto", "_ref"), indicator=True)
    rows, bad = [], []
    for c in value_cols:
        both = m["_merge"] == "both"
        va, vr = m[c + "_auto"], m[c + "_ref"]
        nan_mis = both & (va.isna() != vr.isna())
        close = np.isclose(va.astype(float), vr.astype(float), rtol=rtol, atol=atol)
        val_mis = both & va.notna() & vr.notna() & ~close
        rows.append({"column": c, "n_both": int(both.sum()),
                     "match_rate": 1 - (nan_mis | val_mis).sum() / max(int(both.sum()), 1),
                     "value_diff": int(val_mis.sum()), "nan_mismatch": int(nan_mis.sum())})
        for kind, mask in (("value_diff", val_mis), ("nan_mismatch", nan_mis)):
            x = m.loc[mask, keys + [c + "_auto", c + "_ref"]].rename(
                columns={c + "_auto": "auto", c + "_ref": "reference"})
            bad.append(x.assign(column=c, kind=kind))
    for kind, flag in (("only_auto", "left_only"), ("only_reference", "right_only")):
        bad.append(m.loc[m["_merge"] == flag, keys].assign(kind=kind))
    summary = pd.DataFrame(rows)
    summary.attrs["only_auto"] = int((m["_merge"] == "left_only").sum())
    summary.attrs["only_reference"] = int((m["_merge"] == "right_only").sum())
    return summary, pd.concat(bad, ignore_index=True)
