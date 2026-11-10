"""일별 자료 기반 팩터: Turnover, MAX(UpLHR - DownLHR), CAPM Beta (부록 A2).

월 m의 일별 자료로 만든 값은 target 월 t = m + 1 행에 붙는다 (t-1월 말까지 관측 완료).

- Turnover_t = Σ_{d∈t-1} 거래량_d / 상장주식수_d
  (일별 shares가 없으면 t-1월 말 raw_shares로 근사. 근사 여부는 build 결과 info에 기록)
- MAX_t = UpLHR - DownLHR,  LHR = 상(하)한가 도달 일수 / 유효 거래일수 (t-1월)
  상하한가 플래그(upper_hit/lower_hit)가 있으면 그것을 쓰고, 없으면 raw_ret(없으면 ret)이
  가격제한폭(2015-06-15 이전 ±15%, 이후 ±30%) - 허용오차 이상인지로 근사 판정한다.
- Beta_t = Cov(R_i - R_f, R_m - R_f) / Var(R_m - R_f), t-1월 말까지 beta_window_months 개월 일별 자료
  최소 공통 관측일 beta_min_days 미만이면 NaN.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG, PipelineConfig
from src.schema import (ASSET, DAILY_REQUIRED, DATE, RAW_SHARES, month_no,
                        normalize_asset_id, require_columns, to_bool)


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
