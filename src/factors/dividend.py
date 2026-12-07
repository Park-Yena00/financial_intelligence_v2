"""S2 보완 (나) 배당 팩터 9개 (2026-12-01, 규칙: docs/PIPELINE.md 'S2 보완', 계획서 3절).

DataGuide 배당 자료의 월 행은 '그 달이 속한 회계 분기'의 값이다(확정·공시 시점이 아님).
그래서 기존 재무 팩터와 같이 회계 분기 단독 레코드 + 공시일(AvailableAtE)로 바꾸고,
예측월 t에는 t−1월 말까지 공시된 분기만 쓴다(first_usable_month 규칙, 18개월 초과 결측).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG, PipelineConfig
from src.factors.fundamental import _to_panel, prepare_fundamentals, stock_item
from src.ingest.dataguide_build import _quarter_frame, fiscal_year_end_from_lag
from src.schema import ASSET, DATE

CUT = pd.Timestamp(__import__("os").environ.get("TEAM08_DATA_END", "2022-01-01"))   # 자료 끝 (S10에서만 2026-01-01)
DIV_COLS = ["DY", "DY_Z3Y", "DPS_G", "DIV_EQ", "DIV_STREAK", "DIV_PAYER", "PAYOUT", "PAYOUT_D3Y", "SUST_DIV"]
DIV_SIGN = {"DY": 1, "DY_Z3Y": 1, "DPS_G": 1, "DIV_EQ": -1, "DIV_STREAK": 1, "DIV_PAYER": 1, "PAYOUT": 1,
            "PAYOUT_D3Y": 1, "SUST_DIV": 1}


def div_records(dps, dividend, ni, equity_all, avail_e, fy: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """월별 DataGuide(분기 값 반복) → 표준 레코드. 공시일은 모두 자본총계 발표일(팀 결정 11/28).

    결산월(fy)은 종목 고정 속성으로 Train 전체(~2021)의 공시 간격에서 추정한다(기존 재무 팩터와 동일).
    긴 동일값 구간은 앞에서부터 잘라(chunk_from="start") 이후 달 값이 과거 레코드를 바꾸지 않게 한다.
    """
    fy = fiscal_year_end_from_lag(equity_all, avail_e) if fy is None else fy
    parts, stats = [], {}
    for item, v, scale, cum in (("dps", dps, 1.0, False), ("dividend", dividend, 1e3, False),
                                ("ni_parent", ni, 1e3, False), ("equity_parent", equity_all, 1e3, True)):
        r, st = _quarter_frame(v, avail_e, item, scale, annual=False, fy_end_month=fy, chunk_from="start")
        r["is_cumulative"] = cum
        r["basis"] = "primary"
        parts.append(r); stats[item] = st
    rec = pd.concat(parts, ignore_index=True)
    late = pd.to_datetime(rec["available_at"], errors="coerce") >= CUT
    stats["dropped_available_ge_2022"] = int(late.sum())
    return rec[~late].reset_index(drop=True), stats


def rolling_quarters(fund: pd.DataFrame, item: str, k: int, how: str = "sum", shift_q: int = 0) -> pd.DataFrame:
    """회계기간 말이 3개월씩 이어지는 단독분기 k개 집계. shift_q>0이면 그만큼 앞선 분기 묶음(예: 4 = 1년 전 LTM).

    공시일 = 묶음에 든 분기 공시일과 '현재 분기' 공시일 중 최댓값(현재 분기가 공시돼야 이 값을 안다).
    """
    x = fund[fund["item"] == item][[ASSET, "period_end", "value", "available_at"]].copy()
    x["pe_no"] = x["period_end"].dt.year * 12 + x["period_end"].dt.month - 1
    acc = x[[ASSET, "pe_no", "period_end", "available_at"]].rename(columns={"available_at": "a_cur"})
    vals, avs = [], ["a_cur"]
    for j in range(shift_q, shift_q + k):
        lag = x[[ASSET, "pe_no", "value", "available_at"]].assign(pe_no=x["pe_no"] + 3 * j) \
            .rename(columns={"value": f"v{j}", "available_at": f"a{j}"})
        acc = acc.merge(lag, on=[ASSET, "pe_no"], how="left")
        vals.append(f"v{j}"); avs.append(f"a{j}")
    V = acc[vals]
    if how == "sum":
        acc["value"] = V.sum(axis=1, min_count=k)
    elif how == "countpos":
        acc["value"] = (V > 0).sum(axis=1).where(V.notna().all(axis=1))
    else:
        raise ValueError(how)
    acc["available_at"] = acc[avs].max(axis=1)
    return acc[[ASSET, "period_end", "value", "available_at"]].dropna(subset=["value"])


def month_end_price(close_adj: pd.DataFrame, panel: pd.DataFrame) -> pd.Series:
    """t−1월 마지막 거래일 수정종가 → 예측월 t 행."""
    me = close_adj.groupby(close_adj.index.to_period("M")).last()
    me.index = (me.index + 1).strftime("%Y-%m")
    long = me.stack().rename("p").reset_index()
    long.columns = [DATE, ASSET, "p"]
    long[ASSET] = long[ASSET].str[1:]
    m = panel[[DATE, ASSET]].merge(long, on=[DATE, ASSET], how="left")
    return pd.Series(m["p"].to_numpy(), index=panel.index)


def _past_stats(s: pd.Series, panel: pd.DataFrame, window=36, min_periods=24):
    """종목별 t−window..t−1 평균·표준편차 (현재 달 제외)."""
    d = pd.DataFrame({"a": panel[ASSET].values, "d": panel[DATE].values, "v": s.values}, index=panel.index)
    d = d.sort_values(["a", "d"])
    g = d.groupby("a")["v"]
    mu = g.transform(lambda v: v.shift(1).rolling(window, min_periods=min_periods).mean())
    sd = g.transform(lambda v: v.shift(1).rolling(window, min_periods=min_periods).std())
    return mu.reindex(panel.index), sd.reindex(panel.index)


def _pct_by_month(s: pd.Series, dates: pd.Series) -> pd.Series:
    r = s.groupby(dates.values).rank(method="average")
    n = s.notna().groupby(dates.values).transform("sum")
    return ((r - 1) / (n - 1)).where(n > 1)


def build_div_factors(panel: pd.DataFrame, rec: pd.DataFrame, close_adj: pd.DataFrame,
                      config: PipelineConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fund = prepare_fundamentals(rec, config)
    P = lambda r: _to_panel(panel, r, config)
    dps_ltm = P(rolling_quarters(fund, "dps", 4))
    dps_ltm_1y = P(rolling_quarters(fund, "dps", 4, shift_q=4))
    div_ltm = P(rolling_quarters(fund, "dividend", 4))
    ni_ltm = P(rolling_quarters(fund, "ni_parent", 4))
    streak = P(rolling_quarters(fund, "dps", 12, how="countpos"))
    eq = P(stock_item(fund, "equity_parent"))
    price = month_end_price(close_adj, panel).where(lambda v: v > 0)

    out = pd.DataFrame(index=panel.index)
    out["DY"] = dps_ltm / price
    mu, sd = _past_stats(out["DY"], panel)
    out["DY_Z3Y"] = ((out["DY"] - mu) / sd.where(sd > 0))
    g = dps_ltm / dps_ltm_1y - 1
    g = g.where(dps_ltm_1y > 0, np.where(dps_ltm > 0, 2.0, 0.0))
    out["DPS_G"] = g.where(dps_ltm.notna() & dps_ltm_1y.notna()).clip(-1.0, 2.0)
    out["DIV_EQ"] = div_ltm / eq.where(eq > 0)
    out["DIV_STREAK"] = streak
    out["DIV_PAYER"] = (dps_ltm > 0).astype(float).where(dps_ltm.notna())
    payout = div_ltm / ni_ltm.where(ni_ltm > 0)
    out["PAYOUT"] = payout
    pm, _ = _past_stats(payout, panel)
    out["PAYOUT_D3Y"] = payout - pm
    pay_s = payout.where(ni_ltm > 0, np.where(div_ltm > 0, 1.0, 0.0)).where(div_ltm.notna() & ni_ltm.notna())
    out["SUST_DIV"] = _pct_by_month(out["DY"], panel[DATE]) * (1 - pay_s.clip(0, 1))
    return out.replace([np.inf, -np.inf], np.nan)
