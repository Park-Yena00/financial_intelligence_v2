"""NEWF 재무 파생변수: gpa, accruals, cfp (2026-11-28, 규칙: docs/PIPELINE.md 'NEWF', '팀 결정 2026-11-28').

- gpa      = 매출총이익(TTM) / 자산총계
- accruals = (영업이익(TTM) − 영업활동현금흐름(TTM)) / 자산총계
- cfp      = 영업활동현금흐름(TTM) / t−1월 말 시가총액
TTM = 단독분기 4개(회계기간 말이 3개월씩 이어지는 분기) 합. 자산총계는 공시된 최근 분기 잔액.
공시일은 모두 자본총계 발표일(AvailableAtE). 각 구성값을 공시일 기준으로 따로 붙인다(기존 E/P·ROE와 같은 방식).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG, PipelineConfig
from src.factors.fundamental import _to_panel, prepare_fundamentals, stock_item, ttm_flow
from src.ingest.dataguide_build import _quarter_frame, fiscal_year_end_from_lag
from src.schema import ASSET, RAW_MCAP

CUT = pd.Timestamp(__import__("os").environ.get("TEAM08_DATA_END", "2022-01-01"))   # 자료 끝 (S10에서만 2026-01-01)


def fund_records(gp: pd.DataFrame, oi: pd.DataFrame, cf: pd.DataFrame, tassets: pd.DataFrame,
                 equity_all: pd.DataFrame, avail_e: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """월별 DataGuide 행(분기 값 반복) -> 표준 재무 레코드. 결산월은 기존과 같이 자본총계 발표 간격으로 추정."""
    fy = fiscal_year_end_from_lag(equity_all, avail_e)
    parts, stats = [], {}
    for item, v, cum in (("gp", gp, False), ("oi", oi, False), ("cfo", cf, False), ("total_assets", tassets, True)):
        r, st = _quarter_frame(v, avail_e, item, 1e3, annual=False, fy_end_month=fy)
        r["is_cumulative"] = cum            # 손익·현금흐름은 단독분기, 자산총계는 잔액
        r["basis"] = "primary"              # NFS-IFRS(M) = 주재무제표
        parts.append(r); stats[item] = st
    rec = pd.concat(parts, ignore_index=True)
    late = pd.to_datetime(rec["available_at"], errors="coerce") >= CUT
    stats["dropped_available_ge_2022"] = int(late.sum())
    return rec[~late].reset_index(drop=True), stats


def build_fund_newf(panel: pd.DataFrame, rec: pd.DataFrame, config: PipelineConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fund = prepare_fundamentals(rec, config)
    gp = _to_panel(panel, ttm_flow(fund, "gp"), config)
    oi = _to_panel(panel, ttm_flow(fund, "oi"), config)
    cfo = _to_panel(panel, ttm_flow(fund, "cfo"), config)
    ta = _to_panel(panel, stock_item(fund, "total_assets"), config)
    ta = ta.where(ta > 0)
    mcap_lag = panel.groupby(panel[ASSET].values)[RAW_MCAP].shift(1)
    mcap_lag = mcap_lag.where(mcap_lag > 0)
    out = pd.DataFrame(index=panel.index)
    out["gpa"] = gp / ta
    out["accruals"] = (oi - cfo) / ta
    out["cfp"] = cfo / mcap_lag
    return out.replace([np.inf, -np.inf], np.nan)


FUND_COLS = ["gpa", "accruals", "cfp"]
