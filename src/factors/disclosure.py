"""2단계(OpenDART 공시 위험도) 팩터 연결부.

표준 형식 data/external/standard/disclosure_scores.csv
  asset_id     6자리 종목코드
  available_at 공시 접수일(rcept_dt, YYYY-MM-DD). 이 날짜 기준으로만 사용한다
  score_name   점수 이름 (예: risk_llm, risk_dict, event_any)
  value        점수 (예: LLM 위험도 0~4, 사전 기반 위험 비중, 이벤트 더미)
  rcept_no     (선택) 공시 접수번호 — 근거 추적용

규칙
- 행 t에는 available_at <= t-1월 말(월말 당일 공시는 한 달 더 지연)인 공시만 쓴다 (src/asof.first_usable_month).
- 같은 종목·점수에 대해 최근 config.disclosure_window_months 개월 안에 공개된 공시들의 '최댓값'을 쓴다
  (위험 공시가 하나라도 있으면 위험으로 본다; 집계 방식은 DRAFT, 팀 확정 필요).
- 창 안에 공시가 없으면 0(위험 공시 없음)으로 둔다. 원천 자체가 없는 기간(available_from 이전)은 NaN.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.asof import first_usable_month
from src.config import DEFAULT_CONFIG, PipelineConfig
from src.schema import ASSET, DATE, month_no, normalize_asset_id, require_columns



def disclosure_scores_to_panel(panel: pd.DataFrame, scores: pd.DataFrame, score_name: str,
                               config: PipelineConfig = DEFAULT_CONFIG,
                               window: int | None = None, available_from: str | None = None) -> pd.Series:
    window = window or config.disclosure_window_months
    available_from = available_from or config.disclosure_available_from
    require_columns(scores, ["asset_id", "available_at", "score_name", "value"], "disclosure_scores")
    s = scores[scores["score_name"] == score_name].copy()
    s[ASSET] = normalize_asset_id(s[ASSET])
    s["u"] = first_usable_month(pd.to_datetime(s["available_at"]), config)
    s["value"] = pd.to_numeric(s["value"], errors="coerce")
    t_no = month_no(panel[DATE]).to_numpy()
    out = np.zeros(len(panel))
    # 종목별로 [t-window+1 .. t] 사이에 처음 사용 가능해진 공시의 최댓값
    by_asset = {a: g[["u", "value"]].to_numpy() for a, g in s.groupby(ASSET)}
    assets = panel[ASSET].to_numpy()
    for i in range(len(panel)):
        g = by_asset.get(assets[i])
        if g is None:
            continue
        m = (g[:, 0] <= t_no[i]) & (g[:, 0] > t_no[i] - window)
        if m.any():
            out[i] = np.nanmax(g[m, 1])
    res = pd.Series(out, index=panel.index)
    return res.where(panel[DATE] >= available_from)


# 팩터 이름 -> score_name (연구설계 Model B/C 와 정형 이벤트 B0)
DISCLOSURE_FACTORS = {"DISC_EVENT": "event", "DISC_RISK_DICT": "risk_dict", "DISC_RISK_LLM": "risk_llm"}


def build_disclosure_factors(panel, external, config: PipelineConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    scores = external.extra["disclosure"]
    out = pd.DataFrame(index=panel.index)
    have = set(scores["score_name"].astype(str))
    for factor, name in DISCLOSURE_FACTORS.items():
        out[factor] = disclosure_scores_to_panel(panel, scores, name, config) if name in have else np.nan
    return out
