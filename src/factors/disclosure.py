"""2단계(OpenDART 공시 위험도) 팩터 연결부.

표준 형식 data/external/standard/disclosure_scores.csv
  asset_id     6자리 종목코드
  available_at 공시 접수일(rcept_dt, YYYY-MM-DD). 이 날짜 기준으로만 사용한다
  score_name   점수 이름 (disc, event, risk_dict)
  value        점수. disc = 데사 팀 TF-IDF·로지스틱 회귀 기대점수 Σk·P(k), 0~5
               (데사 확정 척도: 0 = 높은 위험, 5 = 뚜렷한 위험 신호 없음 → 값이 클수록 안전)
               0벡터 등으로 유효한 추정이 어려운 문맥은 NaN (위험도 0점과 구분)
  rcept_no     (선택) 공시 접수번호 — 근거 추적용

규칙
- 행 t에는 available_at <= t-1월 말(월말 당일 공시는 한 달 더 지연)인 공시만 쓴다 (src/asof.first_usable_month).
- 같은 종목·점수에 대해 최근 config.disclosure_window_months 개월 안에 공개된 공시들 중 '가장 위험한 값'을 쓴다
  (위험 공시가 하나라도 있으면 위험으로 본다). 점수 방향에 따라
    disc (클수록 안전)          -> 최솟값, 창 안에 공시가 없으면 5(뚜렷한 위험 신호 없음)
    event·risk_dict (클수록 위험) -> 최댓값, 창 안에 공시가 없으면 0
  창 안 공시가 모두 NaN(유효 추정 불가)이면 NaN. 원천 자체가 없는 기간(available_from 이전)도 NaN.
- 집계 함수·창 길이·공시 없음 채움값은 DRAFT (데사 팀 확정 대기, DISCLOSURE_SPECS 에서 변경).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.asof import first_usable_month
from src.config import DEFAULT_CONFIG, PipelineConfig
from src.schema import ASSET, DATE, month_no, normalize_asset_id, require_columns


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
