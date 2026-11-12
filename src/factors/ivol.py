"""IVOL: 고유변동성 (2026-11-11 경영 팀 제안으로 추가).

정의 (Ang et al. 방식, 경영 팀 제공 'IVOL 논문 기반 회귀식' 문서 기준)
  월 m 일별 FF3 회귀  R_i,d − Rf,d = α + β_M(R_M,d − Rf,d) + β_S SMB_d + β_H HML_d + ε_i,d
  IVOL_i,m = 잔차 표본표준편차. 그 종목의 거래량 > 0인 날만 쓰고, 15일 미만이면 결측
  (확정 규칙 2026-11-12, 경영 팀 합의: Beta·MAX·Turnover의 '유효 거래일' 원칙과 같음)
  행 t(예측 대상 월)에는 월 m = t−1 값을 붙인다 -> t−1월 말까지의 정보만 사용.
계산은 src.ingest.ivol_build 가 표준 파일 ivol_monthly.csv 로 미리 해 둔다.
가설 부호: 음(−). 고유변동성이 높은 종목의 다음 달 수익률이 낮다(Ang et al. 2006).
"""
from __future__ import annotations

import pandas as pd

from src.config import DEFAULT_CONFIG, PipelineConfig
from src.factors.daily import _attach_next_month
from src.schema import ASSET, month_no, normalize_asset_id, require_columns


def build_ivol(panel: pd.DataFrame, external, config: PipelineConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    v = external.extra["ivol_monthly"].copy()
    require_columns(v, ["date", "asset_id", "ivol"], "ivol_monthly")
    v[ASSET] = normalize_asset_id(v[ASSET])
    v["m_no"] = month_no(v["date"].astype(str).str[:7])
    v["IVOL"] = pd.to_numeric(v["ivol"], errors="coerce")
    if v.duplicated([ASSET, "m_no"]).any():
        raise ValueError("ivol_monthly: (asset_id, 월) 중복")
    return _attach_next_month(panel, v, ["IVOL"])
