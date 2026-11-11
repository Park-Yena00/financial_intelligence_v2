"""교수님 제공 월별 자료만으로 계산하는 가격 팩터 (부록 A2).

행 t(예측 대상 월)의 값은 t-1월 말까지의 수익률·시가총액만 사용한다.
모멘텀은 구간 내 모든 월 수익률이 관측될 때만 계산한다(0으로 채우지 않음).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.schema import ASSET, DATE, RAW_MCAP, TARGET, month_no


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
