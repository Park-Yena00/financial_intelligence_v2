"""월별 횡단면 표현(Raw / Rank)과 결측 지시변수.

- 같은 월(date) 횡단면만 쓰므로 시간 방향 누수가 없다 -> 전체 기간에 한 번에 계산해도 된다.
- 순위·절단은 그 월에 팩터 값이 관측된 모든 종목 기준이다(target 보유 여부로 거르지 않음).
- 결측은 여기서 채우지 않는다. 대체는 fold 학습 단계(src/model.py)에서 한다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG, PipelineConfig
from src.schema import BASE_PREFIX, DATE, MISS_PREFIX, RANK_PREFIX, RAW_PREFIX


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
