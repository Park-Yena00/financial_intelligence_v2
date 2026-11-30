"""월별 Spearman IC와 요약·비교 통계.

- IC가 정의되지 않는 월(유효 종목 부족, 상수 예측, 상수 정답)은 0으로 채우지 않고
  status로 사유를 남긴다. 월평균 산출 시 처리 방식은 공식 채점 규칙에 맞춰 summarize_ic에서 선택.
- 모델 간 비교는 같은 월 집합에서 월별 IC 차이의 평균과 Newey-West t값으로 보고한다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.data_loader import DEFAULT_CONFIG


# ===========================================================================
# 옛 src/evaluation.py
# ===========================================================================
def calculate_monthly_ic(
    df: pd.DataFrame,
    *,
    date_col: str = "date",
    target_col: str = "target",
    prediction_col: str = "prediction",
    min_assets: int | None = None,
) -> pd.DataFrame:
    """목표 월별 Spearman IC. 반환 컬럼: date, ic, n_obs, status."""
    if min_assets is None:
        min_assets = DEFAULT_CONFIG.ic_min_assets
    work = df[[date_col, target_col, prediction_col]].replace([np.inf, -np.inf], np.nan).dropna()
    rows = []
    for d, g in work.groupby(date_col, sort=True):
        n = len(g)
        if n < min_assets:
            rows.append((d, np.nan, n, "too_few_assets"))
        elif g[prediction_col].nunique() < 2:
            rows.append((d, np.nan, n, "constant_prediction"))
        elif g[target_col].nunique() < 2:
            rows.append((d, np.nan, n, "constant_target"))
        else:
            rows.append((d, spearmanr(g[target_col], g[prediction_col]).statistic, n, "ok"))
    return pd.DataFrame(rows, columns=[date_col, "ic", "n_obs", "status"])


def newey_west_tstat(x: np.ndarray, lags: int) -> float:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 3:
        return np.nan
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return x.mean() / np.sqrt(s / n) if s > 0 else np.nan


def summarize_ic(monthly_ic: pd.DataFrame, undefined: str = "drop", lags: int | None = None) -> dict:
    """undefined: 'drop'(정의 안 된 월 제외) | 'zero'(0 처리; 공식 규칙이 그렇다면만 사용)."""
    lags = DEFAULT_CONFIG.newey_west_lags if lags is None else lags
    ic = monthly_ic["ic"]
    ic = ic.fillna(0.0) if undefined == "zero" else ic.dropna()
    return {
        "mean_ic": ic.mean(), "std_ic": ic.std(ddof=1),
        "icir": ic.mean() / ic.std(ddof=1) if ic.std(ddof=1) > 0 else np.nan,
        "t_nw": newey_west_tstat(ic.values, lags), "pos_ratio": (ic > 0).mean(),
        "n_months": int(len(ic)), "n_undefined": int(monthly_ic["ic"].isna().sum()),
    }


def compare_ic(ic_a: pd.DataFrame, ic_b: pd.DataFrame, date_col: str = "date", lags: int | None = None) -> dict:
    """같은 월 집합에서 (A - B) 월별 IC 차이의 평균과 Newey-West t."""
    lags = DEFAULT_CONFIG.newey_west_lags if lags is None else lags
    m = ic_a[[date_col, "ic"]].merge(ic_b[[date_col, "ic"]], on=date_col, suffixes=("_a", "_b")).dropna()
    diff = (m["ic_a"] - m["ic_b"]).values
    return {"mean_diff": float(diff.mean()) if len(diff) else np.nan,
            "t_nw": newey_west_tstat(diff, lags), "n_common_months": int(len(diff))}
