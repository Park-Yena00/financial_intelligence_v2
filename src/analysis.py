"""4단계 상호작용 분석: Fama-MacBeth 회귀.

    r_{i,t} = a_t + Σ b_{k,t} x_{k,i,t} + Σ c_{j,t} (x_a × x_b)_{i,t} + e
x 는 월별 횡단면 rank(가설 부호 정렬 안 함, [-0.5, 0.5]). 월별 계수의 평균과 Newey-West t.
예) 단기반전 × 공시 위험: fama_macbeth(feat, ["REV", "DISC_RISK_LLM"], [("REV", "DISC_RISK_LLM")])
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG
from src.evaluation import newey_west_tstat
from src.schema import DATE, RANK_PREFIX, TARGET


def fama_macbeth(feat: pd.DataFrame, factors, interactions=(), period: str = "train",
                 start: str | None = None, end: str | None = None, min_obs: int = 50) -> pd.DataFrame:
    d = feat[(feat["period"] == period) & feat[TARGET].notna()].copy()
    if start:
        d = d[d[DATE] >= start]
    if end:
        d = d[d[DATE] <= end]
    names = list(factors) + [f"{a}x{b}" for a, b in interactions]
    for a, b in interactions:
        d[f"{a}x{b}"] = d[RANK_PREFIX + a] * d[RANK_PREFIX + b]
    X_cols = [RANK_PREFIX + f for f in factors] + [f"{a}x{b}" for a, b in interactions]
    coefs = []
    for m, g in d.groupby(DATE):
        g = g.dropna(subset=X_cols)
        if len(g) < min_obs:
            continue
        X = np.column_stack([np.ones(len(g)), g[X_cols].to_numpy()])
        beta, *_ = np.linalg.lstsq(X, g[TARGET].to_numpy(), rcond=None)
        coefs.append([m, *beta[1:]])
    c = pd.DataFrame(coefs, columns=[DATE, *names]).set_index(DATE)
    return pd.DataFrame({"mean_coef": c.mean(), "t_nw": [newey_west_tstat(c[n].values, DEFAULT_CONFIG.newey_west_lags)
                                                        for n in names], "n_months": len(c)})
