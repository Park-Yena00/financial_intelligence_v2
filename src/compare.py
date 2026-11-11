"""실험 비교 도구 (1단계 학습창 비교, 제도 변화 전후 팩터 IC).

    # 두 실행 결과 폴더의 같은 모델 월별 IC 차이 (같은 월 집합, Newey-West)
    python -m src.compare runs outputs/x/window_1A_... outputs/x/window_1B_...

    # 팩터별 월별 IC를 2015-06 가격제한폭 확대 전후로 나눠 비교 (train 구간만, 2015-06 제외)
    # 차이 검정은 Newey-West t(주), Welch t(참고), 15개 팩터 동시 검정은 Holm 보정 p
    python -m src.compare regime --split 2015-06
    python -m src.compare regime --split 2015-06 --pre-start 2012-06 --post-end 2018-06   # 전후 36개월 대칭 창
    python -m src.compare regime --split 2011-06 --pre-start 2008-06 --post-end 2014-06   # 위약(placebo) 시점
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.config import DEFAULT_CONFIG
from src.evaluation import calculate_monthly_ic, compare_ic, newey_west_tstat, summarize_ic
from src.factors import signs
from src.schema import ASSET, DATE, RANK_PREFIX, TARGET


def compare_runs(run_a: str | Path, run_b: str | Path) -> pd.DataFrame:
    a = pd.read_csv(Path(run_a) / "monthly_ic.csv")
    b = pd.read_csv(Path(run_b) / "monthly_ic.csv")
    rows = []
    for model in sorted(set(a["model"]) & set(b["model"])):
        r = compare_ic(a[a["model"] == model], b[b["model"] == model], lags=DEFAULT_CONFIG.newey_west_lags)
        rows.append({"model": model, "A": Path(run_a).name, "B": Path(run_b).name,
                     "mean_ic_A": a.loc[a["model"] == model, "ic"].mean(),
                     "mean_ic_B": b.loc[b["model"] == model, "ic"].mean(), **r})
    return pd.DataFrame(rows)


def hac_mean_diff(y, post, lags: int) -> dict:
    """y_t = a + b·post_t + e_t 를 OLS로 추정하고 b(= 후 평균 − 전 평균)의 Newey-West(Bartlett) 표준오차.

    월별 IC의 자기상관을 반영한다. y·post는 시간 순서대로 정렬된 1차원 배열(결측 월은 미리 제외).
    """
    y = np.asarray(y, float)
    d = np.asarray(post, float)
    X = np.column_stack([np.ones_like(d), d])
    n = len(y)
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    e = y - X @ beta
    u = X * e[:, None]
    S = u.T @ u
    for k in range(1, min(lags, n - 1) + 1):
        w = 1 - k / (lags + 1)
        g = u[k:].T @ u[:-k]
        S += w * (g + g.T)
    V = xtx_inv @ S @ xtx_inv
    se = float(np.sqrt(V[1, 1]))
    t = float(beta[1] / se) if se > 0 else np.nan
    return {"diff": float(beta[1]), "se_nw": se, "t_nw": t, "p_nw": float(2 * norm.sf(abs(t))) if np.isfinite(t) else np.nan}


def holm(pvals) -> np.ndarray:
    """Holm-Bonferroni 보정 p값 (여러 팩터를 동시에 검정할 때)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def regime_factor_ic(feat: pd.DataFrame, factors, split: str = "2015-06", period: str = "train",
                     pre_start: str | None = None, post_end: str | None = None,
                     lags: int | None = None) -> pd.DataFrame:
    """단일 팩터(가설 부호 정렬 rank) 월별 IC를 split 이전/이후로 나눠 비교. split 월 자체는 제외.

    차이 검정: Welch t(독립 가정, 참고)와 Newey-West t(월별 IC 자기상관 반영, 주 결과).
    pre_start / post_end 로 비교 창을 좁힐 수 있다(예: 전후 36개월 대칭 창).
    """
    lags = DEFAULT_CONFIG.newey_west_lags if lags is None else lags
    d = feat[(feat["period"] == period) & feat[TARGET].notna()]
    sgn = signs(factors)
    rows = []
    for f in factors:
        res = d[[DATE, ASSET, TARGET]].assign(prediction=d[RANK_PREFIX + f] * sgn[f])
        ic = calculate_monthly_ic(res).dropna(subset=["ic"]).sort_values(DATE)
        if pre_start:
            ic = ic[ic[DATE] >= pre_start]
        if post_end:
            ic = ic[ic[DATE] <= post_end]
        ic = ic[ic[DATE] != split]
        pre, post = ic[ic[DATE] < split], ic[ic[DATE] > split]
        diff_t = (post["ic"].mean() - pre["ic"].mean()) / (
            (pre["ic"].var(ddof=1) / len(pre) + post["ic"].var(ddof=1) / len(post)) ** 0.5)
        h = hac_mean_diff(ic["ic"].values, (ic[DATE] > split).values, lags)
        rows.append({"factor": f, "sign": sgn[f], "pre_mean_ic": pre["ic"].mean(),
                     "pre_t_nw": newey_west_tstat(pre["ic"].values, lags),
                     "post_mean_ic": post["ic"].mean(),
                     "post_t_nw": newey_west_tstat(post["ic"].values, lags),
                     "diff_post_minus_pre": post["ic"].mean() - pre["ic"].mean(), "diff_t_welch": diff_t,
                     "diff_se_nw": h["se_nw"], "diff_t_nw": h["t_nw"], "diff_p_nw": h["p_nw"],
                     "n_pre": len(pre), "n_post": len(post),
                     "pre_range": f"{pre[DATE].min()}~{pre[DATE].max()}" if len(pre) else "",
                     "post_range": f"{post[DATE].min()}~{post[DATE].max()}" if len(post) else ""})
    out = pd.DataFrame(rows)
    out["diff_p_nw_holm"] = holm(out["diff_p_nw"].fillna(1.0).values)
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("runs")
    r.add_argument("run_a")
    r.add_argument("run_b")
    g = sub.add_parser("regime")
    g.add_argument("--split", default="2015-06")
    g.add_argument("--pre-start", default=None)
    g.add_argument("--post-end", default=None)
    g.add_argument("--lags", type=int, default=None)
    g.add_argument("--out", default=None)
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    if a.cmd == "runs":
        print(compare_runs(a.run_a, a.run_b).round(4).to_string(index=False))
    else:
        from src.data_loader import load_data
        from src.ingest.standard import load_external
        from src.pipeline import build_feature_table
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            feat, info = build_feature_table(load_data(), load_external(verbose=False), verbose=False)
        res = regime_factor_ic(feat, info.computed, a.split, pre_start=a.pre_start, post_end=a.post_end, lags=a.lags)
        print(res.round(4).to_string(index=False))
        if a.out:
            res.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
