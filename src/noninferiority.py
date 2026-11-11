"""1단계 비열등성 판정 (docs/PIPELINE.md '1단계 판정 규칙').

d_t = IC_B,t − IC_A,t (같은 월, IC 미정의 월은 공통 월에서 제외)
SE = Newey-West(lag) 표준오차, 단측 하한 = mean − z × SE (z = 1.645, 단측 95%)
비열등: 하한 > −δ (δ = 0.015 주 판정, 2026-11-11 확정 / 0.02·0.01 민감도) / 우월(참고): 하한 > 0

실행: python -m src.noninferiority --a <1A 실행 폴더> --b <1B 실행 폴더> [--label 1B-1A]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG
from src.evaluation import newey_west_tstat

DELTA, DELTA_SENS, Z = 0.015, (0.02, 0.01), 1.645


def nw_se(x: np.ndarray, lags: int) -> float:
    x = np.asarray(x, float)
    t = newey_west_tstat(x, lags)
    return abs(x.mean() / t) if t and np.isfinite(t) and t != 0 else np.nan


def judge(ic_a: pd.DataFrame, ic_b: pd.DataFrame, lags: int | None = None) -> pd.DataFrame:
    """ic_*: monthly_ic.csv (date, model, ic). 모델별 판정표."""
    lags = DEFAULT_CONFIG.newey_west_lags if lags is None else lags
    rows = []
    for model in sorted(set(ic_a["model"]) & set(ic_b["model"])):
        if model.startswith("rank_average"):
            continue
        a = ic_a[ic_a["model"] == model].set_index("date")["ic"]
        b = ic_b[ic_b["model"] == model].set_index("date")["ic"]
        m = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
        d = (m["b"] - m["a"]).values
        se = nw_se(d, lags)
        lo = d.mean() - Z * se
        rows.append({"model": model, "n_common_months": len(d), "ic_a": m["a"].mean(), "ic_b": m["b"].mean(),
                     "mean_diff": d.mean(), "nw_se": se, "t_nw": newey_west_tstat(d, lags), "lower_95_1s": lo,
                     f"noninferior_d{DELTA}": bool(lo > -DELTA),
                     **{f"noninferior_d{d}(sens)": bool(lo > -d) for d in DELTA_SENS},
                     "superior(ref)": bool(lo > 0)})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    a = ap.parse_args(argv)
    r = judge(pd.read_csv(f"{a.a}/monthly_ic.csv"), pd.read_csv(f"{a.b}/monthly_ic.csv"))
    print(r.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
