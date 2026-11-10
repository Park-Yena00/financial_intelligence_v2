"""실험 비교 도구 (1단계 학습창 비교, 제도 변화 전후 팩터 IC).

    # 두 실행 결과 폴더의 같은 모델 월별 IC 차이 (같은 월 집합, Newey-West)
    python -m src.compare runs outputs/x/window_1A_... outputs/x/window_1B_...

    # 팩터별 월별 IC를 2015-06 가격제한폭 확대 전후로 나눠 비교 (train 구간만)
    python -m src.compare regime --split 2015-06
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import pandas as pd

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


def regime_factor_ic(feat: pd.DataFrame, factors, split: str = "2015-06", period: str = "train") -> pd.DataFrame:
    """단일 팩터(가설 부호 정렬 rank) 월별 IC를 split 이전/이후로 나눠 평균·차이·NW t."""
    d = feat[(feat["period"] == period) & feat[TARGET].notna()]
    sgn = signs(factors)
    rows = []
    for f in factors:
        res = d[[DATE, ASSET, TARGET]].assign(prediction=d[RANK_PREFIX + f] * sgn[f])
        ic = calculate_monthly_ic(res).dropna(subset=["ic"])
        pre, post = ic[ic[DATE] < split], ic[ic[DATE] > split]
        diff_t = (post["ic"].mean() - pre["ic"].mean()) / (
            (pre["ic"].var(ddof=1) / len(pre) + post["ic"].var(ddof=1) / len(post)) ** 0.5)
        rows.append({"factor": f, "sign": sgn[f], "pre_mean_ic": pre["ic"].mean(), "pre_t_nw":
                     newey_west_tstat(pre["ic"].values, DEFAULT_CONFIG.newey_west_lags),
                     "post_mean_ic": post["ic"].mean(),
                     "post_t_nw": newey_west_tstat(post["ic"].values, DEFAULT_CONFIG.newey_west_lags),
                     "diff_post_minus_pre": post["ic"].mean() - pre["ic"].mean(), "diff_t_welch": diff_t,
                     "n_pre": len(pre), "n_post": len(post)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("runs")
    r.add_argument("run_a")
    r.add_argument("run_b")
    g = sub.add_parser("regime")
    g.add_argument("--split", default="2015-06")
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
        res = regime_factor_ic(feat, info.computed, a.split)
        print(res.round(4).to_string(index=False))
        if a.out:
            res.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
