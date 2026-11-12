"""1단계 비열등성 판정 (docs/PIPELINE.md '1단계 판정 규칙').

d_t = IC_B,t − IC_A,t (같은 월, IC 미정의 월은 공통 월에서 제외)
SE = Newey-West(lag) 표준오차, 단측 하한 = mean − z × SE (z = 1.645, 단측 95%)
비열등: 하한 > −δ (δ = 0.015 주 판정, 2026-11-11 확정 / 0.02·0.01 민감도) / 우월(참고): 하한 > 0

판정 모델(④, 2026-11-12 재확인): Ridge·GBRT·MLP, 모두 Rank 표현·Rank Target.
  MLP는 시드 0~4 예측 평균('mlp|rank|rank'). 시드별('mlp#s<k>|...')과 Ridge Raw('ridge|raw|rank')는 참고.
본 판정 자료: walk-forward(wf_1A·wf_1B·wf_1C, 2018~2021 48개월). 단일 Fold(window_*)는 판정에 쓰지 않는다.

Step 5 관문(2026-11-12 변경): 3-Fold에서 Ridge Rank − Ridge Raw 월별 IC 차이의 단측 NW t ≤ −1.645 이면
  'Rank 표현이 유의하게 열세' → 중단·보고. 그 외에는 Ridge Rank를 선형 기준선으로 진행.

실행
  python -m src.noninferiority --a <wf_1A 실행 폴더> --b <wf_1B 실행 폴더> [--by-year]
  python -m src.noninferiority --gate <3fold 실행 폴더>
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG
from src.evaluation import newey_west_tstat

DELTA, DELTA_SENS, Z = 0.015, (0.02, 0.01), 1.645
JUDGE_MODELS = ("ridge|rank|rank", "gbrt|rank|rank", "mlp|rank|rank")
GATE_PAIR = ("ridge|rank|rank", "ridge|raw|rank")


def nw_se(x: np.ndarray, lags: int) -> float:
    x = np.asarray(x, float)
    t = newey_west_tstat(x, lags)
    return abs(x.mean() / t) if t and np.isfinite(t) and t != 0 else np.nan


def _pair(ic_a: pd.DataFrame, ic_b: pd.DataFrame, model: str) -> pd.DataFrame:
    a = ic_a[ic_a["model"] == model].set_index("date")["ic"]
    b = ic_b[ic_b["model"] == model].set_index("date")["ic"]
    return pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()


def judge(ic_a: pd.DataFrame, ic_b: pd.DataFrame, lags: int | None = None) -> pd.DataFrame:
    """ic_*: monthly_ic.csv (date, model, ic). 모델별 판정표. role = 판정 | 참고."""
    lags = DEFAULT_CONFIG.newey_west_lags if lags is None else lags
    rows = []
    for model in sorted(set(ic_a["model"]) & set(ic_b["model"])):
        if model.startswith("rank_average"):
            continue
        m = _pair(ic_a, ic_b, model)
        d = (m["b"] - m["a"]).values
        se = nw_se(d, lags)
        lo = d.mean() - Z * se
        rows.append({"model": model, "role": "판정" if model in JUDGE_MODELS else "참고",
                     "n_common_months": len(d), "ic_a": m["a"].mean(), "ic_b": m["b"].mean(),
                     "mean_diff": d.mean(), "nw_se": se, "t_nw": newey_west_tstat(d, lags), "lower_95_1s": lo,
                     f"noninferior_d{DELTA}": bool(lo > -DELTA),
                     **{f"noninferior_d{x}(sens)": bool(lo > -x) for x in DELTA_SENS},
                     "superior(ref)": bool(lo > 0)})
    return pd.DataFrame(rows).sort_values(["role", "model"], ascending=[False, True]).reset_index(drop=True)


def conclusion(table: pd.DataFrame) -> str:
    """규칙 ⑤: 판정 모델 3개 기준."""
    j = table[table["role"] == "판정"]
    if set(j["model"]) != set(JUDGE_MODELS):
        return f"판정 불가: 판정 모델이 모두 있지 않음 {sorted(j['model'])}"
    ok = j[j[f"noninferior_d{DELTA}"]]["model"].tolist()
    if len(ok) == len(JUDGE_MODELS):
        return "전부 통과 → 2015-07 확정"
    if ok:
        return f"일부 통과({', '.join(ok)}) → 통과 모델군만 2015-07, 나머지는 1A 병행 보고"
    return "전부 실패 → 1A 유지, 2단계 재검토"


def by_year(ic_a: pd.DataFrame, ic_b: pd.DataFrame) -> pd.DataFrame:
    """연도별 평균 d_t (참고, 판정에 쓰지 않음)."""
    out = {}
    for model in sorted(set(ic_a["model"]) & set(ic_b["model"])):
        if model.startswith("rank_average"):
            continue
        m = _pair(ic_a, ic_b, model)
        d = m["b"] - m["a"]
        out[model] = d.groupby(pd.to_datetime(d.index).year).mean()
    return pd.DataFrame(out).T


def representation_gate(ic: pd.DataFrame, lags: int | None = None) -> dict:
    """Step 5 관문: Ridge Rank − Ridge Raw (같은 실행의 공통 월)."""
    lags = DEFAULT_CONFIG.newey_west_lags if lags is None else lags
    r, w = (ic[ic["model"] == k].set_index("date")["ic"] for k in GATE_PAIR)
    m = pd.concat([r, w], axis=1, keys=["rank", "raw"]).dropna()
    if len(m) < 2:
        raise ValueError(f"관문 판정에 필요한 {GATE_PAIR} 월별 IC가 없습니다 (3-Fold, Rank Target, raw·rank 표현 실행 필요).")
    d = (m["rank"] - m["raw"]).values
    t = newey_west_tstat(d, lags)
    if not np.isfinite(t):
        raise ValueError("관문 t 통계량을 계산할 수 없습니다.")
    return {"ridge_rank": m["rank"].mean(), "ridge_raw": m["raw"].mean(), "diff": d.mean(), "t_nw": t,
            "n_months": len(d), "stop": bool(t <= -Z),
            "decision": "중단·보고 (Rank 표현 유의하게 열세)" if t <= -Z else "진행: 선형 기준선 = Ridge Rank, Ridge Raw 참고"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--a")
    ap.add_argument("--b")
    ap.add_argument("--by-year", action="store_true")
    ap.add_argument("--gate", help="3-Fold 실행 폴더: Step 5 관문 판정")
    a = ap.parse_args(argv)
    if a.gate:
        print(representation_gate(pd.read_csv(f"{a.gate}/monthly_ic.csv")))
        return
    if not (a.a and a.b):
        ap.error("--a 와 --b 를 함께 주거나 --gate 를 주세요.")
    ia, ib = pd.read_csv(f"{a.a}/monthly_ic.csv"), pd.read_csv(f"{a.b}/monthly_ic.csv")
    r = judge(ia, ib)
    print(r.round(4).to_string(index=False))
    print("결론(규칙 ⑤):", conclusion(r))
    if a.by_year:
        print(by_year(ia, ib).round(4).to_string())


if __name__ == "__main__":
    main()
