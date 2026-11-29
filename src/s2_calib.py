"""S2-0 설계값 보정 C1·C2 (2026-11-29, 규칙: docs/PIPELINE.md 'S2-0'). 실제 팩터–수익률 관계로 값을 고르지 않는다.

  python -m src.s2_calib c1 --shard 0/2      # 단계적 선택 ε_step (난수 입력 8개 후보, 시드 100 × Y 3)
  python -m src.s2_calib c2 --model rf        # 튜닝 ε_tune (모델별 잡음 쌍)
  python -m src.s2_calib summary
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG
from src.folds import Fold
from src.interaction import _fit_predict, wf_fold
from src.model import MLP_SEEDS
from src.pipeline import split_fold
from src.preprocess import rank_by_month
from src.recheck import slim
from src.stage2_panel import load_panel
from src.xswap import combo_ics, ic

PANEL = "/home/claude/work/newf/factor_panel_newf_2001-2021.csv.gz"
OUT = Path("/home/claude/work/s2_calib")
EVAL = Path("/home/claude/work/newf_eval")
R = "f_rank_"
BASE16 = ["REV", "MOM3", "MOM6", "MOM12_2", "MOM12_6", "SIZE", "BM", "EP", "ROE", "TURNOVER", "MAX4_S",
          "BETA_DG", "IVOL", "IR_EXP", "FX_EXP", "OIL_EXP"]
A = [R + f for f in BASE16]
JUDGE_MODELS = ("ridge", "gbrt", "rf")


def placebo(df: pd.DataFrame, seed: int, k: int) -> pd.Series:
    rng = np.random.default_rng(1_000_003 * seed + 7919 * k + 11)
    return rank_by_month(pd.Series(rng.uniform(size=len(df)), index=df.index), df["date"],
                         DEFAULT_CONFIG.rank_low, DEFAULT_CONFIG.rank_high)


def judge_series(P: dict) -> pd.Series:
    I = combo_ics(P, combos=["ridge+gbrt", "ridge+rf"])
    return I[["ridge", "ridge+gbrt", "ridge+rf"]].mean(axis=1)


def _sub(d, cols):
    return {**d, "X_train": d["X_train"][cols], "X_valid": d["X_valid"][cols]}


def _preds(d, cols, models, params=None, seeds=MLP_SEEDS):
    meta = d["meta_valid"].assign(target=d["y_valid"].values)
    dd = _sub(d, cols)
    return {m: meta.assign(prediction=_fit_predict(m, dd, (params or {}).get(m, {}), seeds)) for m in models}


# ---------------------------------------------------------------- C1

def c1(df, shard: tuple[int, int], seeds=range(1, 101), years=(2019, 2020, 2021)):
    out = OUT / "c1"; out.mkdir(parents=True, exist_ok=True)
    f = out / f"c1_shard{shard[0]}.csv"
    done = set(map(tuple, pd.read_csv(f)[["seed", "year"]].to_numpy())) if f.exists() else set()
    plc_names = [f"{R}PLC_C1_{k}" for k in range(8)]
    base_cache = {}
    for Y in years:
        fold = Fold(f"in{Y}", "2015-07", f"{Y - 2}-12", f"{Y - 1}-01", f"{Y - 1}-12")
        bf = out / f"base_in{Y}.json"
        for s in seeds:
            if s % shard[1] != shard[0] or (s, Y) in done:
                continue
            d0 = slim(df, A).copy()
            for k in range(8):
                d0[plc_names[k]] = placebo(d0, s, k)
            d = split_fold(d0, fold, A + plc_names, target="rank", config=DEFAULT_CONFIG)
            if Y not in base_cache:
                if bf.exists():
                    base_cache[Y] = pd.Series(json.loads(bf.read_text()))
                else:
                    base_cache[Y] = judge_series(_preds(d, A, JUDGE_MODELS))
                    bf.write_text(json.dumps(base_cache[Y].to_dict()))
            J0 = base_cache[Y]
            gains = []
            for k in range(8):
                J = judge_series(_preds(d, A + [plc_names[k]], JUDGE_MODELS))
                gains.append(float((J - J0.reindex(J.index)).mean()))
            row = {"seed": s, "year": Y, "max_gain": max(gains), "argmax": int(np.argmax(gains)),
                   **{f"g{k}": g for k, g in enumerate(gains)}}
            pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)
            print(f"[C1] seed {s} Y {Y} max {row['max_gain']:.5f}", flush=True)


# ---------------------------------------------------------------- C2

def c2(df, model: str, n_seeds: int = 20, years=(2018, 2019, 2020, 2021)):
    """단일 모델 V48(2018~2021) IC: 기본(A) vs 잡음 쌍. RF·MLP는 random_state 변경 쌍도."""
    out = OUT / "c2"; out.mkdir(parents=True, exist_ok=True)
    f = out / f"c2_{model}.csv"
    done = set(map(tuple, pd.read_csv(f)[["kind", "seed"]].to_numpy())) if f.exists() else set()
    folds = [wf_fold(y) for y in years]
    plc = f"{R}PLC_C2"

    def v48(cols, d_by_year, params=None, seeds=MLP_SEEDS):
        P = []
        for y in years:
            P.append(_preds(d_by_year[y], cols, (model,), params, seeds)[model])
        return ic(pd.concat(P, ignore_index=True)).loc["2018-01":"2021-12"]

    base_f = out / f"c2_{model}_base.json"
    d_base = {y: split_fold(slim(df, A), wf_fold(y), A, target="rank", config=DEFAULT_CONFIG) for y in years}
    if base_f.exists():
        I0 = pd.Series(json.loads(base_f.read_text()))
    else:
        I0 = v48(A, d_base)
        base_f.write_text(json.dumps(I0.to_dict()))
    kinds = ["placebo"] + (["seed"] if model in ("rf", "mlp") else [])
    for kind in kinds:
        for s in range(1, n_seeds + 1):
            if (kind, s) in done:
                continue
            if kind == "placebo":
                d0 = slim(df, A).copy(); d0[plc] = placebo(d0, 500 + s, 0)
                dy = {y: split_fold(d0, wf_fold(y), A + [plc], target="rank", config=DEFAULT_CONFIG) for y in years}
                I = v48(A + [plc], dy)
            else:
                if model == "rf":
                    I = v48(A, d_base, params={"rf": {"random_state": s}})
                else:   # MLP: 시드 5개 묶음을 통째로 바꿈 (기본 0~4 → 5s~5s+4)
                    I = v48(A, d_base, seeds=tuple(range(5 * s, 5 * s + 5)))
            dlt = float((I - I0.reindex(I.index)).mean())
            pd.DataFrame([{"kind": kind, "seed": s, "delta_V48": dlt, "abs": abs(dlt)}]).to_csv(
                f, mode="a", header=not f.exists(), index=False)
            print(f"[C2 {model}] {kind} {s} Δ {dlt:+.5f}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["c1", "c2"])
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--model", default="rf")
    ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args(argv)
    df = load_panel(PANEL)
    if a.step == "c1":
        i, n = map(int, a.shard.split("/"))
        c1(df, (i, n))
    else:
        c2(df, a.model, a.seeds)


if __name__ == "__main__":
    main()
