"""7-2 무작위 기준선 병렬 실행기 (s2_inter.random_baseline과 같은 시드·같은 계산, 시드별 파일로 저장).

  python -m src.s2_random_par work --worker 0 --nworkers 2 --upto 100
  python -m src.s2_random_par merge          # 시드별 결과를 S2_7_2_random.csv에 시드 순서로 합침
판정(p, 100 → 500 순차 규칙)은 merge 후 s2_inter.random_baseline이 그대로 한다.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.newf_eval import ADD_JUDGE, judge, preds
from src.s2_calib import PANEL
from src.s2_inter import EVAL, F24, NAMES, NP, NT, OUT, add_terms, col, passed_terms
from src.stage2_panel import load_panel
from src.xswap import combo_ics

PARTS = OUT / "rand_parts"


def _done():
    have = set()
    f = OUT / "S2_7_2_random.csv"
    if f.exists():
        have |= set(pd.read_csv(f)["seed"].astype(int))
    have |= {int(p.stem.split("_")[1]) for p in PARTS.glob("seed_*.json")}
    return have


def work(worker, nworkers, upto):
    PARTS.mkdir(parents=True, exist_ok=True)
    df = load_panel(PANEL)
    terms = passed_terms()
    forms = [t.split(":")[0] for t in terms]
    pools = {"PROD": NAMES[:NP], "TERC": NAMES[NP:NP + NT], "REG": NAMES[NP + NT:]}
    P0 = preds(df, F24, ("ridge", "gbrt", "rf"), "s2_F24", EVAL)
    J0 = judge(combo_ics(P0, combos=["ridge+gbrt", "ridge+rf"]), ADD_JUDGE)
    for s in range(upto):
        if s % nworkers != worker or s in _done():
            continue
        rng = np.random.default_rng(90_000 + s)                      # s2_inter.random_baseline과 동일
        pick = [pools[fm][i] for fm in set(forms)
                for i in rng.choice(len(pools[fm]), forms.count(fm), replace=False)]
        d = add_terms(df, pick)
        P = preds(d, F24 + [col(t) for t in pick], ("ridge", "gbrt", "rf"), f"s2_rand_{s}", EVAL)
        Jr = judge(combo_ics(P, combos=["ridge+gbrt", "ridge+rf"]), ADD_JUDGE)
        g = float((Jr - J0).loc["2018-01":"2021-12"].mean())
        (PARTS / f"seed_{s}.json").write_text(json.dumps({"seed": s, "gain_V48": g}))
        for p in (EVAL / "preds").glob(f"s2_rand_{s}_*.csv.gz"):
            p.unlink()
        print(f"seed {s} {g:+.5f}", flush=True)


def merge():
    f = OUT / "S2_7_2_random.csv"
    rows = pd.read_csv(f).to_dict("records") if f.exists() else []
    have = {int(r["seed"]) for r in rows}
    for p in sorted(PARTS.glob("seed_*.json"), key=lambda p: int(p.stem.split("_")[1])):
        r = json.loads(p.read_text())
        if r["seed"] not in have:
            rows.append(r); have.add(r["seed"])
    rows = sorted(rows, key=lambda r: int(r["seed"]))
    seeds = [int(r["seed"]) for r in rows]
    gap = next((i for i, s in enumerate(seeds) if s != i), len(seeds))
    pd.DataFrame(rows[:gap]).to_csv(f, index=False)                  # 0..gap−1 연속 구간만 (원 실행기가 len(rows)로 이어감)
    print(f"merged contiguous seeds 0..{gap - 1} (n={gap}); pending parts beyond gap: {len(rows) - gap}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["work", "merge"])
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--upto", type=int, default=100)
    a = ap.parse_args()
    work(a.worker, a.nworkers, a.upto) if a.step == "work" else merge()
