import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RAW = os.environ.get("FDI_DATA_RAW", str(ROOT / "data/raw"))
EXT = os.environ.get("FDI_EXTERNAL", str(ROOT / "data/external/standard"))
PANEL = os.environ.get("FDI_PANEL", str(ROOT / "outputs/panel/factor_panel_2001-2021.csv.gz"))
H1OUT = os.environ.get("FDI_H1_OUT", str(ROOT / "outputs/h1"))
OUT = Path(os.environ.get("FDI_OUT", str(ROOT / "outputs/experiments"))); OUT.mkdir(parents=True, exist_ok=True)
"""H1 파이프라인 미래 정보 점검: 컷오프 이후 자료를 바꿔도 이전 예측·통계가 그대로인지."""
import sys
import numpy as np, pandas as pd
from pathlib import Path
from src.stage2_panel import load_panel
from src.interaction import (add_pair_terms, add_grid_terms, grid_needs, spec_columns, wf_fold, _fit_predict,
                             conditional_ic, ensemble_ics)
from src.pipeline import split_fold
from src.config import DEFAULT_CONFIG
from src.model import MLP_SEEDS
P = PANEL
specs = ["base", "pair:5", "all10", "all120", "placebo10:1"]
raw = load_panel(P)

def prep(df):
    return add_grid_terms(add_pair_terms(df), grid_needs(specs))

def preds(df, years):
    out = []
    for sp in specs:
        cols, models, params = spec_columns(sp)
        for y in years:
            d = split_fold(df, wf_fold(y), cols, target="rank", config=DEFAULT_CONFIG)
            for m in models:
                p = _fit_predict(m, d, params.get(m, {}), MLP_SEEDS)
                out.append(d["meta_valid"].assign(target=d["y_valid"].values, prediction=p, model=m, year=y, spec=sp))
    return pd.concat(out, ignore_index=True)

rng = np.random.default_rng(7)
rows = []
# 검사 1: 2020-01 이후 '모든' 자료(수익률·팩터)를 교란 -> 2018·2019 예측, 조건부 IC, 앙상블 IC 불변
cut = "2020-01"
pert = raw.copy()
fut = pert["date"] >= cut
num = [c for c in pert.columns if c.startswith(("f_rank_", "f_raw_"))] + ["target"]
pert.loc[fut, num] = rng.normal(0, 1, size=(fut.sum(), len(num)))
A, B = prep(raw), prep(pert)
pa, pb = preds(A, (2018, 2019)), preds(B, (2018, 2019))
d = (pa["prediction"] - pb["prediction"]).abs().max()
rows.append(("1 예측(2018·2019)", f"{cut} 이후 수익률·팩터 전부 교란", len(pa), float(d)))
ca = conditional_ic(A); cb = conditional_ic(B)
m = ca["date"] < cut
rows.append(("1 조건부 IC(2017~2019)", f"{cut} 이후 교란", int(m.sum()),
             float((ca.loc[m, "d"] - cb.loc[m, "d"]).abs().max())))
for sp in specs:
    ea = ensemble_ics(pa[pa.spec == sp], sp); eb = ensemble_ics(pb[pb.spec == sp], sp)
    rows.append((f"1 앙상블 IC {sp}", f"{cut} 이후 교란", len(ea), float((ea["ic"] - eb["ic"]).abs().max())))
# 검사 2: 예측 연도 Y의 '정답(수익률)'만 교란 -> Y 예측값 불변 (학습이 Y 정답을 안 씀)
for y in (2018, 2019, 2020, 2021):
    pert = raw.copy()
    f = pert["date"].str[:4] == str(y)
    pert.loc[f, "target"] = rng.normal(0, 1, f.sum())
    a = preds(prep(raw), (y,)); b = preds(prep(pert), (y,))
    rows.append((f"2 예측({y})", f"{y}년 수익률만 교란", len(a), float((a["prediction"] - b["prediction"]).abs().max())))
res = pd.DataFrame(rows, columns=["검사", "교란", "비교 건수", "최대 차이"])
res["통과"] = res["최대 차이"] == 0
print(res.to_string(index=False))
res.to_csv(str(OUT / "h1_leak_result.csv"), index=False, encoding="utf-8-sig")
