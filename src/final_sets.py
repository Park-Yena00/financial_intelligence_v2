"""최종 입력 집합·튜닝값 (2026-12-06 복구; 원 결정 기록은 docs/PIPELINE.md 12/01~12/05).

  python -m src.final_sets build      # F35 패널(팩터 24 + 분위형 항 11) → /home/claude/work/final/panel_final_2001-2021.csv.gz
  python -m src.final_sets validate   # 최종 Validation: 모델·앙상블 전 조합 (F35, 튜닝값)

튜닝(S8, 12/02) 결과값을 그대로 고정한다(재튜닝 없음).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from src.ind_eval import PANEL as IND_PANEL
from src.s2_calib import R
from src.s2_inter import add_terms, col
from src.stage2_panel import load_panel

OUT = Path("/home/claude/work/final")
PANEL = OUT / "panel_final_2001-2021.csv.gz"

FACTORS24 = ["REV", "MOM6", "MOM12_2", "MOM12_6", "SIZE", "BM", "EP", "ROE", "TURNOVER", "MAX4_S", "BETA_DG", "IVOL",
             "FX_EXP", "OIL_EXP", "for_inst_flow_1m", "indiv_flow_1m", "intraday_ret_1m", "overnight_ret_1m", "vol_3m",
             "accruals", "cfp", "DY_Z3Y", "IND_cfp", "IND_BETA_DG"]
TERMS11 = ["TERC:IVOL|SIZE", "TERC:ROE|EP", "TERC:overnight_ret_1m|TURNOVER", "TERC:intraday_ret_1m|MAX4_S",
           "TERC:TURNOVER|indiv_flow_1m", "TERC:TURNOVER|overnight_ret_1m", "TERC:vol_3m|overnight_ret_1m",
           "TERC:overnight_ret_1m|vol_3m", "TERC:TURNOVER|gpa", "TERC:cfp|accruals", "TERC:accruals|cfp"]
B24 = [R + f for f in FACTORS24]
F35 = B24 + [col(t) for t in TERMS11]

# S8 튜닝값 (D14 집합에서 찾은 값, F35에 그대로 사용)
TUNED = {"ridge": {"alpha": 100.0}, "gbrt": {}, "rf": {"max_depth": 8, "min_samples_leaf": 200},
         "xgb": {"max_depth": 2, "min_child_weight": 200}, "mlp": {"hidden_layer_sizes": (16,), "alpha": 0.1}}
TUNED_B = {"ridge": {}, "gbrt": {"max_depth": 2, "min_samples_leaf": 100},           # B″ 튜닝값 (B24 비교용)
           "rf": {"max_depth": 8, "min_samples_leaf": 100, "max_features": 0.33, "max_samples": 0.5}}


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_panel(IND_PANEL)
    d = add_terms(df, TERMS11)
    assert d["date"].max() < "2022-01"
    keep = ["date", "asset_id", "target"] + B24 + [R + "gpa"] + [col(t) for t in TERMS11] + \
        [c for c in d.columns if c.startswith("f_raw_")]
    d[keep].rename(columns={"target": "ret_t"}).to_csv(PANEL, index=False)
    print(d[keep].shape)


def preds(df, cols, models, params, tag):
    from src.config import DEFAULT_CONFIG
    from src.interaction import _fit_predict, wf_fold
    from src.model import MLP_SEEDS
    from src.pipeline import split_fold
    from src.recheck import slim
    P = {}
    s = slim(df, cols)
    for m in models:
        f = OUT / f"pred_{tag}_{m}.csv.gz"
        if f.exists():
            P[m] = pd.read_csv(f, dtype={"asset_id": str, "date": str}); continue
        parts = []
        for y in (2018, 2019, 2020, 2021):
            d = split_fold(s, wf_fold(y), cols, target="rank", config=DEFAULT_CONFIG)
            parts.append(d["meta_valid"].assign(target=d["y_valid"].values,
                                                prediction=_fit_predict(m, d, params.get(m, {}), MLP_SEEDS),
                                                fit_end=f"{y - 1}-12"))
        P[m] = pd.concat(parts); P[m].to_csv(f, index=False); print(tag, m, flush=True)
    return P


def validate():
    from itertools import combinations
    from src.newf_eval import diff_row
    from src.xswap import combo_ics, nw
    df = load_panel(PANEL)
    models = ("ridge", "gbrt", "rf", "mlp", "xgb")
    P = preds(df, F35, models, TUNED, "F35")
    combos = ["+".join(c) for k in (2, 3, 4) for c in combinations(models, k)]
    I = combo_ics(P, combos=combos)
    rows = []
    for c in I.columns:
        v = I[c].dropna(); m, t, _ = nw(v.to_numpy())
        y = v.groupby(v.index.str[:4]).mean()
        rows.append({"model": c, "V48": m, "t": t, "V36": v[v.index >= "2019-01"].mean(),
                     "V24": v[v.index >= "2020-01"].mean(), **{f"y{k}": x for k, x in y.items()}})
    T = pd.DataFrame(rows).sort_values("V48", ascending=False); T.to_csv(OUT / "final_validation_models.csv", index=False)
    JC = ["ridge", "ridge+gbrt", "ridge+rf"]
    judge = I[JC].mean(axis=1)
    rep = {"F35_judge_V48": float(judge.mean()), "F35_ridge+gbrt_V48": float(I["ridge+gbrt"].mean())}
    base = I["ridge+gbrt"]
    cmp_rows = [diff_row(I[c], base, f"{c} − ridge+gbrt") for c in ("ridge+gbrt+rf+mlp", "ridge+gbrt+rf", "ridge+rf")]
    pd.DataFrame(cmp_rows).to_csv(OUT / "final_validation_vs_main.csv", index=False)
    (OUT / "final_validation.json").write_text(json.dumps(rep, indent=1))
    print(T.head(15).round(4).to_string(index=False)); print(rep)
    for r in cmp_rows:
        print(r["spec"], round(r["V48"], 4), round(r["t_V48"], 2), round(r["V36"], 4), round(r["V24"], 4), r["years_pos"])


if __name__ == "__main__":
    {"build": build, "validate": validate}[sys.argv[1]]()
