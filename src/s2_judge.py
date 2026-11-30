"""S2 판정 (계획서 3절 규칙 적용). --provisional이면 미완료 실험(무작위 기준선 등)을 중간값으로 쓰고 '임시'로 표시.

  python -m src.s2_judge [--provisional]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("/home/claude/work/s2")
EVAL = Path("/home/claude/work/newf_eval")
NEW8 = ["for_inst_flow_1m", "indiv_flow_1m", "intraday_ret_1m", "overnight_ret_1m", "vol_3m", "gpa", "accruals", "cfp"]
BUNDLES = {"수급": ["for_inst_flow_1m", "indiv_flow_1m"], "일중": ["intraday_ret_1m", "overnight_ret_1m"],
           "위험": ["vol_3m"], "퀄리티": ["gpa", "accruals", "cfp"],
           "가격5": ["for_inst_flow_1m", "indiv_flow_1m", "intraday_ret_1m", "overnight_ret_1m", "vol_3m"], "전부8": NEW8}
NINE = ["TERC:MOM3|MOM6", "TERC:MOM6|MOM3", "TERC:MOM6|IVOL", "TERC:ROE|EP", "TERC:TURNOVER|BM", "TERC:ROE|SIZE",
        "TERC:TURNOVER|IVOL", "TERC:REV|IVOL", "REG:REV×S1"]


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--provisional", action="store_true"); a = ap.parse_args(argv)
    # ---- 근거 표
    A1 = pd.concat([pd.read_csv(EVAL / "A1_add_one.csv"), pd.read_csv(EVAL / "A4_add_one_fund3.csv")])
    H = pd.read_csv(EVAL / "A5_add_one_holm8.csv").set_index("spec")
    plc1 = A1[(A1["model"] == "judge") & A1["spec"].str.startswith("PLC")]["V48"].max()
    add = A1[(A1["model"] == "judge") & A1["spec"].isin(NEW8)].set_index("spec")
    B = pd.read_csv(OUT / "S2_2_bundles_judge.csv").set_index("spec")
    D = pd.read_csv(OUT / "S2_3_drop1.csv"); D = D[D["model"] == "judge"].set_index("spec")
    SW = pd.read_csv(OUT / "S2_4_stepwise.csv")
    FS = pd.read_csv(OUT / "S2_5_factor_summary.csv", index_col=0)
    SWF = pd.read_csv(OUT / "S2_5_walkforward.csv")
    MC = pd.read_csv(OUT / "S2_6_modelcheck_judge.csv")
    WFI = pd.read_csv(OUT / "S2_7_1_wf_interactions.csv")
    plc_terms = MC[MC["spec"].str.startswith("PLC")]["V48"].max()
    terms = MC[MC["spec"].str.contains(":")].copy()
    terms["candidate"] = (terms["V48"] > 0) & terms["pass"] & (terms["V48"] > plc_terms)
    terms["adopt"] = terms["candidate"] & (terms["p_holm"] < 0.05) & (WFI["wf_gain"].mean() > 0)
    cand_terms = terms[terms["candidate"]]["spec"].tolist()
    cand_factors_from_terms = set()
    for t in cand_terms:
        body = t.split(":")[1]
        for sep in ("|", "×"):
            body = body.replace(sep, " ")
        cand_factors_from_terms |= set(body.split())
    # 7-1 (팩터): walk-forward 선택 절차(단계적 선택·부분집합)의 다음 해 이득
    wf_rows = []
    for _, r in SW.iterrows():
        sel = [] if pd.isna(r["selected"]) or r["selected"] == "" else str(r["selected"]).split(",")
        wf_rows.append({"proc": f"stepwise_{r['method']}", "year": r["year"], "selected": sel, "gain": r["gain_Y"]})
    for _, r in SWF.iterrows():
        wf_rows.append({"proc": "subset", "year": r["year"], "selected": r["choice"].split("+"), "gain": r["gain_Y"]})
    WF = pd.DataFrame(wf_rows)
    rows = []
    for f in NEW8:
        ev = {}
        ev["add_V48"] = add.loc[f, "V48"]; ev["add_pass"] = bool(add.loc[f, "pass"]); ev["holm_p"] = H.loc[f, "p_holm_8"]
        single_ok = ev["add_V48"] > 0 and ev["add_pass"] and ev["add_V48"] > plc1
        bnd = [k for k, v in BUNDLES.items() if f in v]
        ev["bundle_ok"] = any((B.loc[f"BND_{k}", "V48"] > 0) and bool(B.loc[f"BND_{k}", "pass"])
                              and (B.loc[f"BND_{k}", "V48"] > B.loc[f"BND_{k}", "placebo_same_n_V48"]) for k in bnd)
        dr = D.loc[f"DROP_{f}"]; ev["drop_V48"] = dr["V48"]; ev["drop_ok"] = bool(dr["V48"] > 0 and dr["pass"])
        sel_n = {m: int(sum(f in s for s in WF[WF["proc"] == f"stepwise_{m}"]["selected"])) for m in ("forward", "backward")}
        ev["stepwise_sel"] = f"{sel_n['forward']}/{sel_n['backward']}"; ev["stepwise_ok"] = max(sel_n.values()) >= 2
        ev["subset_marg"] = FS.loc[f, "marginal"]; ev["subset_top20"] = FS.loc[f, "top20_share"]
        ev["subset_ok"] = bool(ev["subset_marg"] > 0 and ev["subset_top20"] >= 0.5)
        ev["term_ok"] = f in cand_factors_from_terms
        combo = any(ev[k] for k in ("bundle_ok", "drop_ok", "stepwise_ok", "subset_ok", "term_ok"))
        w = WF[WF["selected"].apply(lambda s: f in s)]
        ev["wf_n"] = len(w); ev["wf_gain"] = w["gain"].mean() if len(w) else np.nan
        wf_ok = len(w) > 0 and w["gain"].mean() > 0
        placebo_ok = single_ok or ev["bundle_ok"]
        if ev["holm_p"] < 0.05 and single_ok:
            verdict = "채택(단독)"
        elif combo and wf_ok and placebo_ok:
            verdict = "채택(조합)"
        elif combo or single_ok:
            verdict = "후보"
        else:
            verdict = "제외"
        rows.append({"factor": f, **ev, "combo_evidence": combo, "verdict": verdict})
    F = pd.DataFrame(rows)
    adopt = F[F["verdict"] != "제외"]["factor"].tolist()
    new_terms = [t for t in cand_terms if t not in NINE]
    sets = {"A": "16개(MAX4_S)", "B": f"A + {adopt}", "C": "B + 기존 9개 항", "D": f"B + 새 후보 항 {len(new_terms)}개: {new_terms}"}
    tag = "_provisional" if a.provisional else ""
    F.to_csv(OUT / f"S2_judge_factors{tag}.csv", index=False)
    terms.to_csv(OUT / f"S2_judge_terms{tag}.csv", index=False)
    rep = {"provisional": a.provisional, "factors": F.set_index("factor")["verdict"].to_dict(),
           "terms_candidate": cand_terms, "terms_adopt": terms[terms["adopt"]]["spec"].tolist(),
           "interaction_wf_gain_mean": float(WFI["wf_gain"].mean()), "sets": sets}
    if (OUT / "S2_7_2_random.csv").exists():
        R = pd.read_csv(OUT / "S2_7_2_random.csv"); act = float(MC[MC["spec"] == "ALL_PASSED"]["V48"].iloc[0])
        rep["random_baseline"] = {"n": len(R), "actual": act, "p_empirical": (1 + (R["gain_V48"] >= act).sum()) / (1 + len(R)),
                                  "pct95": float(R["gain_V48"].quantile(0.95))}
    (OUT / f"S2_judge{tag}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    pd.set_option("display.width", 250)
    print(F.round(4).to_string(index=False)); print(json.dumps(rep, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
