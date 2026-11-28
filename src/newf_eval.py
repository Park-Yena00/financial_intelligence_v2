"""NEWF 평가: 단계 1(실자료 교란)·3(MAX 비교)·4(단일 성능)·5(16개에 추가) (2026-11-28, 규칙: docs/PIPELINE.md 'NEWF').

  python -m src.newf_eval <단계> --panel <newf 패널> --out <폴더>
  단계: leak | maxcmp | single | add1 | bundle | add25
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.factors import FROZEN_FACTORS, signs
from src.final25 import COLS25
from src.interaction import holm, wf_fold
from src.model import rank_average_score
from src.screening import BASE, RANK, _placebo_cols, p_one
from src.stage2_panel import load_panel
from src.xswap import CASES, case_table, combo_ics, fit_models, ic, nw
from src.recheck import build9

YEARS = (2017, 2018, 2019, 2020, 2021)
FOLDS = [wf_fold(y) for y in YEARS]
NEW_SIGN = {"gpa": 1, "accruals": -1, "cfp": 1, "for_inst_flow_1m": 1, "indiv_flow_1m": -1, "intraday_ret_1m": -1, "overnight_ret_1m": 1, "vol_3m": -1,
            "MAX1": -1, **{f"MAX{n}_{k}": -1 for n in (2, 3, 4, 5) for k in "SC"}, "MAX": -1}
MAXV = ["MAX1"] + [f"MAX{n}_{k}" for n in (2, 3, 4, 5) for k in "SC"]
NEW5 = ["for_inst_flow_1m", "indiv_flow_1m", "intraday_ret_1m", "overnight_ret_1m", "vol_3m"]
HOLM_FAMILY = NEW5 + ["gpa", "accruals", "cfp"]
MAX_MODELS = ("ridge", "gbrt", "rf")
MAX_JUDGE = ["ridge", "gbrt", "rf", "ridge+gbrt", "ridge+rf"]
ADD_MODELS = ("ridge", "gbrt", "rf", "mlp")
ADD_COMBOS = ["ridge+gbrt", "ridge+rf", "ridge+gbrt+rf"]
ADD_JUDGE = ["ridge", "ridge+gbrt", "ridge+rf"]
XSWAP = Path("/home/claude/work/xswap")
Y4 = (2018, 2019, 2020, 2021)


def R(f):
    return RANK + f


def preds(df, cols, models, tag, out: Path, folds=FOLDS):
    """예측 캐시. 16개 기본(MAX_LHR) 예측은 X-SWAP 것을 재사용(같은 입력·설정)."""
    pdir = out / "preds"; pdir.mkdir(parents=True, exist_ok=True)
    P, need = {}, []
    for m in models:
        f = pdir / f"{tag}_{m}.csv.gz"
        if tag == "base16" and (XSWAP / f"pred16_{m}.csv.gz").exists():
            f = XSWAP / f"pred16_{m}.csv.gz"
        if tag == "base25" and (XSWAP / f"pred25_{m}.csv.gz").exists():
            f = XSWAP / f"pred25_{m}.csv.gz"
        if f.exists():
            P[m] = pd.read_csv(f, dtype={"asset_id": str, "date": str})
        else:
            need.append(m)
    if need:
        Q = fit_models(df, folds, cols, tuple(need), tag=tag)
        for m, p in Q.items():
            p.to_csv(pdir / f"{tag}_{m}.csv.gz", index=False)
        P.update(Q)
    return P


def diff_row(a: pd.Series, b: pd.Series, label: str) -> dict:
    d = (a - b).dropna()
    r = {"spec": label}
    for c in ("V48", "V36", "V24", "V60"):
        s, e = CASES[c]
        m, t, _ = nw(d[(d.index >= s) & (d.index <= e)].to_numpy())
        r[c] = m; r[f"t_{c}"] = t
    r["p_one_V48"] = p_one(r["t_V48"])
    for y in Y4:
        r[f"y{y}"] = d[d.index.str[:4] == str(y)].mean()
    r["years_pos"] = int(sum(r[f"y{y}"] > 0 for y in Y4))
    r["pass"] = bool(r["V48"] > 0 and r["V36"] > 0 and r["V24"] > 0 and r["years_pos"] >= 3)
    return r


def judge(I: pd.DataFrame, cols) -> pd.Series:
    return I[cols].mean(axis=1)


# ---------------------------------------------------------------- 단일 팩터 IC

def factor_ic(df, f, start, end) -> pd.Series:
    s = df[(df["date"] >= start) & (df["date"] <= end) & df["target"].notna()]
    P = s[["date", "asset_id", "target"]].assign(prediction=NEW_SIGN.get(f, signs([f]).get(f, 1) if f in FROZEN_FACTORS else 1)
                                                 * s[R(f)])
    return ic(P.dropna())


def decile_spread(df, f, start, end) -> pd.Series:
    s = df[(df["date"] >= start) & (df["date"] <= end) & df["target"].notna() & df[R(f)].notna()].copy()
    s["x"] = NEW_SIGN[f] * s[R(f)]
    s["q"] = s.groupby("date")["x"].transform(lambda v: pd.qcut(v.rank(method="first"), 10, labels=False))
    g = s.groupby(["date", "q"])["target"].mean().unstack()
    return g[9] - g[0]


def ic_summary(v: pd.Series, label) -> dict:
    r = {"factor": label}
    for c in ("V48", "V36", "V24", "V60"):
        s, e = CASES[c]
        x = v[(v.index >= s) & (v.index <= e)]
        r[c] = x.mean()
        if c == "V48":
            r["t_V48"] = nw(x.to_numpy())[1]
    for y in Y4:
        r[f"y{y}"] = v[v.index.str[:4] == str(y)].mean()
    r["years_pos"] = int(sum(r[f"y{y}"] > 0 for y in Y4))
    return r


# ---------------------------------------------------------------- 단계 3: MAX 비교

def maxcmp(df, out: Path):
    # 단일 IC: 2017~2021, 2001~2014
    rows = []
    for f in ["MAX"] + MAXV:
        v = factor_ic(df, f, "2017-01", "2021-12")
        e = factor_ic(df, f, "2001-01", "2014-12")
        r = ic_summary(v, f); r["IC_2001_2014"] = e.mean(); r["t_2001_2014"] = nw(e.to_numpy())[1]
        rows.append(r)
    S = pd.DataFrame(rows); S.to_csv(out / "M1_max_single_ic.csv", index=False)
    # 3-a: 단순 vs 복리
    win = {}
    a_rows = []
    for n in (2, 3, 4, 5):
        s_ = S.set_index("factor").loc[f"MAX{n}_S", "V48"]; c_ = S.set_index("factor").loc[f"MAX{n}_C", "V48"]
        w = f"MAX{n}_C" if c_ - s_ >= 0.001 else f"MAX{n}_S"
        win[n] = w; a_rows.append({"n": n, "V48_S": s_, "V48_C": c_, "diff_C_minus_S": c_ - s_, "winner": w})
    pd.DataFrame(a_rows).to_csv(out / "M2_sum_vs_compound.csv", index=False)
    cands = ["MAX1"] + [win[n] for n in (2, 3, 4, 5)]
    # 3-b: 16개에서 MAX 교체
    P0 = preds(df, BASE, MAX_MODELS, "base16", out)
    I0 = combo_ics(P0, combos=["ridge+gbrt", "ridge+rf"])
    J0 = judge(I0, MAX_JUDGE)
    rows, Js, Is = [], {}, {}
    for c in cands:
        cols = [R(c) if x == R("MAX") else x for x in BASE]
        I = combo_ics(preds(df, cols, MAX_MODELS, f"swap_{c}", out), combos=["ridge+gbrt", "ridge+rf"])
        Is[c] = I; Js[c] = judge(I, MAX_JUDGE)
        r = diff_row(Js[c], J0, f"16(MAX→{c}) − 16"); r["cand"] = c
        for m in MAX_JUDGE:
            r[f"d_{m}_V48"] = (I[m] - I0[m]).loc["2018-01":"2021-12"].mean()
        rows.append(r)
        # 보고 전용: 둘 다 넣기
        Ib = combo_ics(preds(df, BASE + [R(c)], MAX_MODELS, f"both_{c}", out), combos=["ridge+gbrt", "ridge+rf"])
        rb = diff_row(judge(Ib, MAX_JUDGE), J0, f"16 + {c} − 16 (보고)"); rb["cand"] = c + "(both)"
        rows.append(rb)
    T = pd.DataFrame(rows); T.to_csv(out / "M3_max_swap.csv", index=False)
    sw = T[~T["cand"].str.endswith("(both)")]
    ok = sw[sw["pass"]]
    chosen = ok.sort_values("V48", ascending=False)["cand"].iloc[0] if len(ok) else "MAX"
    # 3-c: walk-forward 재선택 (보고 전용)
    wf = []
    for y in (2019, 2020, 2021):
        prior = [str(p) for p in range(2018, y)]
        best, bestv = "MAX", 0.0
        for c in cands:
            d = (Js[c] - J0).dropna()
            dp = d[d.index.str[:4].isin(prior)]
            yrs = [dp[dp.index.str[:4] == p].mean() for p in prior]
            if dp.mean() > bestv and sum(v > 0 for v in yrs) >= (len(prior) + 1) // 2 + (len(prior) == 1 and 0):
                best, bestv = c, dp.mean()
        g = (Js[best] - J0)[lambda s: s.index.str[:4] == str(y)].mean() if best != "MAX" else 0.0
        gf = (Js[chosen] - J0)[lambda s: s.index.str[:4] == str(y)].mean() if chosen != "MAX" else 0.0
        wf.append({"year": y, "wf_choice": best, "wf_gain": g, "fixed_choice": chosen, "fixed_gain": gf})
    W = pd.DataFrame(wf); W.to_csv(out / "M4_max_walkforward.csv", index=False)
    (out / "max_choice.json").write_text(json.dumps({"chosen": chosen, "candidates": cands, "winners_3a": win},
                                                     ensure_ascii=False, indent=1))
    print(S.round(4).to_string(index=False)); print(pd.DataFrame(a_rows).round(4).to_string(index=False))
    print(T.round(4).to_string(index=False)); print(W.round(4).to_string(index=False)); print("chosen:", chosen)


def dropmax(df, out: Path):
    """(사후 진단, 11/28 MAX 비교 결과를 본 뒤 추가. 결정 불변) 16개에서 MAX_LHR만 뺀 15개 − 16개."""
    P0 = preds(df, BASE, MAX_MODELS, "base16", out)
    J0 = judge(combo_ics(P0, combos=["ridge+gbrt", "ridge+rf"]), MAX_JUDGE)
    cols = [x for x in BASE if x != R("MAX")]
    J = judge(combo_ics(preds(df, cols, MAX_MODELS, "drop_MAX", out), combos=["ridge+gbrt", "ridge+rf"]), MAX_JUDGE)
    r = pd.DataFrame([diff_row(J, J0, "15(MAX_LHR 제거) − 16")]); r.to_csv(out / "M5_drop_max_posthoc.csv", index=False)
    print(r.round(4).to_string(index=False))


def base_cols(out: Path):
    ch = json.loads((out / "max_choice.json").read_text())["chosen"]
    return ([R(ch) if x == R("MAX") else x for x in BASE]), ch


# ---------------------------------------------------------------- 단계 4: 단일 성능

def single(df, out: Path):
    _, ch = base_cols(out)
    facs = NEW5 + ([ch] if ch != "MAX" else []) + ["MAX", "IVOL", "TURNOVER", "REV"]
    rows = []
    s16 = {f: signs([f])[f] for f in FROZEN_FACTORS}
    allsign = {**s16, **NEW_SIGN}
    sub = df[(df["date"] >= "2017-01") & df["target"].notna()]
    ra0 = ic(sub[["date", "asset_id", "target"]].assign(
        prediction=rank_average_score(sub[[R(f) for f in FROZEN_FACTORS]], {R(f): allsign[f] for f in FROZEN_FACTORS})))
    for f in facs:
        NEW_SIGN.setdefault(f, allsign[f])
        v = factor_ic(df, f, "2017-01", "2021-12")
        e = factor_ic(df, f, "2001-01", "2014-12")
        r = ic_summary(v, f); r["IC_2001_2014"] = e.mean(); r["t_2001_2014"] = nw(e.to_numpy())[1]
        ds = decile_spread(df, f, "2018-01", "2021-12")
        r["LS_V48_monthly"] = ds.mean(); r["t_LS"] = nw(ds.to_numpy())[1]
        if f in NEW5 or f == ch:
            cols = [R(x) for x in FROZEN_FACTORS] + [R(f)]
            ra = ic(sub[["date", "asset_id", "target"]].assign(
                prediction=rank_average_score(sub[cols], {**{R(x): allsign[x] for x in FROZEN_FACTORS}, R(f): allsign[f]})))
            d = (ra - ra0).loc["2018-01":"2021-12"]
            r["RA16_plus_dV48"] = d.mean(); r["t_RA"] = nw(d.to_numpy())[1]
        rows.append(r)
    S = pd.DataFrame(rows); S.to_csv(out / "S1_single.csv", index=False)
    print(S.round(4).to_string(index=False))


# ---------------------------------------------------------------- 단계 5: 16개에 추가

def _add_table(df, out, base, specs, models, combos, jcols, base_tag, prefix):
    P0 = preds(df, base, models, base_tag, out)
    I0 = combo_ics(P0, combos=combos)
    rows = []
    for name, extra in specs.items():
        I = combo_ics(preds(df, base + extra, models, f"{prefix}_{name}", out), combos=combos)
        for m in list(I0.columns) + ["judge"]:
            a = judge(I, jcols) if m == "judge" else I[m]
            b = judge(I0, jcols) if m == "judge" else I0[m]
            r = diff_row(a, b, name); r["model"] = m; r["ic_base_V48"] = b.loc["2018-01":"2021-12"].mean()
            rows.append(r)
    return pd.DataFrame(rows)


def add1(df, out: Path):
    base, ch = base_cols(out)
    tag = "base16" if ch == "MAX" else f"swap_{ch}"
    d = _placebo_cols(df)
    specs = {f: [R(f)] for f in NEW5}
    specs.update({f"PLC{s}": [f"{RANK}PLC{s}"] for s in (1, 2, 3)})
    T = _add_table(d, out, base, specs, ADD_MODELS, ADD_COMBOS, ADD_JUDGE, tag, "add1")
    j = T["model"] == "judge"
    T["placebo_max_V48"] = T[T["spec"].str.startswith("PLC")].groupby("model")["V48"].max().reindex(T["model"]).to_numpy()
    T.to_csv(out / "A1_add_one.csv", index=False)
    jt = T[j & ~T["spec"].str.startswith("PLC")].copy()
    jt["above_placebo"] = jt["V48"] > jt["placebo_max_V48"]
    jt["note"] = "Holm 보정 범위 8개(보류 3개 포함) — 최종 보정은 보류 팩터 후"
    jt.to_csv(out / "A1_add_one_judge.csv", index=False)
    print(T[j].round(4).to_string(index=False))


def bundle(df, out: Path):
    base, ch = base_cols(out)
    tag = "base16" if ch == "MAX" else f"swap_{ch}"
    d = _placebo_cols(df)
    specs = {"수급(N1+N2)": [R("for_inst_flow_1m"), R("indiv_flow_1m")],
             "일중(N4+N5)": [R("intraday_ret_1m"), R("overnight_ret_1m")],
             "PLC1+2": [f"{RANK}PLC1", f"{RANK}PLC2"], "PLC1+2+3": [f"{RANK}PLC{s}" for s in (1, 2, 3)]}
    T = _add_table(d, out, base, specs, ADD_MODELS, ADD_COMBOS, ADD_JUDGE, tag, "bnd")
    T.to_csv(out / "A2_bundles.csv", index=False)
    print(T[T["model"] == "judge"].round(4).to_string(index=False))


def add25(df, out: Path):
    _, ch = base_cols(out)
    d = build9(df)
    base = [R(ch) if x == R("MAX") else x for x in COLS25]
    tag = "base25" if ch == "MAX" else f"base25_{ch}"
    specs = {f: [R(f)] for f in NEW5}
    T = _add_table(d, out, base, specs, MAX_MODELS, ["ridge+gbrt", "ridge+rf"], ["ridge", "ridge+gbrt", "ridge+rf"],
                   tag, "add25")
    T.to_csv(out / "A3_add_one_25.csv", index=False)
    print(T[T["model"] == "judge"].round(4).to_string(index=False))


FUND3 = ["gpa", "accruals", "cfp"]


def fund3(df, out: Path):
    """S1: 보류 3개 단일 성능 + 16개(MAX4_S)에 하나씩 추가 + 하나씩 추가 8개의 Holm 최종 보정 (+25개 기준 보고)."""
    base, ch = base_cols(out)
    tag = "base16" if ch == "MAX" else f"swap_{ch}"
    # 단일
    rows = []
    for f in FUND3 + ["ROE", "EP", "BM"]:
        if f not in NEW_SIGN:
            NEW_SIGN[f] = signs([f])[f]
        v = factor_ic(df, f, "2017-01", "2021-12"); e = factor_ic(df, f, "2001-01", "2014-12")
        r = ic_summary(v, f); r["IC_2001_2014"] = e.mean(); r["t_2001_2014"] = nw(e.to_numpy())[1]
        ds = decile_spread(df, f, "2018-01", "2021-12"); r["LS_V48_monthly"] = ds.mean(); r["t_LS"] = nw(ds.to_numpy())[1]
        rows.append(r)
    pd.DataFrame(rows).to_csv(out / "S2_single_fund3.csv", index=False)
    s = df[(df["date"] >= "2015-07") & df["target"].notna()]
    cols = [R(f) for f in FUND3 + ["ROE", "EP", "BM", "SIZE", "TURNOVER", "IVOL", "for_inst_flow_1m", "vol_3m"]]
    C = s.groupby("date")[cols].corr().groupby(level=1).mean().reindex(index=cols, columns=cols)
    C.index = C.columns = [c[len(RANK):] for c in cols]
    C.round(3).to_csv(out / "S2_corr_fund3.csv")
    # 하나씩 추가 (5-1과 같은 기준·모델)
    T = _add_table(df, out, base, {f: [R(f)] for f in FUND3}, ADD_MODELS, ADD_COMBOS, ADD_JUDGE, tag, "add1")
    T.to_csv(out / "A4_add_one_fund3.csv", index=False)
    # Holm 최종 보정 (8개, 판정 지표)
    A1 = pd.read_csv(out / "A1_add_one.csv")
    J = pd.concat([A1[(A1["model"] == "judge") & A1["spec"].isin(NEW5)], T[T["model"] == "judge"]], ignore_index=True)
    plc = A1[(A1["model"] == "judge") & A1["spec"].str.startswith("PLC")]["V48"].max()
    J["p_holm_8"] = holm(J.set_index("spec")["p_one_V48"]).to_numpy()
    J["placebo_max_V48"] = plc
    J["single_adopt"] = (J["p_holm_8"] < 0.05) & J["pass"] & (J["V48"] > plc)
    J.to_csv(out / "A5_add_one_holm8.csv", index=False)
    # 25개 기준 (보고)
    d = build9(df)
    b25 = [R(ch) if x == R("MAX") else x for x in COLS25]
    T25 = _add_table(d, out, b25, {f: [R(f)] for f in FUND3}, MAX_MODELS, ["ridge+gbrt", "ridge+rf"],
                     ["ridge", "ridge+gbrt", "ridge+rf"], "base25" if ch == "MAX" else f"base25_{ch}", "add25")
    T25.to_csv(out / "A6_add_one_25_fund3.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(J[["spec", "V48", "t_V48", "p_one_V48", "p_holm_8", "V36", "V24", "years_pos", "pass", "single_adopt"]].round(4).to_string(index=False))
    print(T25[T25["model"] == "judge"].round(4).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["maxcmp", "dropmax", "single", "add1", "bundle", "add25", "fund3"])
    ap.add_argument("--panel", default="/home/claude/work/newf/factor_panel_newf_2001-2021.csv.gz")
    ap.add_argument("--out", default="/home/claude/work/newf_eval")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = load_panel(a.panel)
    {"maxcmp": maxcmp, "dropmax": dropmax, "single": single, "add1": add1, "bundle": bundle, "add25": add25, "fund3": fund3}[a.step](df, out)


if __name__ == "__main__":
    main()
