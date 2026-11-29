"""S2-6 모든 팩터 간 상호작용(900개, 기준 ㉯) + S2-7 과적합 점검 (2026-11-29, 규칙: docs/PIPELINE.md 'S2', 'S2-0').

선별 통계는 S2-0 C3에서 보정한 것과 같은 계산(src.s2_calib_c3)을 실제 수익률에 적용한다.
곱 항 = ③ Ridge 모델 기여(C3 결정), 분위형 = Z 상위·하위 1/3 X의 IC 차이(NW t), 국면 = 국면별 X IC 차이(Welch t).

  python -m src.s2_inter screen | modelcheck | wf | random | shuffle | tvn | leak
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG
from src.explore import REPLICATED, market_states, tercile_sign
from src.interaction import holm, wf_fold
from src.model import MLP_SEEDS
from src.newf_eval import ADD_COMBOS, ADD_JUDGE, ADD_MODELS, diff_row, judge, preds
from src.pipeline import split_fold
from src.preprocess import rank_by_month
from src.recheck import build9, slim
from src.s2_calib import PANEL, R
from src.s2_calib_c3 import (DISC, CONF, F24 as F24N, ORDERED, PAIRS, REGIME, STATES, Data, _nw_t, _p2, bh_pass,
                             monthly_stats, regime_t, ridge_delta)
from src.s2_eval import EVAL, F24, plc_cols
from src.screening import p_one
from src.stage2_panel import load_panel
from src.xswap import combo_ics, ic

OUT = Path("/home/claude/work/s2")
NAMES = ([f"PROD:{F24N[a]}×{F24N[b]}" for a, b in PAIRS] + [f"TERC:{F24N[x]}|{F24N[z]}" for x, z in ORDERED]
         + [f"REG:{F24N[x]}×{STATES[s]}" for x, s in REGIME])
NP, NT = len(PAIRS), len(ORDERED)
NINE = [f"TERC:{x}|{z}" for x, z in REPLICATED] + ["REG:REV×S1"]


def stats_for(D, Y, disc_idx, conf_idx, prod_disc_years, prod_conf_years, real_conf=None):
    """발견·확인 통계(900개). real_conf가 주어지면 확인 통계는 그것을 씀(정답 섞기용)."""
    ic1, ic2, dterc, icx = monthly_stats(D, Y)
    td_t = np.array([_nw_t(dterc[disc_idx, j]) for j in range(NT)])
    D.idx["_d"], D.idx["_c"] = disc_idx, conf_idx
    tr_d, df_d = regime_t(D, icx, "_d")
    rd = ridge_delta(D, Y, prod_disc_years)
    tp_d = np.array([_nw_t(rd.iloc[:, j]) for j in range(NP)])
    disc_t = np.concatenate([tp_d, td_t, tr_d])
    p = np.concatenate([[_p2(t) for t in tp_d], [_p2(t) for t in td_t],
                        [_p2(t, d) if np.isfinite(t) else np.nan for t, d in zip(tr_d, df_d)]])
    if real_conf is None:
        tc_t = np.array([_nw_t(dterc[conf_idx, j]) for j in range(NT)])
        tr_c, _ = regime_t(D, icx, "_c")
        rc = ridge_delta(D, Y, prod_conf_years)
        tp_c = np.array([_nw_t(rc.iloc[:, j]) for j in range(NP)])
        conf_t = np.concatenate([tp_c, tc_t, tr_c])
    else:
        conf_t = real_conf
    disc = bh_pass(p, 0.20)
    conf = disc & (np.sign(conf_t) == np.sign(disc_t)) & (np.abs(conf_t) > 1.96)
    return pd.DataFrame({"term": NAMES, "t_disc": disc_t, "p_disc": p, "disc_bh20": disc, "t_conf": conf_t,
                         "conf": conf, "raw_p05": p < 0.05})


def _real_Y(D):
    return [mm["ret"] for mm in D.M]


def screen(df):
    D = Data(df)
    S = stats_for(D, _real_Y(D), D.idx["disc"], D.idx["conf"], (2017, 2018), (2019, 2020, 2021))
    S.to_csv(OUT / "S2_6_screen.csv", index=False)
    S[S["term"].isin(NINE)].to_csv(OUT / "S2_6_nine_status.csv", index=False)
    print("발견 BH20:", int(S["disc_bh20"].sum()), "확인:", int(S["conf"].sum()), "보정 없는 p<0.05:", int(S["raw_p05"].sum()))
    print(S[S["conf"]].to_string(index=False))


# ---------------------------------------------------------------- 항 열 만들기 (실제 파이프라인 정의)

def add_terms(df, terms):
    st = market_states(df)
    new = {}
    for t in terms:
        kind, body = t.split(":")
        if kind == "PROD":
            a, b = body.split("×")
            new[col(t)] = rank_by_month(df[R + a] * df[R + b], df["date"], DEFAULT_CONFIG.rank_low, DEFAULT_CONFIG.rank_high)
        elif kind == "TERC":
            x, z = body.split("|")
            new[col(t)] = df[R + x].fillna(0.0) * tercile_sign(df, z)
        else:
            x, s = body.split("×")
            new[col(t)] = df[R + x].fillna(0.0) * df["date"].map(st[s]).fillna(0.0)
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


def col(t):
    return R + "I_" + t.replace(":", "_").replace("×", "x").replace("|", "_on_")


def passed_terms():
    S = pd.read_csv(OUT / "S2_6_screen.csv")
    return S[S["conf"]]["term"].tolist()


def modelcheck9(df):
    """(보고 전용) F24 + 9개 항 위에 통과 항 추가 — modelcheck 뒷부분만 다시 실행."""
    terms = passed_terms()
    d = add_terms(df, terms + NINE)
    b9 = F24 + [col(t) for t in NINE]
    I9 = combo_ics(preds(d, b9, ("ridge", "gbrt", "rf"), "s2_F24_9", EVAL), combos=["ridge+gbrt", "ridge+rf"])
    extra = [t for t in terms if t not in NINE]
    rr = []
    for t in extra + ["ALL_PASSED"]:
        cols = b9 + ([col(t)] if t != "ALL_PASSED" else [col(x) for x in extra])
        tag = "s2_int9_" + (col(t)[len(R):] if t != "ALL_PASSED" else "ALL")
        I = combo_ics(preds(d, cols, ("ridge", "gbrt", "rf"), tag, EVAL), combos=["ridge+gbrt", "ridge+rf"])
        rr.append(diff_row(judge(I, ADD_JUDGE), judge(I9, ADD_JUDGE), t))
    pd.DataFrame(rr).to_csv(OUT / "S2_6_modelcheck_on_F24_9.csv", index=False)
    print(pd.DataFrame(rr).round(4).to_string(index=False))


def modelcheck(df):
    terms = passed_terms()
    d = add_terms(df, terms + NINE)
    d, plc = plc_cols(d, 3)
    rows = []
    P0 = preds(d, F24, ADD_MODELS, "s2_F24", EVAL); I0 = combo_ics(P0, combos=ADD_COMBOS)
    specs = {t: F24 + [col(t)] for t in terms}
    specs.update({f"PLC{k}": F24 + [plc[k - 1]] for k in (1, 2, 3)})
    if terms:
        specs["ALL_PASSED"] = F24 + [col(t) for t in terms]
    for name, cols in specs.items():
        tag = "s2_int_" + (col(name)[len(R):] if name in terms else name)
        I = combo_ics(preds(d, cols, ADD_MODELS, tag, EVAL), combos=ADD_COMBOS)
        for m in list(I0.columns) + ["judge"]:
            a = judge(I, ADD_JUDGE) if m == "judge" else I[m]
            b = judge(I0, ADD_JUDGE) if m == "judge" else I0[m]
            r = diff_row(a, b, name); r["model"] = m; rows.append(r)
    T = pd.DataFrame(rows)
    J = T[T["model"] == "judge"].copy()
    plc_max = J[J["spec"].str.startswith("PLC")]["V48"].max()
    single = J["spec"].isin(terms)
    J.loc[single, "p_holm"] = holm(J.loc[single].set_index("spec")["p_one_V48"]).to_numpy() if single.any() else []
    J["placebo_max"] = plc_max
    T.to_csv(OUT / "S2_6_modelcheck.csv", index=False); J.to_csv(OUT / "S2_6_modelcheck_judge.csv", index=False)
    # 보고 전용: F24 + 9개 항 위
    if terms:
        b9 = F24 + [col(t) for t in NINE]
        P9 = preds(d, b9, ("ridge", "gbrt", "rf"), "s2_F24_9", EVAL); I9 = combo_ics(P9, combos=["ridge+gbrt", "ridge+rf"])
        rr = []
        extra = [t for t in terms if t not in NINE]          # 9개 항과 겹치는 통과 항은 이미 기준에 들어 있음
        for t in extra + ["ALL_PASSED"]:
            cols = b9 + ([col(t)] if t != "ALL_PASSED" else [col(x) for x in extra])
            tag = "s2_int9_" + (col(t)[len(R):] if t != "ALL_PASSED" else "ALL")
            I = combo_ics(preds(d, cols, ("ridge", "gbrt", "rf"), tag, EVAL), combos=["ridge+gbrt", "ridge+rf"])
            rr.append(diff_row(judge(I, ADD_JUDGE), judge(I9, ADD_JUDGE), t))
        pd.DataFrame(rr).to_csv(OUT / "S2_6_modelcheck_on_F24_9.csv", index=False)
    print(J.round(4).to_string(index=False))


# ---------------------------------------------------------------- 7-1 walk-forward 재선택 (상호작용)

def wf(df):
    D = Data(df); Y = _real_Y(D)
    rows = []
    P0 = preds(df, F24, ("ridge", "gbrt", "rf"), "s2_F24", EVAL)
    J0 = judge(combo_ics(P0, combos=["ridge+gbrt", "ridge+rf"]), ADD_JUDGE)
    fixed = passed_terms()
    for Yr in (2019, 2020, 2021):
        prior = [i for i, m in enumerate(D.months) if m <= f"{Yr - 1}-12"]
        k = round(0.6 * len(prior)); di, ci = prior[:k], prior[k:]
        L = list(range(2017, Yr)); kk = min(math.ceil(0.6 * len(L)), len(L) - 1)   # 확인용 예측 연도 최소 1개
        S = stats_for(D, Y, di, ci, tuple(L[:kk]), tuple(L[kk:]))
        sel = S[S["conf"]]["term"].tolist()
        g = 0.0
        if sel:
            d = add_terms(df, sel)
            cols = F24 + [col(t) for t in sel]
            P = preds(d, cols, ("ridge", "gbrt", "rf"), f"s2_wfint_{Yr}", EVAL, folds=[wf_fold(Yr)])
            J = judge(combo_ics(P, combos=["ridge+gbrt", "ridge+rf"]), ADD_JUDGE)
            g = float((J - J0.reindex(J.index)).dropna().mean())
        gf = np.nan
        if fixed:
            d = add_terms(df, fixed)
            P = preds(d, F24 + [col(t) for t in fixed], ("ridge", "gbrt", "rf"), "s2_int_ALL_PASSED", EVAL)
            Jf = judge(combo_ics(P, combos=["ridge+gbrt", "ridge+rf"]), ADD_JUDGE)
            dd = (Jf - J0).dropna(); gf = float(dd[dd.index.str[:4] == str(Yr)].mean())
        rows.append({"year": Yr, "n_selected": len(sel), "selected": ";".join(sel), "wf_gain": g, "fixed_gain": gf})
        print(rows[-1], flush=True)
    T = pd.DataFrame(rows); T.to_csv(OUT / "S2_7_1_wf_interactions.csv", index=False)
    print(T.to_string(index=False), "\n평균 wf_gain:", T["wf_gain"].mean(), "평균 fixed_gain:", T["fixed_gain"].mean())


# ---------------------------------------------------------------- 7-2 무작위 기준선 (순차 100 → 500)

def random_baseline(df):
    terms = passed_terms()
    if not terms:
        print("통과 항 없음 → 7-2 생략"); return
    J = pd.read_csv(OUT / "S2_6_modelcheck_judge.csv")
    actual = float(J[J["spec"] == "ALL_PASSED"]["V48"].iloc[0])
    forms = [t.split(":")[0] for t in terms]
    pools = {"PROD": NAMES[:NP], "TERC": NAMES[NP:NP + NT], "REG": NAMES[NP + NT:]}
    f = OUT / "S2_7_2_random.csv"
    rows = pd.read_csv(f).to_dict("records") if f.exists() else []
    P0 = preds(df, F24, ("ridge", "gbrt", "rf"), "s2_F24", EVAL)
    J0 = judge(combo_ics(P0, combos=["ridge+gbrt", "ridge+rf"]), ADD_JUDGE)
    def run(n):
        for s in range(len(rows), n):
            rng = np.random.default_rng(90_000 + s)
            pick = [pools[fm][i] for fm in set(forms)
                    for i in rng.choice(len(pools[fm]), forms.count(fm), replace=False)]
            d = add_terms(df, pick)
            P = preds(d, F24 + [col(t) for t in pick], ("ridge", "gbrt", "rf"), f"s2_rand_{s}", EVAL)
            Jr = judge(combo_ics(P, combos=["ridge+gbrt", "ridge+rf"]), ADD_JUDGE)
            rows.append({"seed": s, "gain_V48": float((Jr - J0).loc["2018-01":"2021-12"].mean())})
            pd.DataFrame(rows).to_csv(f, index=False)
            for p in (OUT.parent / "newf_eval" / "preds").glob(f"s2_rand_{s}_*.csv.gz"):
                p.unlink()                                            # 예측 캐시는 지움(용량)
    run(100)
    pval = (1 + sum(r["gain_V48"] >= actual for r in rows)) / (1 + len(rows))
    if 0.02 <= pval <= 0.10:
        run(500)
        pval = (1 + sum(r["gain_V48"] >= actual for r in rows)) / (1 + len(rows))
    g = np.array([r["gain_V48"] for r in rows])
    rep = {"actual": actual, "n": len(rows), "p_empirical": pval, "pct95": float(np.quantile(g, 0.95)),
           "mean": float(g.mean()), "above_95": bool(actual > np.quantile(g, 0.95))}
    (OUT / "S2_7_2_random.json").write_text(json.dumps(rep, indent=1)); print(rep)


# ---------------------------------------------------------------- 7-3 정답 섞기 500회 (발견 구간만 섞고 확인은 실제)

def shuffle(df, n=500):
    D = Data(df); Yreal = _real_Y(D)
    S = pd.read_csv(OUT / "S2_6_screen.csv")
    real_conf = S["t_conf"].to_numpy()
    f = OUT / "S2_7_3_shuffle.csv"
    rows = pd.read_csv(f).to_dict("records") if f.exists() else []
    disc_set = set(D.idx["disc"])
    for s in range(len(rows), n):
        rng = np.random.default_rng(55_000 + s)
        Y = [rng.permutation(y) if i in disc_set else y for i, y in enumerate(Yreal)]
        T = stats_for(D, Y, D.idx["disc"], D.idx["conf"], (2017, 2018), (2019, 2020, 2021), real_conf=real_conf)
        rows.append({"seed": s, "disc": int(T["disc_bh20"].sum()), "conf": int(T["conf"].sum())})
        if s % 20 == 19:
            pd.DataFrame(rows).to_csv(f, index=False); print(f"[7-3] {s + 1}/{n}", flush=True)
    R_ = pd.DataFrame(rows); R_.to_csv(f, index=False)
    actual = int(S["conf"].sum())
    rep = {"actual_conf": actual, "shuffle_conf_mean": float(R_["conf"].mean()), "shuffle_conf_p95": float(R_["conf"].quantile(0.95)),
           "share_ge_actual": float((R_["conf"] >= actual).mean())}
    (OUT / "S2_7_3_shuffle.json").write_text(json.dumps(rep, indent=1)); print(rep)


# ---------------------------------------------------------------- 7-4 학습 IC vs 다음 해 IC

def tvn(df):
    terms = passed_terms()
    d = add_terms(df, terms + NINE)
    sets = {"A": F24[:16], "F24": F24, "F24+9": F24 + [col(t) for t in NINE]}
    if terms:
        sets["F24+passed"] = F24 + [col(t) for t in terms]
    from src.interaction import _fit_predict
    rows = []
    for name, cols in sets.items():
        s = slim(d, cols)
        for y in (2018, 2019, 2020, 2021):
            dd = split_fold(s, wf_fold(y), cols, target="rank", config=DEFAULT_CONFIG)
            mt = dd["meta_train"].assign(target=s.loc[dd["X_train"].index, "target"].values)
            for m in ("ridge", "gbrt", "rf", "mlp"):
                pv, ms = _fit_predict(m, dd, {}, MLP_SEEDS, return_models=True)
                ptr = np.mean([mm.predict(dd["X_train"]) for mm in ms], axis=0)
                rows.append({"set": name, "year": y, "model": m, "ic_train": ic(mt.assign(prediction=ptr)).mean(),
                             "ic_next": ic(dd["meta_valid"].assign(target=dd["y_valid"].values, prediction=pv)).mean()})
            print(name, y, flush=True)
    T = pd.DataFrame(rows); T["gap"] = T["ic_train"] - T["ic_next"]
    T.to_csv(OUT / "S2_7_4_tvn.csv", index=False)
    print(T.groupby(["set", "model"])[["ic_train", "ic_next", "gap"]].mean().round(4).to_string())


# ---------------------------------------------------------------- 7-6 누수 교란

def leak(df):
    terms = list(dict.fromkeys(passed_terms() + NINE))      # 9개 항과 겹치는 통과 항은 한 번만
    cols = F24 + [col(t) for t in terms]
    rng = np.random.default_rng(31)
    def run(dd, years):
        d = add_terms(dd, terms)
        P = {}
        s = slim(d, cols)
        for y in years:
            sp = split_fold(s, wf_fold(y), cols, target="rank", config=DEFAULT_CONFIG)
            for m in ("ridge", "gbrt", "rf"):
                from src.interaction import _fit_predict
                P.setdefault(m, []).append(pd.Series(_fit_predict(m, sp, {}, MLP_SEEDS), index=sp["X_valid"].index))
        return {m: pd.concat(v) for m, v in P.items()}
    base = run(df, (2018, 2019, 2020))
    p = df.copy(); fut = p["date"] > "2020-12"
    fcols = [c for c in p.columns if c.startswith("f_raw_") or c.startswith("f_rank_")] + ["target"]
    p.loc[fut, fcols] = p.loc[fut, fcols].to_numpy() * rng.uniform(0.3, 3.0, (fut.sum(), len(fcols)))
    new = run(p, (2018, 2019, 2020))
    rows = [{"check": "2020-12 이후 교란 → 2018~2020 예측", "model": m,
             "max_abs_diff": float((base[m] - new[m]).abs().max())} for m in base]
    for y in (2018, 2019, 2020, 2021):
        q = df.copy(); yy = q["date"].str[:4] == str(y)
        q.loc[yy, "target"] = q.loc[yy, "target"].to_numpy() * rng.uniform(-3, 3, yy.sum())
        b = run(df, (y,)); n = run(q, (y,))
        rows += [{"check": f"{y}년 정답 교란 → {y} 예측", "model": m, "max_abs_diff": float((b[m] - n[m]).abs().max())} for m in b]
    T = pd.DataFrame(rows); T["pass_1e-12"] = T["max_abs_diff"] <= 1e-12
    T.to_csv(OUT / "S2_7_6_leak.csv", index=False); print(T.to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["screen", "modelcheck", "modelcheck9", "wf", "random", "shuffle", "tvn", "leak"])
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_panel(PANEL)
    {"screen": screen, "modelcheck": modelcheck, "modelcheck9": modelcheck9, "wf": wf, "random": random_baseline, "shuffle": shuffle,
     "tvn": tvn, "leak": leak}[a.step](df)


if __name__ == "__main__":
    main()
