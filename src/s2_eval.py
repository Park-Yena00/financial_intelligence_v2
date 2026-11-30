"""S2 정형 입력 전체 Validation 평가 — 팩터 쪽 (2026-11-29, 규칙: docs/PIPELINE.md 'S2', 계획서 S2-1~5·8~10).

  python -m src.s2_eval <단계>
  단계: diag | bundle | drop1 | stepwise | subsets | hetero | base25 | maxn
상호작용(S2-6)·과적합 점검(S2-7)은 src/s2_inter.py.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG
from src.final25 import COLS25
from src.folds import Fold
from src.interaction import _fit_predict, holm, wf_fold
from src.model import MLP_SEEDS
from src.newf_eval import (ADD_COMBOS, ADD_JUDGE, ADD_MODELS, CASES, Y4, diff_row, factor_ic, judge, preds,
                           ic_summary, NEW_SIGN)
from src.pipeline import split_fold
from src.preprocess import rank_by_month
from src.recheck import build9, slim
from src.s2_calib import A, BASE16, PANEL, R, judge_series, _preds
from src.screening import p_one
from src.stage2_panel import load_panel
from src.xswap import combo_ics, ic, nw

EVAL = Path("/home/claude/work/newf_eval")          # 예측 캐시 공유
OUT = Path("/home/claude/work/s2")
NEW8 = ["for_inst_flow_1m", "indiv_flow_1m", "intraday_ret_1m", "overnight_ret_1m", "vol_3m", "gpa", "accruals", "cfp"]
F24 = A + [R + f for f in NEW8]
BASE_TAG = "swap_MAX4_S"                              # A(16개, MAX4_S) 예측 (NEWF 단계 3에서 저장)
NEW_SIGN.update({"gpa": 1, "accruals": -1, "cfp": 1})


def plc_cols(df, n):
    new = {}
    for k in range(1, n + 1):
        rng = np.random.default_rng(70_000 + k)
        new[f"{R}PLCS2_{k}"] = rank_by_month(pd.Series(rng.uniform(size=len(df)), index=df.index), df["date"],
                                             DEFAULT_CONFIG.rank_low, DEFAULT_CONFIG.rank_high)
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1), list(new)


def table(df, base, base_tag, specs: dict, models=ADD_MODELS, combos=ADD_COMBOS, jcols=ADD_JUDGE, prefix="s2"):
    P0 = preds(df, base, models, base_tag, EVAL)
    I0 = combo_ics(P0, combos=combos)
    rows = []
    for name, cols in specs.items():
        I = combo_ics(preds(df, cols, models, f"{prefix}_{name}", EVAL), combos=combos)
        for m in list(I0.columns) + ["judge"]:
            a = judge(I, jcols) if m == "judge" else I[m]
            b = judge(I0, jcols) if m == "judge" else I0[m]
            r = diff_row(a, b, name); r["model"] = m
            r["ic_base_V48"] = b.loc["2018-01":"2021-12"].mean(); r["ic_V48"] = a.loc["2018-01":"2021-12"].mean()
            rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- S2-1 진단

def diag(df):
    s = df[(df["date"] >= "2015-07") & df["target"].notna()]
    C = s.groupby("date")[F24].corr().groupby(level=1).mean().reindex(index=F24, columns=F24)
    C.index = C.columns = [c[len(R):] for c in F24]
    C.round(3).to_csv(OUT / "S2_1_corr.csv")
    X = s[F24].fillna(0.0).to_numpy()
    vif = {}
    for j, c in enumerate(F24):
        y = X[:, j]; Z = np.column_stack([np.ones(len(X)), np.delete(X, j, axis=1)])
        b, *_ = np.linalg.lstsq(Z, y, rcond=None); r2 = 1 - ((y - Z @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        vif[c[len(R):]] = 1 / (1 - r2) if r2 < 1 else np.inf
    V = pd.Series(vif, name="VIF").round(2); V.to_csv(OUT / "S2_1_vif.csv")
    pairs = [(a, b, C.loc[a, b]) for a, b in itertools.combinations(C.index, 2) if abs(C.loc[a, b]) >= 0.7]
    pd.DataFrame(pairs, columns=["a", "b", "rho"]).to_csv(OUT / "S2_1_high_corr.csv", index=False)
    print(V.sort_values(ascending=False).head(10).to_string()); print(pairs)


# ---------------------------------------------------------------- S2-2 묶음

BUNDLES = {"수급": ["for_inst_flow_1m", "indiv_flow_1m"], "일중": ["intraday_ret_1m", "overnight_ret_1m"],
           "위험": ["vol_3m"], "퀄리티": ["gpa", "accruals", "cfp"],
           "가격5": ["for_inst_flow_1m", "indiv_flow_1m", "intraday_ret_1m", "overnight_ret_1m", "vol_3m"],
           "전부8": NEW8}


def bundle(df):
    d, plc = plc_cols(df, 8)
    specs = {f"BND_{k}": A + [R + f for f in v] for k, v in BUNDLES.items()}
    specs.update({f"BND_PLC{n}": A + plc[:n] for n in sorted({len(v) for v in BUNDLES.values()})})
    T = table(d, A, BASE_TAG, specs)
    j = T[T["model"] == "judge"].copy()
    pl = j[j["spec"].str.startswith("BND_PLC")].set_index("spec")["V48"]
    j["placebo_same_n_V48"] = [pl.get(f"BND_PLC{len(BUNDLES[s[4:]])}", np.nan) if s[4:] in BUNDLES else np.nan
                               for s in j["spec"]]
    T.to_csv(OUT / "S2_2_bundles.csv", index=False); j.to_csv(OUT / "S2_2_bundles_judge.csv", index=False)
    print(j.round(4).to_string(index=False))


# ---------------------------------------------------------------- S2-3 F24에서 하나씩 빼기

def drop1(df):
    specs = {f"DROP_{c[len(R):]}": [x for x in F24 if x != c] for c in F24}
    P0 = preds(df, F24, ADD_MODELS, "s2_F24", EVAL)
    I0 = combo_ics(P0, combos=ADD_COMBOS)
    rows = []
    for name, cols in specs.items():
        I = combo_ics(preds(df, cols, ADD_MODELS, f"s2_{name}", EVAL), combos=ADD_COMBOS)
        for m in list(I0.columns) + ["judge"]:
            a = judge(I0, ADD_JUDGE) if m == "judge" else I0[m]       # F24 − 23개 (양수 = 그 팩터가 기여)
            b = judge(I, ADD_JUDGE) if m == "judge" else I[m]
            r = diff_row(a, b, name); r["model"] = m; r["is_new"] = name[5:] in NEW8
            rows.append(r)
    T = pd.DataFrame(rows); T.to_csv(OUT / "S2_3_drop1.csv", index=False)
    print(T[T["model"] == "judge"].round(4).to_string(index=False))


# ---------------------------------------------------------------- S2-4 단계적 선택 (walk-forward 안)

def _inner_judge(df, cols, Y, cache):
    key = (Y, tuple(sorted(cols)))
    if key not in cache:
        fold = Fold(f"in{Y}", "2015-07", f"{Y - 2}-12", f"{Y - 1}-01", f"{Y - 1}-12")
        d = split_fold(slim(df, cols), fold, cols, target="rank", config=DEFAULT_CONFIG)
        cache[key] = judge_series(_preds(d, cols, ("ridge", "gbrt", "rf"))).mean()
    return cache[key]


def stepwise(df, eps: float):
    out = []
    cache_f = OUT / "S2_4_inner_cache.json"
    cache = {(json.loads(k)[0], tuple(json.loads(k)[1])): v for k, v in json.loads(cache_f.read_text()).items()} if cache_f.exists() else {}
    def save():
        cache_f.write_text(json.dumps({json.dumps([k[0], list(k[1])]): v for k, v in cache.items()}))
    new = [R + f for f in NEW8]
    for Y in (2019, 2020, 2021):
        # 전진
        sel = []
        cur = _inner_judge(df, A, Y, cache); save()
        while True:
            best, bg = None, -np.inf
            for c in new:
                if c in sel:
                    continue
                g = _inner_judge(df, A + sel + [c], Y, cache) - cur; save()
                if g > bg:
                    best, bg = c, g
            if best is None or bg < eps:
                break
            sel.append(best); cur += bg
        out.append({"year": Y, "method": "forward", "selected": [c[len(R):] for c in sel]})
        # 후진
        keep = list(new)
        cur = _inner_judge(df, A + keep, Y, cache); save()
        while keep:
            best, bl = None, np.inf
            for c in keep:
                loss = cur - _inner_judge(df, A + [x for x in keep if x != c], Y, cache); save()
                if loss < bl:
                    best, bl = c, loss
            if bl >= eps:
                break
            keep.remove(best); cur -= bl
        out.append({"year": Y, "method": "backward", "selected": [c[len(R):] for c in keep]})
        print(out[-2:], flush=True)
    # 선택 집합으로 Y년 평가 (학습 2015-07~(Y−1)-12)
    rows = []
    P0 = preds(df, A, ("ridge", "gbrt", "rf"), BASE_TAG, EVAL)
    J0 = judge(combo_ics(P0, combos=["ridge+gbrt", "ridge+rf"]), ADD_JUDGE)
    for o in out:
        cols = A + [R + f for f in o["selected"]]
        Y = o["year"]
        if len(cols) == len(A):
            g = 0.0
        else:
            P = preds(df, cols, ("ridge", "gbrt", "rf"), f"s2_sw_{o['method']}_{Y}", EVAL, folds=[wf_fold(Y)])
            J = judge(combo_ics(P, combos=["ridge+gbrt", "ridge+rf"]), ADD_JUDGE)
            g = float((J - J0.reindex(J.index)).dropna().mean())
        rows.append({**o, "selected": ",".join(o["selected"]), "gain_Y": g})
    T = pd.DataFrame(rows); T.to_csv(OUT / "S2_4_stepwise.csv", index=False)
    freq = {f: sum(f in o["selected"] for o in out if o["method"] == m) for m in ("forward", "backward") for f in NEW8}
    pd.Series({f"{m}:{f}": sum(f in o["selected"] for o in out if o["method"] == m)
               for m in ("forward", "backward") for f in NEW8}).to_csv(OUT / "S2_4_freq.csv")
    print(T.to_string(index=False))


# ---------------------------------------------------------------- S2-5 모든 부분집합

def subsets(df):
    folds4 = [wf_fold(y) for y in Y4]
    subs = [c for k in range(1, 9) for c in itertools.combinations(NEW8, k)]
    f = OUT / "S2_5_ridge_all.csv"
    I0r = ic(preds(df, A, ("ridge",), BASE_TAG, EVAL)["ridge"]).loc["2018-01":"2021-12"]
    rows = pd.read_csv(f).to_dict("records") if f.exists() else []
    have = {r["subset"] for r in rows}
    d = slim(df, F24)
    splits = {y: split_fold(d, wf_fold(y), F24, target="rank", config=DEFAULT_CONFIG) for y in Y4}
    for sub in subs:
        name = "+".join(sub)
        if name in have:
            continue
        cols = A + [R + x for x in sub]
        P = []
        for y in Y4:
            dd = {**splits[y], "X_train": splits[y]["X_train"][cols], "X_valid": splits[y]["X_valid"][cols]}
            P.append(splits[y]["meta_valid"].assign(target=splits[y]["y_valid"].values,
                                                     prediction=_fit_predict("ridge", dd, {}, MLP_SEEDS)))
        I = ic(pd.concat(P, ignore_index=True)).loc["2018-01":"2021-12"]
        dlt = I - I0r
        rows.append({"subset": name, "k": len(sub), "ridge_V48_gain": dlt.mean(),
                     **{f"y{y}": dlt[dlt.index.str[:4] == str(y)].mean() for y in Y4}})
        pd.DataFrame(rows).to_csv(f, index=False)
    T = pd.DataFrame(rows).sort_values("ridge_V48_gain", ascending=False)
    marg = {x: T[T["subset"].str.split("+").apply(lambda s: x in s)]["ridge_V48_gain"].mean()
               - T[~T["subset"].str.split("+").apply(lambda s: x in s)]["ridge_V48_gain"].mean() for x in NEW8}
    top = T.head(20)
    share = {x: top["subset"].str.split("+").apply(lambda s: x in s).mean() for x in NEW8}
    pd.DataFrame({"marginal": marg, "top20_share": share}).to_csv(OUT / "S2_5_factor_summary.csv")
    # 상위 20개 판정 지표 재확인
    J0 = judge(combo_ics(preds(df, A, ("ridge", "gbrt", "rf"), BASE_TAG, EVAL), combos=["ridge+gbrt", "ridge+rf"]), ADD_JUDGE)
    rr = []
    for name in top["subset"]:
        cols = A + [R + x for x in name.split("+")]
        J = judge(combo_ics(preds(df, cols, ("ridge", "gbrt", "rf"), f"s2_sub_{name}", EVAL),
                            combos=["ridge+gbrt", "ridge+rf"]), ADD_JUDGE)
        r = diff_row(J, J0, name); rr.append(r)
    pd.DataFrame(rr).to_csv(OUT / "S2_5_top20_judge.csv", index=False)
    # walk-forward 부분집합 선택 (보고·7-1): 해마다 이전 평가 연도의 Ridge 이득 최대 조합 → 그 해 판정 지표 이득
    wf = []
    for Y in (2019, 2020, 2021):
        prior = [f"y{y}" for y in range(2018, Y)]
        T["prior"] = T[prior].mean(axis=1)
        best = T.sort_values(["prior", "k"], ascending=[False, True]).iloc[0]["subset"]
        cols = A + [R + x for x in best.split("+")]
        P = preds(df, cols, ("ridge", "gbrt", "rf"), f"s2_sub_{best}", EVAL)
        J = judge(combo_ics(P, combos=["ridge+gbrt", "ridge+rf"]), ADD_JUDGE)
        g = (J - J0.reindex(J.index)).dropna()
        wf.append({"year": Y, "choice": best, "gain_Y": g[g.index.str[:4] == str(Y)].mean()})
    pd.DataFrame(wf).to_csv(OUT / "S2_5_walkforward.csv", index=False)
    print(T.head(10).round(4).to_string(index=False)); print(pd.DataFrame(wf).to_string(index=False))


# ---------------------------------------------------------------- S2-8 이질성 (보고)

def hetero(df):
    rows = []
    s = df[df["target"].notna()]
    from src.explore import market_states
    st = market_states(df)["S1"]
    for f in NEW8 + ["MAX4_S"]:
        sg = NEW_SIGN[f]
        x = s[["date", "asset_id", "target", R + f, R + "SIZE"]].dropna(subset=[R + f])
        x = x.assign(prediction=sg * x[R + f])
        v = ic(x[["date", "asset_id", "target", "prediction"]])
        r = {"factor": f, "V48": v.loc["2018-01":"2021-12"].mean(),
             "2018_19": v.loc["2018-01":"2019-12"].mean(), "2020_21": v.loc["2020-01":"2021-12"].mean()}
        vv = v.loc["2018-01":"2021-12"]
        r["after_up"] = vv[[st.get(m, 0) > 0 for m in vv.index]].mean()
        r["after_down"] = vv[[st.get(m, 0) < 0 for m in vv.index]].mean()
        q = x.groupby("date")[R + "SIZE"].transform(lambda z: pd.qcut(z.rank(method="first"), 3, labels=False))
        for k, lab in enumerate(("small", "mid", "large")):
            r[f"size_{lab}"] = ic(x[q == k][["date", "asset_id", "target", "prediction"]]).loc["2018-01":"2021-12"].mean()
        rows.append(r)
    T = pd.DataFrame(rows); T.to_csv(OUT / "S2_8_hetero.csv", index=False); print(T.round(4).to_string(index=False))


# ---------------------------------------------------------------- S2-9 25개 기준 (보고)

def base25(df):
    d = build9(df)
    b25 = [R + "MAX4_S" if x == R + "MAX" else x for x in COLS25]
    specs = {f"B25_{k}": b25 + [R + f for f in v] for k, v in BUNDLES.items()}
    T = table(d, b25, "base25_MAX4_S", specs, models=("ridge", "gbrt", "rf"), combos=["ridge+gbrt", "ridge+rf"])
    T.to_csv(OUT / "S2_9_base25_bundles.csv", index=False)
    print(T[T["model"] == "judge"].round(4).to_string(index=False))


# ---------------------------------------------------------------- S2-10 MAX N 민감도 (보고)

def maxn(df):
    mx = pd.read_csv("/home/claude/work/newf/maxn_monthly.csv.gz", dtype={"asset_id": str, "date": str})
    d = df.merge(mx, on=["date", "asset_id"], how="left")
    c = DEFAULT_CONFIG
    cols = []
    for n in range(1, 21):
        k = f"MAXN{n}"
        d[R + k] = rank_by_month(d[k].replace([np.inf, -np.inf], np.nan), d["date"], c.rank_low, c.rank_high)
        NEW_SIGN[k] = -1; cols.append(k)
    rows = []
    s = d[(d["date"] >= "2015-07") & d["target"].notna()]
    for k in cols:
        v = factor_ic(d, k, "2017-01", "2021-12"); e = factor_ic(d, k, "2001-01", "2014-12")
        r = ic_summary(v, k); r["IC_2001_2014"] = e.mean()
        cc = s.groupby("date")[[R + k, R + "IVOL", R + "REV", R + "MOM3", R + "vol_3m", R + "MAX4_S"]].corr()
        cm = cc.xs(R + k, level=1)[[R + "IVOL", R + "REV", R + "MOM3", R + "vol_3m", R + "MAX4_S"]].mean()
        r.update({f"corr_{x[len(R):]}": cm[x] for x in cm.index})
        rows.append(r)
    S = pd.DataFrame(rows)
    P0 = preds(d, [R + "MAX" if x == R + "MAX4_S" else x for x in A], ("ridge", "gbrt", "rf"), "base16", EVAL)
    J0 = judge(combo_ics(P0, combos=["ridge+gbrt", "ridge+rf"]), ["ridge", "gbrt", "rf", "ridge+gbrt", "ridge+rf"])
    gains = []
    for k in cols:
        cl = [R + k if x == R + "MAX4_S" else x for x in A]
        J = judge(combo_ics(preds(d, cl, ("ridge", "gbrt", "rf"), f"s2_maxn_{k}", EVAL),
                            combos=["ridge+gbrt", "ridge+rf"]), ["ridge", "gbrt", "rf", "ridge+gbrt", "ridge+rf"])
        r = diff_row(J, J0, k); gains.append({"factor": k, "swap_gain_V48": r["V48"], "t": r["t_V48"],
                                              "V36": r["V36"], "V24": r["V24"], "years_pos": r["years_pos"]})
    S = S.merge(pd.DataFrame(gains), on="factor")
    S.to_csv(OUT / "S2_10_maxn.csv", index=False); print(S.round(4).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["diag", "bundle", "drop1", "stepwise", "subsets", "hetero", "base25", "maxn"])
    ap.add_argument("--eps", type=float)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_panel(PANEL)
    if a.step == "stepwise":
        if a.eps is None:
            raise SystemExit("--eps(ε_step, S2-0 C1 결정값)가 필요합니다.")
        return stepwise(df, a.eps)
    {"diag": diag, "bundle": bundle, "drop1": drop1, "subsets": subsets, "hetero": hetero,
     "base25": base25, "maxn": maxn}[a.step](df)


if __name__ == "__main__":
    main()
