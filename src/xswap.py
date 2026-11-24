"""① XGBoost 교체 + 모델 조합 전체 탐색 X-SWAP (2026-11-25, 규칙은 docs/PIPELINE.md 'X-SWAP'에 사전 기록). Test 미사용.

  python -m src.xswap <단계> --panel <패널> --out <폴더>
  단계: base(X1·X7) | single(X2) | ni(X3) | fold3(X4) | perm(X5) | placebo(X6) | bundle(X8) | rcheck(X9)
        | leak(X10) | pairs(X11) | summary
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG
from src.evaluation import calculate_monthly_ic, newey_west_tstat
from src.explore import REPLICATED
from src.factors import FROZEN_FACTORS, signs
from src.final25 import COLS25, TERMS
from src.folds import Fold, expanding_folds, walk_forward_folds
from src.interaction import PAIRS, _fit_predict, add_pair_terms, holm, wf_fold
from src.model import MLP_SEEDS, rank_average_score
from src.pipeline import split_fold
from src.procedures import _rank
from src.recheck import (ALL_TERC, REG, RNDREG, build9, build_all, perturb_after, select_B, slim, tcol)
from src.screening import BASE, RANK, _placebo_cols, conditional_grid, p_one
from src.stage2_panel import load_panel

LAGS = DEFAULT_CONFIG.newey_west_lags
MIN = DEFAULT_CONFIG.ic_min_assets
Z = 1.645
YEARS = (2017, 2018, 2019, 2020, 2021)
CORE = ("ridge", "gbrt", "xgb", "mlp", "rf")          # 앙상블 조합 대상
REF = ("xgb_lib",)                                    # 참고 단일 모델
CASES = {"V48": ("2018-01", "2021-12"), "V36": ("2019-01", "2021-12"), "V24": ("2020-01", "2021-12"),
         "WF2017": ("2017-01", "2017-12"), "WF2018": ("2018-01", "2018-12"), "WF2019": ("2019-01", "2019-12"),
         "WF2020": ("2020-01", "2020-12"), "WF2021": ("2021-01", "2021-12"), "V60": ("2017-01", "2021-12")}
SWAP = [("xgb", "gbrt"), ("ridge+xgb", "ridge+gbrt"), ("xgb+mlp", "gbrt+mlp"), ("ridge+xgb+mlp", "ridge+gbrt+mlp")]
JUDGE_PAIRS = SWAP[:2]
TREES = ("gbrt", "xgb")   # --trees로 바꿈 (11/25 RF 단일 모델 실행: --trees rf)
COMBOS = ["+".join(c) for k in range(2, len(CORE) + 1) for c in itertools.combinations(CORE, k)]


def ic(P):
    return calculate_monthly_ic(P, min_assets=MIN).set_index("date")["ic"]


def nw(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) < 4:
        return (v.mean() if len(v) else np.nan), np.nan, np.nan
    t = newey_west_tstat(v, LAGS)
    return v.mean(), t, (v.mean() / t if t else np.nan)


def fit_models(df, folds, cols, models, tag=""):
    """{모델: 예측 DataFrame(date, asset_id, target, prediction, year)}. 같은 fold의 행렬을 모델들이 공유."""
    df = slim(df, cols) if folds[0].train_start >= "2015-07" else df[["date", "asset_id", "target", "period"] + list(cols)]
    out = {m: [] for m in models}
    for f in folds:
        d = split_fold(df, f, cols, target="rank", config=DEFAULT_CONFIG)
        meta = d["meta_valid"].assign(target=d["y_valid"].values, year=int(f.valid_start[:4]))
        for m in models:
            out[m].append(meta.assign(prediction=_fit_predict(m, d, {}, MLP_SEEDS)))
        print(f"[{tag}] {f.name} 완료", flush=True)
    return {m: pd.concat(v, ignore_index=True) for m, v in out.items()}


def combo_ics(P: dict, combos=COMBOS) -> pd.DataFrame:
    """단일 모델 + 월별 순위 동일가중 평균 앙상블(가중치 학습 없음)의 월별 IC."""
    I = {m: ic(p) for m, p in P.items()}
    R = {m: p.assign(r=_rank(p)).set_index(["date", "asset_id"]) for m, p in P.items()}
    for name in combos:
        comp = name.split("+")
        if not all(c in R for c in comp):
            continue
        j = pd.concat([R[c]["r"].rename(c) for c in comp], axis=1, join="inner")
        e = pd.DataFrame({"target": R[comp[0]]["target"].reindex(j.index), "prediction": j.mean(axis=1)}).reset_index()
        I[name] = ic(e)
    return pd.DataFrame(I).sort_index()


def case_table(I: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in I.columns:
        r = {"model": m}
        for c, (s, e) in CASES.items():
            v = I[m][(I.index >= s) & (I.index <= e)].dropna()
            r[c] = v.mean() if len(v) else np.nan
            if c == "V48":
                r["t_V48"] = nw(v.to_numpy())[1]
        rows.append(r)
    t = pd.DataFrame(rows)
    for c in ("V48", "V36", "V24"):
        t[f"rank_{c}"] = t[c].rank(ascending=False, method="min")
    return t.sort_values("V48", ascending=False).reset_index(drop=True)


def diff_table(I: pd.DataFrame, pairs) -> pd.DataFrame:
    rows = []
    for a, b in pairs:
        d = (I[a] - I[b]).dropna()
        r = {"pair": f"{a} − {b}"}
        for c in ("V48", "V36", "V24"):
            s, e = CASES[c]
            m, t, _ = nw(d[(d.index >= s) & (d.index <= e)].to_numpy())
            r[c] = m; r[f"t_{c}"] = t
        r["p_one_V48"] = p_one(r["t_V48"])
        for y in (2018, 2019, 2020, 2021):
            r[f"y{y}"] = d[d.index.str[:4] == str(y)].mean()
        r["years_pos"] = int(sum(r[f"y{y}"] > 0 for y in (2018, 2019, 2020, 2021)))
        r["xgb_better"] = bool(r["V48"] > 0 and r["V36"] > 0 and r["V24"] > 0 and r["years_pos"] >= 3)
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- X1·X7 기본 walk-forward (16·25) + 학습 IC

def base(raw, out: Path):
    df = build9(raw)
    for tag, cols in (("16", BASE), ("25", COLS25)):
        f = out / f"X_monthly_{tag}.csv"
        if f.exists():
            continue
        P = fit_models(df, [wf_fold(y) for y in YEARS], cols, CORE + REF, tag=f"X{tag}")
        for m, p in P.items():
            p.to_csv(out / f"pred{tag}_{m}.csv.gz", index=False)
        I = combo_ics(P)
        I.to_csv(f)
        case_table(I).to_csv(out / f"X_cases_{tag}.csv", index=False, encoding="utf-8-sig")
        diff_table(I, SWAP).to_csv(out / f"X_swap_{tag}.csv", index=False, encoding="utf-8-sig")
    # 학습 IC vs 다음 해 IC (과적합 정도): GBRT·XGB·XGB-B·RF, 2018~2021
    f = out / "X_train_vs_next.csv"
    if not f.exists():
        rows = []
        for tag, cols in (("16", BASE), ("25", COLS25)):
            s = slim(df, cols)
            for y in (2018, 2019, 2020, 2021):
                d = split_fold(s, wf_fold(y), cols, target="rank", config=DEFAULT_CONFIG)
                mt = d["meta_train"].assign(target=s.loc[d["X_train"].index, "target"].values)
                for m in ("ridge", "gbrt", "xgb", "xgb_lib"):
                    pv, ms = _fit_predict(m, d, {}, MLP_SEEDS, return_models=True)
                    rows.append({"inputs": tag, "year": y, "model": m,
                                 "ic_train": ic(mt.assign(prediction=ms[0].predict(d["X_train"]))).mean(),
                                 "ic_next": ic(d["meta_valid"].assign(target=d["y_valid"].values, prediction=pv)).mean()})
        r = pd.DataFrame(rows); r["gap"] = r["ic_train"] - r["ic_next"]
        r.to_csv(f, index=False, encoding="utf-8-sig")


def load_preds(out: Path, tag: str, models) -> dict:
    return {m: pd.read_csv(out / f"pred{tag}_{m}.csv.gz", dtype={"asset_id": str, "date": str}) for m in models}


# ---------------------------------------------------------------- X2 단일 팩터 IC·Rank Average

def single(raw, out: Path):
    s = raw[(raw["date"] >= "2017-01") & raw["target"].notna()]
    I = {}
    for f in FROZEN_FACTORS:
        I[f] = ic(s[["date", "asset_id", "target"]].assign(prediction=s[RANK + f].values))
    I["RankAverage"] = ic(s[["date", "asset_id", "target"]].assign(
        prediction=rank_average_score(s[BASE], signs(list(FROZEN_FACTORS))).values))
    I = pd.DataFrame(I)
    t = case_table(I)[["model", "V48", "t_V48", "V36", "V24", "V60"]]
    t["hyp_sign"] = t["model"].map(signs(list(FROZEN_FACTORS)))
    t.to_csv(out / "X2_single_factor_ic.csv", index=False, encoding="utf-8-sig")
    print(t.round(4).to_string(index=False))


# ---------------------------------------------------------------- X3 학습기간 비열등성 (보고 전용)

def ni(raw, out: Path):
    rows, ics = [], {}
    for w in ("1A", "1B", "1C"):
        folds = walk_forward_folds(w, years=YEARS)
        P = fit_models(raw, folds, BASE, TREES, tag=f"NI-{w}")
        ics[w] = combo_ics(P, combos=[])
    for m in TREES:
        for comp in ("1B", "1C"):
            d = (ics[comp][m] - ics["1A"][m]).dropna()
            for c in ("V24", "V36", "V48", "V60"):
                s, e = CASES[c]
                mean, t, se = nw(d[(d.index >= s) & (d.index <= e)].to_numpy())
                lo = mean - Z * se
                rows.append({"model": m, "compare": f"{comp} − 1A", "case": c, "ic_1A": ics["1A"][m][s:e].mean(),
                             f"ic_{comp}": ics[comp][m][s:e].mean(), "diff": mean, "t": t, "lower_95_1s": lo,
                             "pass_delta_0.015": bool(lo > -0.015), "min_delta": -lo})
    r = pd.DataFrame(rows)
    r.to_csv(out / "X3_noninferiority.csv", index=False, encoding="utf-8-sig")
    print(r[r["compare"] == "1B − 1A"].round(4).to_string(index=False))


# ---------------------------------------------------------------- X4 3-Fold (보고 전용)

def fold3(raw, out: Path):
    P = fit_models(raw, expanding_folds(), BASE, TREES, tag="3F")
    I = combo_ics(P, combos=[])
    rows = [{"model": m, "ic_2010_2021": I[m].mean(), "t": nw(I[m].to_numpy())[1], "n": int(I[m].notna().sum())}
            for m in I.columns]
    if {"xgb", "gbrt"} <= set(I.columns):
        d = (I["xgb"] - I["gbrt"]).dropna()
        rows.append({"model": "xgb − gbrt", "ic_2010_2021": d.mean(), "t": nw(d.to_numpy())[1], "n": len(d)})
    r = pd.DataFrame(rows); r.to_csv(out / "X4_3fold.csv", index=False, encoding="utf-8-sig")
    print(r.round(4).to_string(index=False))


# ---------------------------------------------------------------- X5 팩터 기여도 (같은 달 안에서 섞기, 보고 전용)

def perm(raw, out: Path):
    s = slim(raw, BASE)
    rng = np.random.default_rng(0)
    rows = []
    for y in (2018, 2019, 2020, 2021):
        d = split_fold(s, wf_fold(y), BASE, target="rank", config=DEFAULT_CONFIG)
        dates = d["meta_valid"]["date"].to_numpy()
        for m in TREES:
            _, ms = _fit_predict(m, d, {}, MLP_SEEDS, return_models=True)
            meta = d["meta_valid"].assign(target=d["y_valid"].values)
            b = ic(meta.assign(prediction=ms[0].predict(d["X_valid"]))).mean()
            for c in BASE:
                X = d["X_valid"].copy(); v = X[c].to_numpy().copy()
                for dt in np.unique(dates):
                    i = np.where(dates == dt)[0]; v[i] = v[rng.permutation(i)]
                X[c] = v
                rows.append({"year": y, "model": m, "factor": c[len(RANK):],
                             "ic_drop": b - ic(meta.assign(prediction=ms[0].predict(X))).mean()})
        print(f"[perm] {y} 완료", flush=True)
    r = pd.DataFrame(rows).groupby(["model", "factor"])["ic_drop"].mean().unstack(0)
    for m in r.columns:
        r[f"rank_{m}"] = r[m].rank(ascending=False)
    r.sort_values(TREES[-1], ascending=False).to_csv(out / "X5_permutation.csv", encoding="utf-8-sig")
    print(r.round(4).to_string())


# ---------------------------------------------------------------- X6 무작위 입력 위약

def placebo(raw, out: Path):
    df = _placebo_cols(raw)
    folds = [wf_fold(y) for y in (2018, 2019, 2020, 2021)]
    P0 = fit_models(df, folds, BASE, TREES, tag="PLC-base")
    I0 = combo_ics(P0, combos=[])
    rows = []
    for sd in (1, 2, 3):
        P = fit_models(df, folds, BASE + [f"{RANK}PLC{sd}"], TREES, tag=f"PLC{sd}")
        I = combo_ics(P, combos=[])
        for m in TREES:
            mean, t, _ = nw((I[m] - I0[m]).dropna().to_numpy())
            rows.append({"seed": sd, "model": m, "delta_V48": mean, "t": t})
    r = pd.DataFrame(rows); r.to_csv(out / "X6_placebo.csv", index=False, encoding="utf-8-sig")
    print(r.round(4).to_string(index=False))


# ---------------------------------------------------------------- X8 9개 항 묶음 효과

def bundle(raw, out: Path):
    df = build9(raw)
    folds = [wf_fold(y) for y in (2018, 2019, 2020, 2021)]
    B8 = [tcol(x, z) for x, z in REPLICATED]
    specs = {"base": BASE, "B8": BASE + B8, "C1": BASE + [f"{RANK}R_REV__S1"], "B8+C1": COLS25}
    I = {k: combo_ics(fit_models(df, folds, cols, ("ridge",) + TREES, tag=f"BND-{k}"),
                      combos=[f"ridge+{t}" for t in TREES]) for k, cols in specs.items()}
    rows = []
    for k in ("B8", "C1", "B8+C1"):
        for m in I[k].columns:
            d = (I[k][m] - I["base"][m]).dropna()
            mean, t, _ = nw(d.to_numpy())
            rows.append({"bundle": k, "model": m, "ic_base": I["base"][m].mean(), "ic_with": I[k][m].mean(),
                         "delta": mean, "t": t, "p_one": p_one(t),
                         "years_pos": int(sum(d[d.index.str[:4] == str(y)].mean() > 0 for y in (2018, 2019, 2020, 2021)))})
    r = pd.DataFrame(rows)
    single = r["model"].isin(("ridge",) + TREES)
    r.loc[single, "p_holm_9"] = holm(r.loc[single].set_index(["bundle", "model"])["p_one"]).to_numpy()
    r.to_csv(out / "X8_bundles.csv", index=False, encoding="utf-8-sig")
    print(r.round(4).to_string(index=False))


# ---------------------------------------------------------------- X9 R-CHECK 재검증 (Ridge·XGB 기준)

def regime_deltas(df, years, models):
    rows = []
    df = slim(df, BASE + REG + RNDREG)
    for y in years:
        for m in models:
            d0 = split_fold(df, wf_fold(y), BASE, target="rank", config=DEFAULT_CONFIG)
            b = ic(d0["meta_valid"].assign(target=d0["y_valid"].values, prediction=_fit_predict(m, d0, {}, MLP_SEEDS)))
            for spec in REG + RNDREG:
                d = split_fold(df, wf_fold(y), BASE + [spec], target="rank", config=DEFAULT_CONFIG)
                v = ic(d["meta_valid"].assign(target=d["y_valid"].values, prediction=_fit_predict(m, d, {}, MLP_SEEDS)))
                rows.append({"year": y, "model": m, "spec": spec, "delta": float((v - b).mean())})
        print(f"[X9] 국면 ΔIC {y} 완료", flush=True)
    return pd.DataFrame(rows)


def select_C(rd, prior_years, models):
    r = rd[rd["year"].isin(prior_years)]
    sel = []
    for spec in REG:
        ok = True
        for m in models:
            g = r[(r["model"] == m) & (r["spec"] == spec)]
            rnd = r[(r["model"] == m) & r["spec"].isin(RNDREG)].groupby("spec")["delta"].mean().max()
            if not ((g["delta"] > 0).all() and len(g) == len(prior_years) and g["delta"].mean() > rnd):
                ok = False
        if ok:
            sel.append(spec)
    return sel


def rcheck(raw, out: Path, n_rand=100):
    df = build_all(raw)
    J = ("ridge", "ridge+xgb")
    cm = pd.read_csv("/home/claude/work/recheck/B1_cond_monthly.csv", dtype={"date": str})   # 모델과 무관(재사용)
    f = out / "X9_regime_deltas_xgb.csv"
    if not f.exists():
        regime_deltas(df, (2017, 2018, 2019, 2020), ("xgb",)).to_csv(f, index=False)
    rd = pd.concat([pd.read_csv(f), pd.read_csv("/home/claude/work/recheck/B1_regime_deltas.csv").query("model == 'ridge'")])
    months_all = sorted(cm["date"].unique())
    chosen = {}
    for y in (2019, 2020, 2021):
        sB = select_B(cm, [m for m in months_all if m <= f"{y - 1}-12"])
        sC = select_C(rd, list(range(2017, y)), ("ridge", "xgb"))
        chosen[y] = {"B": [f"{x}|{z}" for x, z in sB], "C": [c[len(RANK) + 2:] for c in sC],
                     "cols": [tcol(x, z) for x, z in sB] + sC}
    (out / "X9_selected.json").write_text(json.dumps(chosen, ensure_ascii=False, indent=1), encoding="utf-8")
    f = out / "X9_wf_monthly.csv"
    if not f.exists():
        P = {m: [] for m in ("ridge", "xgb")}
        for y in (2019, 2020, 2021):
            Q = fit_models(df, [wf_fold(y)], BASE + chosen[y]["cols"], ("ridge", "xgb"), tag="X9-wf")
            for m in P:
                P[m].append(Q[m])
        combo_ics({m: pd.concat(v) for m, v in P.items()}, combos=["ridge+xgb"]).to_csv(f)
    W = pd.read_csv(f, index_col=0, dtype={0: str})
    I16 = pd.read_csv(out / "X_monthly_16.csv", index_col=0, dtype={0: str}).loc[W.index]
    I25 = pd.read_csv(out / "X_monthly_25.csv", index_col=0, dtype={0: str}).loc[W.index]
    rows = []
    for m in list(W.columns) + ["judge"]:
        cols = list(J) if m == "judge" else [m]
        dw = (W[cols] - I16[cols]).mean(axis=1); d9 = (I25[cols] - I16[cols]).mean(axis=1)
        mw, tw, se = nw(dw.to_numpy()); m9, t9, _ = nw(d9.to_numpy())
        rows.append({"model": m, "gain_fixed9": m9, "t_fixed9": t9, "gain_wf": mw, "t_wf": tw, "p_one_wf": p_one(tw),
                     "ratio": mw / m9 if m9 else np.nan, "ci_lo": mw - 1.96 * se, "ci_hi": mw + 1.96 * se,
                     **{f"gain_wf_{y}": dw[dw.index.str[:4] == str(y)].mean() for y in (2019, 2020, 2021)}})
    pd.DataFrame(rows).to_csv(out / "X9_B1_table.csv", index=False, encoding="utf-8-sig")
    # B2-a: 무작위 9개 (R-CHECK와 같은 시드 → 같은 항), Ridge·XGB
    f = out / "X9_B2a.csv"
    s = df[df["date"] >= "2015-07"]
    folds = [wf_fold(y) for y in (2018, 2019, 2020, 2021)]
    I0 = pd.read_csv(out / "X_monthly_16.csv", index_col=0, dtype={0: str})
    def metric(cols):
        I = combo_ics(fit_models(s, folds, cols, ("ridge", "xgb"), tag="B2a"), combos=["ridge+xgb"])
        return float(pd.DataFrame({m: I[m] - I0.loc[I.index, m] for m in J}).mean(axis=1).mean())
    rows = pd.read_csv(f).to_dict("records") if f.exists() else []
    have = {r["tag"] for r in rows}
    if "actual9" not in have:
        rows.append({"tag": "actual9", "metric": metric(COLS25)})
    for sd in range(n_rand):
        if f"rand{sd}" in have:
            continue
        rng = np.random.default_rng(1000 + sd)
        pick = [ALL_TERC[i] for i in rng.choice(len(ALL_TERC), 8, replace=False)]
        rows.append({"tag": f"rand{sd}", "metric": metric(BASE + [tcol(x, z) for x, z in pick] + [REG[rng.integers(len(REG))]])})
        if sd % 10 == 9:
            pd.DataFrame(rows).to_csv(f, index=False); print(f"[B2a] {sd + 1}", flush=True)
    pd.DataFrame(rows).to_csv(f, index=False)


# ---------------------------------------------------------------- X10 누수 (XGB, 25개)

def leak(raw, out: Path):
    rows = []
    A, B = build9(raw), build9(perturb_after(raw, "2020-12", 7))
    folds = [wf_fold(y) for y in (2018, 2019, 2020)]
    t0 = TREES[0]
    pa, pb = fit_models(A, folds, COLS25, (t0,), "L-a")[t0], fit_models(B, folds, COLS25, (t0,), "L-b")[t0]
    rows.append({"check": "2020-12 이후 교란 → 2018~2020 예측", "n": len(pa),
                 "max_abs_diff": float(np.abs(pa["prediction"].to_numpy() - pb["prediction"].to_numpy()).max())})
    rng = np.random.default_rng(11)
    for y in (2018, 2019, 2020, 2021):
        p = raw.copy(); w = (p["date"].str[:4] == str(y)) & p["target"].notna()
        p.loc[w, "target"] = rng.normal(0, 0.1, int(w.sum()))
        a = fit_models(A, [wf_fold(y)], COLS25, (t0,), "L")[t0]; b = fit_models(build9(p), [wf_fold(y)], COLS25, (t0,), "L")[t0]
        rows.append({"check": f"{y}년 수익률 교란 → {y} 예측", "n": len(a),
                     "max_abs_diff": float(np.abs(a["prediction"].to_numpy() - b["prediction"].to_numpy()).max())})
    r = pd.DataFrame(rows); r["pass"] = r["max_abs_diff"] == 0
    r.to_csv(out / "X10_leak.csv", index=False, encoding="utf-8-sig"); print(r.to_string(index=False))


# ---------------------------------------------------------------- X11 가설 A 10쌍 (보고 전용)

def pairs(raw, out: Path):
    df = add_pair_terms(raw)
    folds = [wf_fold(y) for y in (2018, 2019, 2020, 2021)]
    t0 = TREES[0]
    I0 = combo_ics(fit_models(df, folds, BASE, (t0,), "A-base"), combos=[])
    rows = []
    for k, x, z, _ in PAIRS:
        I = combo_ics(fit_models(df, folds, BASE + [f"{RANK}I{k}"], (t0,), f"A{k}"), combos=[])
        mean, t, _ = nw((I[t0] - I0[t0]).dropna().to_numpy())
        rows.append({"pair": k, "x": x, "z": z, "model": t0, "delta": mean, "t": t, "p_one": p_one(t)})
    r = pd.DataFrame(rows); r["p_holm"] = holm(r.set_index("pair")["p_one"]).to_numpy()
    r.to_csv(out / f"X11_pairs_{t0}.csv", index=False, encoding="utf-8-sig"); print(r.round(4).to_string(index=False))


def tvn(raw, out: Path):
    """학습 구간 IC vs 다음 해 IC (TREES, 16·25)."""
    df = build9(raw); rows = []
    for tag, cols in (("16", BASE), ("25", COLS25)):
        s = slim(df, cols)
        for y in (2018, 2019, 2020, 2021):
            d = split_fold(s, wf_fold(y), cols, target="rank", config=DEFAULT_CONFIG)
            mt = d["meta_train"].assign(target=s.loc[d["X_train"].index, "target"].values)
            for m in TREES:
                pv, ms = _fit_predict(m, d, {}, MLP_SEEDS, return_models=True)
                rows.append({"inputs": tag, "year": y, "model": m,
                             "ic_train": ic(mt.assign(prediction=ms[0].predict(d["X_train"]))).mean(),
                             "ic_next": ic(d["meta_valid"].assign(target=d["y_valid"].values, prediction=pv)).mean()})
    r = pd.DataFrame(rows); r["gap"] = r["ic_train"] - r["ic_next"]
    r.to_csv(out / "X_train_vs_next.csv", index=False, encoding="utf-8-sig")


def rcheck_rf(raw, out: Path, n_rand=10):
    """(11/25 RF 단일 실행, 사전 기록) R-CHECK 재판정을 Ridge·Ridge+RF 기준으로.
    선택은 R-CHECK(11/24, Ridge·GBRT 기준)에서 해마다 고른 항을 그대로 쓰고, 평가 모델만 RF로 바꾼다.
    B2-a는 계산량 때문에 시드 10개(R-CHECK와 같은 시드 0~9 → 같은 항, 11/25 실행 전 30 → 10 변경)."""
    df = build_all(raw); t0 = TREES[0]; J = ("ridge", f"ridge+{t0}")
    sel = json.loads(Path("/home/claude/work/recheck/B1_selected.json").read_text(encoding="utf-8"))
    base_dir = Path("/home/claude/work/xswap")
    f = out / "X9_wf_monthly.csv"
    if not f.exists():
        P = {m: [] for m in ("ridge", t0)}
        for y in (2019, 2020, 2021):
            Q = fit_models(df, [wf_fold(y)], BASE + sel[str(y)]["cols"], ("ridge", t0), tag="X9-wf")
            for m in P:
                P[m].append(Q[m])
        combo_ics({m: pd.concat(v) for m, v in P.items()}, combos=[f"ridge+{t0}"]).to_csv(f)
    W = pd.read_csv(f, index_col=0, dtype={0: str})
    I16 = pd.read_csv(base_dir / "X_monthly_16.csv", index_col=0, dtype={0: str})
    I25 = pd.read_csv(base_dir / "X_monthly_25.csv", index_col=0, dtype={0: str})
    rows = []
    for m in list(W.columns) + ["judge"]:
        cols = list(J) if m == "judge" else [m]
        dw = (W[cols] - I16.loc[W.index, cols]).mean(axis=1); d9 = (I25.loc[W.index, cols] - I16.loc[W.index, cols]).mean(axis=1)
        mw, tw, se = nw(dw.to_numpy()); m9, t9, _ = nw(d9.to_numpy())
        rows.append({"model": m, "gain_fixed9": m9, "t_fixed9": t9, "gain_wf": mw, "t_wf": tw, "p_one_wf": p_one(tw),
                     "ratio": mw / m9 if m9 else np.nan, "ci_lo": mw - 1.96 * se, "ci_hi": mw + 1.96 * se,
                     **{f"gain_wf_{y}": dw[dw.index.str[:4] == str(y)].mean() for y in (2019, 2020, 2021)}})
    pd.DataFrame(rows).to_csv(out / "X9_B1_table.csv", index=False, encoding="utf-8-sig")
    f = out / "X9_B2a.csv"
    s = df[df["date"] >= "2015-07"]
    folds = [wf_fold(y) for y in (2018, 2019, 2020, 2021)]
    def metric(cols):
        I = combo_ics(fit_models(s, folds, cols, ("ridge", t0), tag="B2a"), combos=[f"ridge+{t0}"])
        return float(pd.DataFrame({m: I[m] - I16.loc[I.index, m] for m in J}).mean(axis=1).mean())
    rows = pd.read_csv(f).to_dict("records") if f.exists() else []
    have = {r["tag"] for r in rows}
    if "actual9" not in have:
        rows.append({"tag": "actual9", "metric": metric(COLS25)})
    for sd in range(n_rand):
        if f"rand{sd}" in have:
            continue
        rng = np.random.default_rng(1000 + sd)
        pick = [ALL_TERC[i] for i in rng.choice(len(ALL_TERC), 8, replace=False)]
        rows.append({"tag": f"rand{sd}", "metric": metric(BASE + [tcol(x, z) for x, z in pick] + [REG[rng.integers(len(REG))]])})
        pd.DataFrame(rows).to_csv(f, index=False); print(f"[B2a] {sd + 1}/{n_rand}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step"); ap.add_argument("--panel", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--trees", default="gbrt,xgb")
    a = ap.parse_args(argv)
    global TREES
    TREES = tuple(a.trees.split(","))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fn = {"base": base, "single": single, "ni": ni, "fold3": fold3, "perm": perm, "placebo": placebo,
          "bundle": bundle, "rcheck": rcheck, "leak": leak, "pairs": pairs, "tvn": tvn, "rcheck_rf": rcheck_rf}[a.step]
    fn(load_panel(a.panel), out)


if __name__ == "__main__":
    main()
