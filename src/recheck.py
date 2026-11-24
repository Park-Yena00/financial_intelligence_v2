"""과적합·미래정보 누수 재점검 R-CHECK (2026-11-24, 규칙은 docs/PIPELINE.md 'R-CHECK'에 사전 기록). Test 미사용.

  python -m src.recheck <단계> --panel <패널> --out <폴더> [--raw <교수님 자료 폴더>] [--ext <외부 자료 폴더>]
  단계: base | a1 | a2 | a3 | a4 | a6 | b1 | b2a | b2b | b4 | b5 | judge
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG
from src.evaluation import calculate_monthly_ic, newey_west_tstat
from src.explore import REPLICATED, add_random_regime_terms, add_regime_terms, add_tercile_terms
from src.factors import FROZEN_FACTORS
from src.final25 import COLS25, TERMS
from src.interaction import _fit_predict, wf_fold
from src.model import MLP_SEEDS
from src.pipeline import split_fold
from src.procedures import GRID_C1, GRID_C2, _fit_mlp, _fit_tree, _rank, select_grid
from src.screening import BASE, RANK, bh, conditional_grid, p_one, summarize_conditional
from src.stage2_panel import load_panel

LAGS = DEFAULT_CONFIG.newey_west_lags
MIN = DEFAULT_CONFIG.ic_min_assets
START = "2015-07"
MODELS = ("ridge", "gbrt", "mlp")
ENS = {"ridge+gbrt": ("ridge", "gbrt"), "ridge+mlp": ("ridge", "mlp"), "gbrt+mlp": ("gbrt", "mlp"),
       "ridge+gbrt+mlp": ("ridge", "gbrt", "mlp"), "P-D2": ("ridge", "P-C1", "P-C2")}
ALL_TERC = [(x, z) for x in FROZEN_FACTORS for z in FROZEN_FACTORS if x != z]
REG = [f"{RANK}R_{f}__{s}" for s in ("S1", "S2", "S3") for f in FROZEN_FACTORS]
RNDREG = [f"{RANK}RP_{f}__{s}" for s in (1, 2) for f in FROZEN_FACTORS]
JUDGE = ("ridge", "ridge+gbrt")   # 판정 지표 모델(위약 효과 없음)


def slim(df, cols):
    """필요한 열·기간만 (split_fold가 전체 열을 복사하지 않도록). 학습 시작 이전 행은 쓰이지 않는다."""
    keep = ["date", "asset_id", "target", "period"] + [c for c in dict.fromkeys(cols) if c not in ("date", "asset_id", "target", "period")]
    return df.loc[df["date"] >= START, keep]


def tcol(x, z):
    return f"{RANK}T_{x}__{z}"


def build_all(df: pd.DataFrame) -> pd.DataFrame:
    """9개 항 포함 모든 후보 항(분위형 240, 국면 48, 난수 국면 32). 국면은 2001년부터의 전체 이력으로 계산."""
    df, _ = add_tercile_terms(df, ALL_TERC)
    df, _ = add_regime_terms(df)
    df, _ = add_random_regime_terms(df)
    return df


def build9(df: pd.DataFrame) -> pd.DataFrame:
    df, _ = add_tercile_terms(df, REPLICATED)
    df, _ = add_regime_terms(df)
    return df


def ic(P: pd.DataFrame) -> pd.Series:
    return calculate_monthly_ic(P, min_assets=MIN).set_index("date")["ic"]


def fit_year(df, y, cols, models=MODELS, procs=True):
    """연도 y 예측: {모델: DataFrame(date, asset_id, target, prediction)}, 선택 로그."""
    out, log = {}, {}
    df = slim(df, cols)
    d = split_fold(df, wf_fold(y), cols, target="rank", config=DEFAULT_CONFIG)
    meta = d["meta_valid"].assign(target=d["y_valid"].values)
    for m in models:
        out[m] = meta.assign(prediction=_fit_predict(m, d, {}, MLP_SEEDS))
    if procs and y >= 2019:
        for name, grid, fit in (("P-C1", GRID_C1, _fit_tree), ("P-C2", GRID_C2, _fit_mlp)):
            do, pred, k, sc = select_grid(df, y, cols, grid, fit)
            out[name] = do["meta_valid"].assign(target=do["y_valid"].values, prediction=pred)
            log[name] = str(grid[k])
    return out, log


def ens_ic(P: dict) -> dict:
    """모델별·앙상블(월별 순위 평균) 월별 IC."""
    I = {m: ic(p) for m, p in P.items()}
    R = {m: p.assign(r=_rank(p)).set_index(["date", "asset_id"]) for m, p in P.items()}
    for name, comp in ENS.items():
        if not all(c in R for c in comp):
            continue
        j = pd.concat([R[c]["r"].rename(c) for c in comp], axis=1, join="inner")
        e = pd.DataFrame({"target": R[comp[0]]["target"].reindex(j.index), "prediction": j.mean(axis=1)}).reset_index()
        I[name] = ic(e)
    return I


def run_years(df, years, cols, models=MODELS, procs=True, tag=""):
    preds, logs = {}, []
    for y in years:
        P, lg = fit_year(df, y, cols(y) if callable(cols) else cols, models, procs)
        for m, p in P.items():
            preds.setdefault(m, []).append(p.assign(year=y))
        logs.append({"year": y, **lg})
        print(f"[{tag}] {y} 완료 {lg}", flush=True)
    return {m: pd.concat(v, ignore_index=True) for m, v in preds.items()}, logs


def monthly_table(preds: dict) -> pd.DataFrame:
    I = {}
    for m in preds:
        I[m] = ic(preds[m])
    I.update({k: v for k, v in ens_ic({m: preds[m] for m in preds}).items() if k not in I})
    return pd.DataFrame(I).sort_index()


def nw(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    t = newey_west_tstat(v, LAGS)
    return v.mean(), t, (v.mean() / t if t and np.isfinite(t) and t != 0 else np.nan)


# ---------------------------------------------------------------- 기준 실행 (16개·25개 고정, 2018~2021)

def base(raw, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    df = build9(raw)
    for tag, cols in (("16", BASE), ("25", COLS25)):
        f = out / f"base{tag}_monthly.csv"
        if f.exists():
            continue
        preds, logs = run_years(df, (2018, 2019, 2020, 2021), cols, tag=f"base{tag}")
        for m, p in preds.items():
            p.to_csv(out / f"base{tag}_pred_{m}.csv.gz", index=False)
        pd.DataFrame(logs).to_csv(out / f"base{tag}_log.csv", index=False)
        monthly_table(preds).to_csv(f)


def load_base(out: Path, tag: str) -> dict:
    P = {}
    for f in out.glob(f"base{tag}_pred_*.csv.gz"):
        P[f.name[len(f"base{tag}_pred_"):-7]] = pd.read_csv(f, dtype={"asset_id": str, "date": str})
    return P


# ---------------------------------------------------------------- A. 누수

def perturb_after(raw, T, seed):
    rng = np.random.default_rng(seed)
    p = raw.copy()
    fut = p["date"] > T
    num = [c for c in p.columns if c.startswith(("f_raw_", "f_rank_"))] + ["target"]
    p.loc[fut, num] = rng.normal(0, 1, size=(int(fut.sum()), len(num)))
    return p


def a1(raw, out: Path):
    A = build9(raw)
    rows = []
    for i, T in enumerate(("2017-12", "2018-12", "2019-12", "2020-12")):
        B = build9(perturb_after(raw, T, 100 + i))
        past, fut = A["date"] <= T, A["date"] > T
        for c in TERMS:
            rows.append({"T": T, "term": c[len(RANK):], "n_past": int(past.sum()),
                         "max_abs_diff_past": float((A.loc[past, c] - B.loc[past, c]).abs().max()),
                         "share_changed_future": float((A.loc[fut, c] != B.loc[fut, c]).mean())})
    r = pd.DataFrame(rows)
    r["pass"] = (r["max_abs_diff_past"] == 0) & (r["share_changed_future"] > 0)
    r.to_csv(out / "A1_terms_perturb.csv", index=False, encoding="utf-8-sig")
    print(r.groupby("T")["pass"].agg(["sum", "count"]), flush=True)


def _cmp(PA, PB, LA, LB, label):
    rows = []
    for m in PA:
        a, b = PA[m], PB[m]
        same_rows = (a[["date", "asset_id"]].to_numpy() == b[["date", "asset_id"]].to_numpy()).all()
        rows.append({"check": label, "model": m, "n": len(a), "rows_equal": bool(same_rows),
                     "max_abs_diff": float(np.abs(a["prediction"].to_numpy() - b["prediction"].to_numpy()).max())})
    for la, lb in zip(LA, LB):
        for k in la:
            if k == "year":
                continue
            rows.append({"check": label, "model": f"{k} 선택({la['year']})", "n": 1,
                         "rows_equal": True, "max_abs_diff": 0.0 if la[k] == lb[k] else 1.0,
                         "note": f"{la[k]} vs {lb[k]}"})
    return rows


def a2(raw, out: Path):
    T = "2020-12"
    A, B = build9(raw), build9(perturb_after(raw, T, 7))
    PA, LA = run_years(A, (2018, 2019, 2020), COLS25, tag="A2-orig")
    PB, LB = run_years(B, (2018, 2019, 2020), COLS25, tag="A2-pert")
    rows = _cmp(PA, PB, LA, LB, f"A2 {T} 이후 교란")
    IA, IB = monthly_table(PA), monthly_table(PB)
    for k in ENS:
        if k in IA:
            rows.append({"check": "A2 앙상블 월별 IC", "model": k, "n": int(IA[k].notna().sum()), "rows_equal": True,
                         "max_abs_diff": float((IA[k] - IB[k]).abs().max())})
    r = pd.DataFrame(rows); r["pass"] = r["rows_equal"] & (r["max_abs_diff"] == 0)
    r.to_csv(out / "A2_pred_perturb.csv", index=False, encoding="utf-8-sig")
    print(r.to_string(index=False), flush=True)


def a3(raw, out: Path):
    rng = np.random.default_rng(11)
    A = build9(raw)
    rows = []
    for y in (2018, 2019, 2020, 2021):
        p = raw.copy()
        f = (p["date"].str[:4] == str(y)) & p["target"].notna()
        p.loc[f, "target"] = rng.normal(0, 0.1, int(f.sum()))
        PA, LA = fit_year(A, y, COLS25)
        PB, LB = fit_year(build9(p), y, COLS25)
        LA["year"] = LB["year"] = y
        rows += _cmp(PA, PB, [LA], [LB], f"A3 {y}년 수익률 교란")
        print(f"[A3] {y} 완료", flush=True)
    r = pd.DataFrame(rows); r["pass"] = r["rows_equal"] & (r["max_abs_diff"] == 0)
    r.to_csv(out / "A3_target_perturb.csv", index=False, encoding="utf-8-sig")
    print(r.to_string(index=False), flush=True)


def a4(raw, out: Path, raw_dir: str):
    d = Path(raw_dir)
    ret = pd.concat([pd.read_csv(d / f"{p}__adjusted_monthly_return.csv", dtype={"month": str})
                     for p in ("warmup_2000", "train_2001_2021")])
    long = ret.melt(id_vars="month", var_name="asset_id", value_name="r")
    long["date"] = pd.to_datetime(long["month"]).dt.strftime("%Y-%m")
    long = long.dropna(subset=["r"]).set_index(["asset_id", "date"])["r"]
    p = raw[["date", "asset_id", "target", "f_raw_REV"]].copy()
    prev = (pd.to_datetime(p["date"]) - pd.offsets.MonthBegin(1)).dt.strftime("%Y-%m")
    p["src_t"] = long.reindex(pd.MultiIndex.from_arrays([p["asset_id"], p["date"]])).to_numpy()
    p["src_tm1"] = long.reindex(pd.MultiIndex.from_arrays([p["asset_id"], prev])).to_numpy()
    scale = 100.0 if np.nanmedian(np.abs(p["src_t"])) > 1 and np.nanmedian(np.abs(p["target"])) < 1 else 1.0
    p["src_t"] /= scale; p["src_tm1"] /= scale
    tgt = p["target"].notna()
    dt = (p.loc[tgt, "target"] - p.loc[tgt, "src_t"]).abs()
    # 단기반전: 월별 1·99% 절단 경계에 걸리지 않은 행만
    g = p.groupby("date")["f_raw_REV"]
    inner = (p["f_raw_REV"] > g.transform("min")) & (p["f_raw_REV"] < g.transform("max"))
    dr = (p.loc[inner, "f_raw_REV"] - p.loc[inner, "src_tm1"]).abs()
    res = {"target_rows": int(tgt.sum()), "target_src_missing": int(p.loc[tgt, "src_t"].isna().sum()),
           "target_max_abs_diff": float(dt.max()), "target_n_diff_gt_1e-9": int((dt > 1e-9).sum()),
           "rev_rows_unclipped": int(inner.sum()), "rev_max_abs_diff": float(dr.max()),
           "rev_n_diff_gt_1e-9": int((dr > 1e-9).sum()), "unit_scale": scale}
    # 같은 달 수익률과 단기반전이 같다면 1개월 밀린 것(누수) — 대조용
    dw = (p.loc[inner, "f_raw_REV"] - p.loc[inner, "src_t"]).abs()
    res["rev_vs_same_month_share_equal"] = float((dw < 1e-9).mean())
    (out / "A4_alignment.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    s = p[tgt & inner].sample(50, random_state=0)[["asset_id", "date", "target", "src_t", "f_raw_REV", "src_tm1"]]
    s.to_csv(out / "A4_sample50.csv", index=False, encoding="utf-8-sig")
    print(res, flush=True)


def a6(out: Path, raw_dir: str, ext_dir: str, ref_panel: str):
    import src.factors.fundamental as fu
    from src.asof import first_usable_month as fum
    from src.data_loader import load_data
    from src.ingest.standard import load_external
    from src.pipeline import build_feature_table
    panel = load_data(raw_dir, include_test=False)
    ext = load_external(ext_dir, include_test=False)
    cols = ["date", "asset_id", "target"] + [f"f_raw_{x}" for x in FROZEN_FACTORS] + [f"f_rank_{x}" for x in FROZEN_FACTORS]
    rows = []
    for k in (0, 1, 2):
        f = out / f"A6_panel_lag{k}.csv.gz"
        if not f.exists():
            fu.first_usable_month = (lambda a, config=DEFAULT_CONFIG, _k=k: fum(a, config) + _k)
            feat, _ = build_feature_table(panel, ext, list(FROZEN_FACTORS), verbose=False)
            fu.first_usable_month = fum
            feat = feat[(feat["date"] >= "2001-01") & (feat["date"] <= "2021-12")][cols].rename(columns={"target": "ret_t"})
            feat.to_csv(f, index=False)
        df = build9(load_panel(str(f)))
        if k == 0:   # 재생성 패널이 기존 패널과 같은지
            ref = load_panel(ref_panel)
            m = df[["date", "asset_id"] + BASE].merge(ref[["date", "asset_id"] + BASE], on=["date", "asset_id"])
            same = {c: float(np.nanmax(np.abs(m[c + "_x"] - m[c + "_y"]))) for c in BASE}
            (out / "A6_lag0_vs_ref.json").write_text(json.dumps(same, indent=1), encoding="utf-8")
        preds, _ = run_years(df, (2018, 2019, 2020, 2021), COLS25, procs=False, tag=f"A6-lag{k}")
        I = monthly_table(preds)
        for m in I.columns:
            rows.append({"lag_extra_months": k, "model": m, "ic_v48": I[m].mean()})
    r = pd.DataFrame(rows).pivot(index="model", columns="lag_extra_months", values="ic_v48")
    r["diff_lag1"] = r[1] - r[0]; r["diff_lag2"] = r[2] - r[0]
    r.to_csv(out / "A6_fundamental_lag.csv", encoding="utf-8-sig")
    print(r.round(4).to_string(), flush=True)


# ---------------------------------------------------------------- B. 선택 과적합

def select_B(cm: pd.DataFrame, months: list) -> list:
    """조건부 IC 월별 표 cm에서 months만 써서 발견(앞 60%, BH 10%) → 확인(뒤 40%, 같은 부호·|t|>1.96)."""
    n = len(months); nd = int(round(0.6 * n))
    disc = summarize_conditional(cm[cm["date"].isin(months[:nd])])
    disc["bh"] = bh(disc.set_index(["x", "z"])["p_two"]).reindex(disc.set_index(["x", "z"]).index).fillna(False).astype(bool).to_numpy()
    cand = disc[disc["bh"]]
    conf = summarize_conditional(cm[cm["date"].isin(months[nd:])]).set_index(["x", "z"])
    sel = []
    for _, r in cand.iterrows():
        c = conf.loc[(r["x"], r["z"])]
        if np.sign(c["d_mean"]) == np.sign(r["d_mean"]) and abs(c["t"]) > 1.96:
            sel.append((r["x"], r["z"]))
    return sel


def regime_deltas(df, years, tag) -> pd.DataFrame:
    """국면 항 48개·난수 국면 32개를 16개에 하나씩 더한 ΔIC (Ridge·GBRT), 연도별 평균."""
    rows = []
    df = slim(df, BASE + REG + RNDREG)
    for y in years:
        for m in ("ridge", "gbrt"):
            base_ic = None
            for spec in ["base"] + REG + RNDREG:
                cols = BASE if spec == "base" else BASE + [spec]
                d = split_fold(df, wf_fold(y), cols, target="rank", config=DEFAULT_CONFIG)
                v = ic(d["meta_valid"].assign(target=d["y_valid"].values, prediction=_fit_predict(m, d, {}, MLP_SEEDS)))
                if spec == "base":
                    base_ic = v; continue
                rows.append({"year": y, "model": m, "spec": spec, "delta": float((v - base_ic).mean())})
        print(f"[{tag}] 국면 ΔIC {y} 완료", flush=True)
    return pd.DataFrame(rows)


def select_C(rd: pd.DataFrame, prior_years) -> list:
    r = rd[rd["year"].isin(prior_years)]
    sel = []
    for spec in REG:
        ok = True
        for m in ("ridge", "gbrt"):
            g = r[(r["model"] == m) & (r["spec"] == spec)]
            rnd = r[(r["model"] == m) & r["spec"].isin(RNDREG)].groupby("spec")["delta"].mean().max()
            if not ((g["delta"] > 0).all() and len(g) == len(prior_years) and g["delta"].mean() > rnd):
                ok = False
        if ok:
            sel.append(spec)
    return sel


def b1(raw, out: Path):
    df = build_all(raw)
    f = out / "B1_cond_monthly.csv"
    if not f.exists():
        conditional_grid(df, START, "2020-12").to_csv(f, index=False)
    cm = pd.read_csv(f, dtype={"date": str})
    f = out / "B1_regime_deltas.csv"
    if not f.exists():
        regime_deltas(df, (2017, 2018, 2019, 2020), "B1").to_csv(f, index=False)
    rd = pd.read_csv(f)
    months_all = sorted(cm["date"].unique())
    chosen = {}
    for y in (2019, 2020, 2021):
        months = [m for m in months_all if m <= f"{y - 1}-12"]
        sB = select_B(cm, months)
        sC = select_C(rd, list(range(2017, y)))
        chosen[y] = {"B": [f"{x}|{z}" for x, z in sB], "C": [c[len(RANK) + 2:] for c in sC],
                     "cols": [tcol(x, z) for x, z in sB] + sC,
                     "overlap_with_9": len(set([tcol(x, z) for x, z in sB] + sC) & set(TERMS)),
                     "n_months_disc_conf": [int(round(0.6 * len(months))), len(months) - int(round(0.6 * len(months)))]}
        print(y, {k: v for k, v in chosen[y].items() if k != "cols"}, flush=True)
    (out / "B1_selected.json").write_text(json.dumps(chosen, ensure_ascii=False, indent=1), encoding="utf-8")
    f = out / "B1_wf_monthly.csv"
    if not f.exists():
        preds, logs = run_years(df, (2019, 2020, 2021), lambda y: BASE + chosen[y]["cols"], tag="B1-wf")
        pd.DataFrame(logs).to_csv(out / "B1_wf_log.csv", index=False)
        monthly_table(preds).to_csv(f)


def b2a(raw, out: Path, n=100):
    df = build_all(raw)
    df = df[df["date"] >= START].copy()
    f = out / "B2a_random.csv"
    done = pd.read_csv(f) if f.exists() else pd.DataFrame()
    rows = done.to_dict("records")
    base_ic = {}
    for y in (2018, 2019, 2020, 2021):
        P, _ = fit_year(df, y, BASE, ("ridge", "gbrt"), procs=False)
        base_ic[y] = P
    B16 = {m: pd.concat([base_ic[y][m] for y in base_ic]) for m in ("ridge", "gbrt")}
    I16 = ens_ic(B16)

    def metric(cols, tag):
        P = {m: [] for m in ("ridge", "gbrt")}
        for y in (2018, 2019, 2020, 2021):
            Q, _ = fit_year(df, y, cols, ("ridge", "gbrt"), procs=False)
            for m in P:
                P[m].append(Q[m])
        I = ens_ic({m: pd.concat(v) for m, v in P.items()})
        dl = pd.DataFrame({m: I[m] - I16[m] for m in ("ridge", "gbrt", "ridge+gbrt")})
        return {"tag": tag, **{f"d_{m}": dl[m].mean() for m in dl}, "metric": dl[list(JUDGE)].mean(axis=1).mean()}

    if not any(r["tag"] == "actual9" for r in rows):
        rows.append(metric(COLS25, "actual9"))
    have = {r["tag"] for r in rows}
    for s in range(n):
        if f"rand{s}" in have:
            continue
        rng = np.random.default_rng(1000 + s)
        pick = [ALL_TERC[i] for i in rng.choice(len(ALL_TERC), 8, replace=False)]
        cols = BASE + [tcol(x, z) for x, z in pick] + [REG[rng.integers(len(REG))]]
        rows.append({**metric(cols, f"rand{s}"), "terms": ";".join(c[len(RANK):] for c in cols[16:])})
        if s % 10 == 9:
            pd.DataFrame(rows).to_csv(f, index=False); print(f"[B2a] {s + 1}/{n}", flush=True)
    pd.DataFrame(rows).to_csv(f, index=False)


def b2b(raw, out: Path, n=20):
    import os
    lo, hi = map(int, os.environ.get("RECHECK_B2B_SEEDS", f"0,{n}").split(","))   # 병렬 실행용 시드 범위
    df_real = build_all(raw)
    f = out / ("B2b_shuffled.csv" if (lo, hi) == (0, n) else f"B2b_shuffled_{lo}_{hi}.csv")
    rows = pd.read_csv(f).to_dict("records") if f.exists() else []
    have = {r["seed"] for r in rows}
    sub = df_real[df_real["date"] >= START]
    B16 = {m: [] for m in ("ridge", "gbrt")}
    for y in (2019, 2020, 2021):
        P, _ = fit_year(sub, y, BASE, ("ridge", "gbrt"), procs=False)
        for m in B16:
            B16[m].append(P[m])
    I16 = ens_ic({m: pd.concat(v) for m, v in B16.items()})
    for s in range(lo, hi):
        if s in have:
            continue
        rng = np.random.default_rng(2000 + s)
        sh = raw.copy()
        w = (sh["date"] >= START) & (sh["date"] <= "2018-12") & sh["target"].notna()
        sh.loc[w, "target"] = sh.loc[w].groupby("date")["target"].transform(lambda v: v.sample(frac=1, random_state=int(rng.integers(1 << 30))).to_numpy())
        dsh = build_all(sh)
        cm = conditional_grid(dsh, START, "2018-12")
        sB = select_B(cm, sorted(cm["date"].unique()))
        sC = select_C(regime_deltas(dsh, (2017, 2018), f"B2b-{s}"), [2017, 2018])
        cols = [tcol(x, z) for x, z in sB] + sC
        rec = {"seed": s, "n_B": len(sB), "n_C": len(sC), "terms": ";".join(c[len(RANK):] for c in cols)}
        if cols:
            P = {m: [] for m in ("ridge", "gbrt")}
            for y in (2019, 2020, 2021):
                Q, _ = fit_year(sub, y, BASE + cols, ("ridge", "gbrt"), procs=False)
                for m in P:
                    P[m].append(Q[m])
            I = ens_ic({m: pd.concat(v) for m, v in P.items()})
            dl = pd.DataFrame({m: I[m] - I16[m] for m in ("ridge", "gbrt", "ridge+gbrt")})
            rec.update({f"d_{m}": dl[m].mean() for m in dl}, metric=dl[list(JUDGE)].mean(axis=1).mean())
        else:
            rec.update({"d_ridge": 0.0, "d_gbrt": 0.0, "d_ridge+gbrt": 0.0, "metric": 0.0})
        rows.append(rec)
        pd.DataFrame(rows).to_csv(f, index=False)
        print(f"[B2b] {s} {rec}", flush=True)


def b5(raw, out: Path):
    """학습 구간 IC vs 다음 해 IC (16 vs 25), 세 모델 + P-C1(선택 설정)."""
    df = build9(raw)
    log25 = pd.read_csv(out / "base25_log.csv"); log16 = pd.read_csv(out / "base16_log.csv")
    rows = []
    for tag, cols, lg in (("16", BASE, log16), ("25", COLS25, log25)):
        for y in (2018, 2019, 2020, 2021):
            d = split_fold(df, wf_fold(y), cols, target="rank", config=DEFAULT_CONFIG)
            mt = d["meta_train"].assign(target=df.loc[d["X_train"].index, "target"].values)
            specs = [(m, {}) for m in MODELS]
            if y >= 2019:
                specs.append(("P-C1", eval(lg.set_index("year").loc[y, "P-C1"])))
            for m, prm in specs:
                name = "gbrt" if m == "P-C1" else m
                pv, ms = _fit_predict(name, d, prm, MLP_SEEDS, return_models=True)
                ptr = np.mean(np.column_stack([mm.predict(d["X_train"]) for mm in ms]), axis=1)
                rows.append({"inputs": tag, "year": y, "model": m,
                             "ic_train": ic(mt.assign(prediction=ptr)).mean(),
                             "ic_next": ic(d["meta_valid"].assign(target=d["y_valid"].values, prediction=pv)).mean()})
        print(f"[B5] {tag} 완료", flush=True)
    r = pd.DataFrame(rows); r["gap"] = r["ic_train"] - r["ic_next"]
    r.to_csv(out / "B5_train_vs_next.csv", index=False, encoding="utf-8-sig")
    print(r.groupby(["model", "inputs"])[["ic_train", "ic_next", "gap"]].mean().round(4).to_string(), flush=True)


def b4(raw, out: Path):
    I16 = pd.read_csv(out / "base16_monthly.csv", index_col=0, dtype={0: str})
    I25 = pd.read_csv(out / "base25_monthly.csv", index_col=0, dtype={0: str})
    models = ["ridge", "gbrt", "mlp", "ridge+gbrt", "ridge+mlp", "gbrt+mlp", "ridge+gbrt+mlp"]
    D = (I25[models] - I16[models]).dropna(how="all")
    D["judge"] = D[list(JUDGE)].mean(axis=1)
    rows = []
    for m in D.columns:
        v = D[m].dropna()
        top5 = v.sort_values(ascending=False).head(5).sum()
        r = {"model": m, "delta_v48": v.mean(), "share_pos_months": (v > 0).mean(),
             "top5_months_share_of_total": top5 / v.sum() if v.sum() else np.nan,
             "excl_2020_02_06": v[~v.index.isin([f"2020-0{i}" for i in range(2, 7)])].mean()}
        for y in (2018, 2019, 2020, 2021):
            r[f"excl_{y}"] = v[v.index.str[:4] != str(y)].mean()
        rows.append(r)
    pd.DataFrame(rows).to_csv(out / "B4_concentration.csv", index=False, encoding="utf-8-sig")
    # 종목군별 (규모·거래회전율 3분위, 그 달 기준)
    df = raw[["date", "asset_id", f"{RANK}SIZE", f"{RANK}TURNOVER"]]
    P16, P25 = load_base(out, "16"), load_base(out, "25")
    rows = []
    for g in ("SIZE", "TURNOVER"):
        for m in ("ridge", "gbrt", "mlp"):
            for tag, P in (("16", P16), ("25", P25)):
                p = P[m].merge(df, on=["date", "asset_id"])
                p["grp"] = p.groupby("date")[f"{RANK}{g}"].transform(lambda v: pd.qcut(v.rank(method="first"), 3, labels=["하", "중", "상"]))
                for k, gg in p.groupby("grp", observed=True):
                    rows.append({"group": g, "tercile": k, "model": m, "inputs": tag, "ic": ic(gg).mean()})
    s = pd.DataFrame(rows).pivot_table(index=["group", "tercile", "model"], columns="inputs", values="ic")
    s["delta"] = s["25"] - s["16"]
    s.to_csv(out / "B4_subgroups.csv", encoding="utf-8-sig")
    print(pd.DataFrame(rows).groupby("inputs").size(), flush=True)


def judge(out: Path):
    W = pd.read_csv(out / "B1_wf_monthly.csv", index_col=0, dtype={0: str})
    I16 = pd.read_csv(out / "base16_monthly.csv", index_col=0, dtype={0: str}).loc[W.index]
    I25 = pd.read_csv(out / "base25_monthly.csv", index_col=0, dtype={0: str}).loc[W.index]
    rows = []
    for m in list(W.columns) + ["judge"]:
        if m == "judge":
            dw = (W[list(JUDGE)] - I16[list(JUDGE)]).mean(axis=1); df9 = (I25[list(JUDGE)] - I16[list(JUDGE)]).mean(axis=1)
        else:
            dw, df9 = W[m] - I16[m], I25[m] - I16[m]
        mw, tw, se = nw(dw.to_numpy()); m9, t9, _ = nw(df9.to_numpy())
        rows.append({"model": m, "ic16": I16[m].mean() if m != "judge" else np.nan,
                     "ic25_fixed": I25[m].mean() if m != "judge" else np.nan,
                     "ic_wf": W[m].mean() if m != "judge" else np.nan,
                     "gain_fixed9": m9, "t_fixed9": t9, "gain_wf": mw, "t_wf": tw, "p_one_wf": p_one(tw),
                     "ratio_wf_over_fixed": mw / m9 if m9 else np.nan,
                     "ci95_lo": mw - 1.96 * se, "ci95_hi": mw + 1.96 * se,
                     "ci_contains_fixed": bool(mw - 1.96 * se <= m9 <= mw + 1.96 * se),
                     **{f"gain_wf_{y}": dw[dw.index.str[:4] == str(y)].mean() for y in (2019, 2020, 2021)}})
    r = pd.DataFrame(rows)
    r.to_csv(out / "B1_judgement_table.csv", index=False, encoding="utf-8-sig")
    j = r.set_index("model").loc["judge"]
    a = pd.read_csv(out / "B2a_random.csv")
    act = float(a.loc[a["tag"] == "actual9", "metric"].iloc[0])
    rnd = a.loc[a["tag"] != "actual9", "metric"].to_numpy()
    pct = 100.0 * (rnd < act).mean()
    passA = bool(j["p_one_wf"] < 0.05)
    if j["gain_wf"] <= 0 or pct < 90:
        verdict = "선택 과적합 가능성 큼 → 2단계 전 팀 결정"
    elif (not passA) or pct < 95:
        verdict = "부분 과적합 → 9개 유지, 개선 폭을 walk-forward 값으로 낮춰 보고"
    else:
        verdict = "선택 과적합이 크지 않음 → 9개 유지, walk-forward 상승을 보수적 기대 개선으로 함께 보고"
    res = {"gain_wf": j["gain_wf"], "t_wf": j["t_wf"], "p_one_wf": j["p_one_wf"], "pass_ga": passA,
           "gain_fixed9_36m": j["gain_fixed9"], "ratio": j["ratio_wf_over_fixed"], "ci95": [j["ci95_lo"], j["ci95_hi"]],
           "ci_contains_fixed": bool(j["ci_contains_fixed"]), "B2a_actual_metric": act, "B2a_percentile": pct,
           "B2a_random_mean": float(rnd.mean()), "B2a_random_p95": float(np.percentile(rnd, 95)), "n_random": len(rnd),
           "verdict": verdict}
    f = out / "B2b_shuffled.csv"
    if f.exists():
        b = pd.read_csv(f)
        res["B2b"] = {"n": len(b), "n_selected_any": int(((b["n_B"] + b["n_C"]) > 0).sum()),
                      "metric_mean": float(b["metric"].mean()), "metric_max": float(b["metric"].max()),
                      "share_ge_wf": float((b["metric"] >= j["gain_wf"]).mean())}
    (out / "judgement.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(r.round(4).to_string(index=False)); print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step"); ap.add_argument("--panel", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--raw"); ap.add_argument("--ext")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.step == "judge":
        return judge(out)
    if a.step == "a6":
        return a6(out, a.raw, a.ext, a.panel)
    raw = load_panel(a.panel)
    fn = {"base": base, "a1": a1, "a2": a2, "a3": a3, "b1": b1, "b2a": b2a, "b2b": b2b, "b4": b4, "b5": b5}
    if a.step == "a4":
        return a4(raw, out, a.raw)
    fn[a.step](raw, out)


if __name__ == "__main__":
    main()
