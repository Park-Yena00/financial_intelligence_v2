"""자료 기반 탐색 실험 E1~E4 (2026-11-22, 규칙은 docs/PIPELINE.md 'E1~E4'에 기록). 탐색적, 사후 해석.

  python -m src.explore run --panel <패널> --out <폴더> --exp E1 --model ridge
  python -m src.explore summarize --out <폴더>
  python -m src.explore bundle --panel <패널> --out <폴더> --h1-preds <h1 out>/preds/base.csv.gz --proc-out <proc 폴더>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG
from src.evaluation import calculate_monthly_ic, newey_west_tstat
from src.factors import FROZEN_FACTORS
from src.interaction import ALL_PAIRS, add_grid_terms, holm
from src.preprocess import rank_by_month
from src.screening import (BASE, RANK, PLACEBO_SEEDS, _placebo_cols, add_one_ics, bh, delta_table, pair_name, term,
                           wf, _fit_predict)
from src.pipeline import split_fold
from src.stage2_panel import load_panel
from src.model import MLP_SEEDS

YEARS = (2018, 2019, 2020, 2021)
LAGS = DEFAULT_CONFIG.newey_west_lags
EXP_MODELS = {"E1": ("ridge", "gbrt", "mlp"), "E2": ("ridge", "gbrt"), "E3": ("ridge", "gbrt", "mlp")}
# S-DC에서 확인 구간에도 재현된 조건부 패턴 8개 (X | Z)
REPLICATED = [("MOM3", "MOM6"), ("MOM6", "MOM3"), ("MOM6", "IVOL"), ("ROE", "EP"), ("TURNOVER", "BM"),
              ("ROE", "SIZE"), ("TURNOVER", "IVOL"), ("REV", "IVOL")]


def tercile_sign(df: pd.DataFrame, f: str) -> pd.Series:
    pct = df.groupby("date")[RANK + f].rank(pct=True, method="average")
    return pd.Series(np.select([pct > 2 / 3, pct <= 1 / 3], [1.0, -1.0], 0.0), index=df.index).where(pct.notna(), 0.0)


def add_tercile_terms(df: pd.DataFrame, ordered) -> tuple[pd.DataFrame, list]:
    T = {z: tercile_sign(df, z) for z in {z for _, z in ordered}}
    new, specs = {}, []
    for x, z in ordered:
        c = f"{RANK}T_{x}__{z}"
        new[c] = df[RANK + x].fillna(0.0) * T[z]
        specs.append((f"{x}|{z}", c))
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1), specs


def market_states(df: pd.DataFrame) -> pd.DataFrame:
    """월별 시장 국면 (t 시점에 알려진 값만). 시장 수익률 = 그 달 REV 원값(직전 월 수익률)의 종목 평균."""
    m = df.groupby("date")["f_raw_REV"].apply(lambda v: v.clip(-0.5, 0.5).mean()).sort_index()
    r12 = m.rolling(12, min_periods=12).sum()
    v12 = m.rolling(12, min_periods=12).std()
    med = v12.expanding(min_periods=1).median()
    return pd.DataFrame({"S1": np.sign(r12).replace(0, 1.0), "S2": np.sign(m).replace(0, 1.0),
                         "S3": np.where(v12 > med, 1.0, -1.0)}, index=m.index).where(r12.notna(), 0.0)


def add_regime_terms(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    S = market_states(df)
    new, specs = {}, []
    for s in S.columns:
        sv = df["date"].map(S[s]).fillna(0.0)
        for f in FROZEN_FACTORS:
            c = f"{RANK}R_{f}__{s}"
            new[c] = df[RANK + f].fillna(0.0) * sv
            specs.append((f"{f}×{s}", c))
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1), specs


def add_random_regime_terms(df: pd.DataFrame, seeds=(1, 2)) -> tuple[pd.DataFrame, list]:
    """(추가 대조, 11/22 E3 중간 결과를 본 뒤 추가) 정보 없는 월별 ±1 국면 × 팩터: '시간 변수 하나를 주는 것' 자체의 효과."""
    dates = np.sort(df["date"].unique())
    new, specs = {}, []
    for sd in seeds:
        S = pd.Series(np.random.default_rng(500 + sd).choice([-1.0, 1.0], size=len(dates)), index=dates)
        sv = df["date"].map(S)
        for f in FROZEN_FACTORS:
            c = f"{RANK}RP_{f}__{sd}"
            new[c] = df[RANK + f].fillna(0.0) * sv
            specs.append((f"{f}×RAND{sd}", c))
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1), specs


def build(df: pd.DataFrame, exp: str) -> tuple[pd.DataFrame, list]:
    if exp == "E1":
        df = add_grid_terms(df, {"all120"})
        return df, [(pair_name(a, b), term(a, b)) for a, b in ALL_PAIRS]
    if exp == "E2":
        return add_tercile_terms(df, [(x, z) for x in FROZEN_FACTORS for z in FROZEN_FACTORS if x != z])
    if exp == "E3":
        return add_regime_terms(df)
    if exp == "E3P":
        return add_random_regime_terms(df)
    raise ValueError(exp)


def run(df, out: Path, exp: str, model: str):
    f = out / f"{exp}_ic_{model}.csv"
    if f.exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    d, specs = build(_placebo_cols(df), exp)
    extra = [(n, BASE + [c]) for n, c in specs] + [(f"placebo{s}", BASE + [f"{RANK}PLC{s}"]) for s in PLACEBO_SEEDS]
    add_one_ics(d, YEARS, (model,), [], extra=extra, log=f"{exp}-{model}").to_csv(f, index=False)


def summarize(out: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(out.glob("E[123]_ic_*.csv")):
        exp = f.name.split("_")[0]
        t = delta_table(pd.read_csv(f, dtype={"date": str}), YEARS).assign(exp=exp)
        plc = t[t["spec"].str.startswith("placebo")]
        t = t[~t["spec"].str.startswith("placebo")].copy()
        t["placebo_max"] = plc["delta"].max()
        t["bh_pass"] = bh(t.set_index("spec")["p_one"]).reindex(t["spec"]).fillna(False).astype(bool).to_numpy()
        t["p_holm"] = holm(t.set_index("spec")["p_one"]).to_numpy()
        t["years_pos"] = (t[[f"delta_{y}" for y in YEARS]] > 0).sum(axis=1)
        rows.append(t)
    s = pd.concat(rows, ignore_index=True)
    s.sort_values(["exp", "model", "p_one"]).to_csv(out / "E123_summary.csv", index=False, encoding="utf-8-sig")
    return s


# ---------------------------------------------------------------- E4 묶음

def bundle_terms(out: Path) -> dict:
    s = pd.read_csv(out / "E123_summary.csv")
    sel = s[s["bh_pass"] & (s["delta"] > s["placebo_max"])]
    if sel.empty:
        sel = s[s["delta"] > s["placebo_max"]].sort_values("t", ascending=False).groupby("exp").head(3)
        how = "BH 통과 없음 → 계열별 t 상위 3개(위약 초과)"
    else:
        how = "BH 통과 + 위약 초과"
    return {"how": how, "terms": sorted(set(zip(sel["exp"], sel["spec"])))}


def spec_to_col(exp, spec):
    if exp == "E1":
        a, b = spec.split("×"); return term(a, b)
    if exp == "E2":
        x, z = spec.split("|"); return f"{RANK}T_{x}__{z}"
    f, s = spec.rsplit("×", 1); return f"{RANK}R_{f}__{s}"


def bundle(df, out: Path, base_preds: str, proc_out: str):
    info = bundle_terms(out)
    d = add_grid_terms(df, {"all120"})
    d, _ = add_tercile_terms(d, sorted(set(REPLICATED) | {tuple(sp.split("|")) for e, sp in info["terms"] if e == "E2"}))
    d, _ = add_regime_terms(d)
    bundles = {"E4a_replicated8": [f"{RANK}T_{x}__{z}" for x, z in REPLICATED],
               "E4b_selected": [spec_to_col(e, sp) for e, sp in info["terms"]],
               # (E1~E3 결과를 본 뒤 추가) 세 모델·4개 연도 모두에서 양(+)이었던 유일한 국면 항
               "E4c_REVxS1": [f"{RANK}R_REV__S1"],
               # (E4 결과를 본 뒤 추가) (가) + (다)
               "E4d_rep8+REVxS1": [f"{RANK}T_{x}__{z}" for x, z in REPLICATED] + [f"{RANK}R_REV__S1"]}
    (out / "E4_bundles.json").write_text(json.dumps({**info, "bundles": bundles}, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    f = out / "E4_ic.csv"
    if not f.exists():
        res, preds = [], []
        for y in YEARS:
            for name, cols in [("base", BASE)] + [(k, BASE + v) for k, v in bundles.items()]:
                dd = split_fold(d, wf(y), cols, target="rank", config=DEFAULT_CONFIG)
                for m in ("ridge", "gbrt", "mlp"):
                    p = _fit_predict(m, dd, {}, MLP_SEEDS)
                    r = dd["meta_valid"].assign(target=dd["y_valid"].values, prediction=p)
                    ic = calculate_monthly_ic(r, min_assets=DEFAULT_CONFIG.ic_min_assets)
                    res.append(ic.assign(model=m, spec=name, year=y)[["date", "ic", "model", "spec", "year"]])
                    if m == "ridge" and name != "base":
                        preds.append(r.assign(spec=name, year=y))
            print(f"[E4] {y} 완료", flush=True)
        pd.concat(res).to_csv(f, index=False)
        pd.concat(preds).to_csv(out / "E4_ridge_preds.csv.gz", index=False)
    t = delta_table(pd.read_csv(f, dtype={"date": str}), YEARS)
    t.to_csv(out / "E4_summary.csv", index=False, encoding="utf-8-sig")
    # 앙상블: P-D2의 Ridge를 Ridge(16 + 묶음)으로 교체, 2019~2021
    from src.procedures import _rank
    P = {}
    b = pd.read_csv(base_preds, dtype={"asset_id": str, "date": str})
    P["ridge"] = b[(b["model"] == "ridge") & b["year"].isin([2019, 2020, 2021])][["date", "asset_id", "target", "prediction"]]
    for k in ("C1", "C2"):
        P[f"P-{k}"] = pd.read_csv(Path(proc_out) / f"pred_P-{k}.csv.gz", dtype={"asset_id": str, "date": str})[
            ["date", "asset_id", "target", "prediction"]]
    rp = pd.read_csv(out / "E4_ridge_preds.csv.gz", dtype={"asset_id": str, "date": str})
    for k in bundles:
        P[f"ridge[{k}]"] = rp[(rp["spec"] == k) & rp["year"].isin([2019, 2020, 2021])][["date", "asset_id", "target", "prediction"]]
    R = {k: v.assign(r=_rank(v)).set_index(["date", "asset_id"]) for k, v in P.items()}
    I = {}
    for name, comp in {"P-D2": ["ridge", "P-C1", "P-C2"],
                       **{f"P-D2[{k}]": [f"ridge[{k}]", "P-C1", "P-C2"] for k in bundles}}.items():
        j = pd.concat([R[c]["r"].rename(c) for c in comp], axis=1, join="inner")
        e = pd.DataFrame({"target": R[comp[0]]["target"].reindex(j.index), "prediction": j.mean(axis=1)}).reset_index()
        I[name] = calculate_monthly_ic(e, min_assets=DEFAULT_CONFIG.ic_min_assets).set_index("date")["ic"]
    I = pd.DataFrame(I)
    rows = []
    for c in I.columns:
        dr = (I[c] - I["P-D2"]).dropna().to_numpy()
        rows.append({"ensemble": c, "ic_2019_2021": I[c].mean(), "vs_P-D2": dr.mean(),
                     "t": newey_west_tstat(dr, LAGS) if c != "P-D2" else np.nan})
    ens = pd.DataFrame(rows)
    ens.to_csv(out / "E4_ensemble.csv", index=False, encoding="utf-8-sig")
    print(t.round(4).to_string(index=False)); print(ens.round(4).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summarize", "bundle"])
    ap.add_argument("--panel"); ap.add_argument("--out", required=True)
    ap.add_argument("--exp"); ap.add_argument("--model")
    ap.add_argument("--h1-preds"); ap.add_argument("--proc-out")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.cmd == "run":
        run(load_panel(a.panel), out, a.exp, a.model)
    elif a.cmd == "summarize":
        print(summarize(out).sort_values("p_one").groupby(["exp", "model"]).head(3).round(4).to_string(index=False))
    else:
        bundle(load_panel(a.panel), out, a.h1_preds, a.proc_out)


if __name__ == "__main__":
    main()
