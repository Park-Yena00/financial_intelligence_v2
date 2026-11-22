"""가설 B·C 반영 25개 입력 후보 선정 F-25 (2026-11-23, 규칙은 docs/PIPELINE.md 'F-25'에 사전 기록).

  python -m src.final25 run --panel <패널> --out <폴더>                      # (가) 7개 모델, 2017~2021
  python -m src.final25 procs --panel <패널> --out <폴더>                    # (나) P-C1·P-C2 (2019~2021)
  python -m src.final25 summarize --out <폴더> --base16 <h1 out>/preds/base.csv.gz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG
from src.evaluation import calculate_monthly_ic, newey_west_tstat
from src.explore import REPLICATED, add_regime_terms, add_tercile_terms
from src.interaction import CASES, ENSEMBLES, SIMPLICITY, _fit_predict, ensemble_ics, wf_fold
from src.model import MLP_SEEDS
from src.pipeline import split_fold
from src.procedures import GRID_C1, GRID_C2, YEARS as PYEARS, _fit_mlp, _fit_tree, _rank, select_grid
from src.screening import BASE, RANK
from src.stage2_panel import load_panel

TERMS = [f"{RANK}T_{x}__{z}" for x, z in REPLICATED] + [f"{RANK}R_REV__S1"]
COLS25 = BASE + TERMS
YEARS = (2017, 2018, 2019, 2020, 2021)
LAGS = DEFAULT_CONFIG.newey_west_lags
MODELS = ("ridge", "gbrt", "mlp")


def build(df: pd.DataFrame) -> pd.DataFrame:
    df, _ = add_tercile_terms(df, REPLICATED)
    df, _ = add_regime_terms(df)
    return df


def run(df, out: Path):
    f = out / "pred25.csv.gz"
    if f.exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    preds = []
    for y in YEARS:
        d = split_fold(df, wf_fold(y), COLS25, target="rank", config=DEFAULT_CONFIG)
        for m in MODELS:
            p = _fit_predict(m, d, {}, MLP_SEEDS)
            preds.append(d["meta_valid"].assign(target=d["y_valid"].values, prediction=p, model=m, year=y))
        print(f"[25] {y} 완료", flush=True)
    pd.concat(preds, ignore_index=True).to_csv(f, index=False)


def procs(df, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    for name, grid, fit in (("P-C1", GRID_C1, _fit_tree), ("P-C2", GRID_C2, _fit_mlp)):
        f = out / f"pred25_{name}.csv.gz"
        if f.exists():
            continue
        preds, logs = [], []
        for y in PYEARS:
            do, pred, k, sc = select_grid(df, y, COLS25, grid, fit)
            preds.append(do["meta_valid"].assign(target=do["y_valid"].values, prediction=pred, model=name, year=y))
            logs.append({"proc": name, "year": y, "chosen": str(grid[k]), "inner": str(np.round(sc, 4))})
            print(f"[{name}] {y} {grid[k]}", flush=True)
        pd.concat(preds, ignore_index=True).to_csv(f, index=False)
        pd.DataFrame(logs).to_csv(out / f"log25_{name}.csv", index=False, encoding="utf-8-sig")


def _monthly(pred: pd.DataFrame, tag: str) -> pd.DataFrame:
    rows = [ensemble_ics(pred, tag)]
    for m, g in pred.groupby("model"):
        rows.append(calculate_monthly_ic(g, min_assets=DEFAULT_CONFIG.ic_min_assets).assign(spec=tag, model=m))
    return pd.concat(rows, ignore_index=True)[["date", "ic", "spec", "model"]]


def case_table(I: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in I.columns:
        for case, (s, e, role) in CASES.items():
            v = I[m][(I.index >= s) & (I.index <= e)].dropna().to_numpy()
            rows.append({"model": m, "case": case, "role": role, "mean_ic": v.mean() if len(v) else np.nan,
                         "t_nw": newey_west_tstat(v, LAGS) if len(v) > 3 else np.nan, "n": len(v)})
    return pd.DataFrame(rows)


def summarize(out: Path, base16: str):
    p25 = pd.read_csv(out / "pred25.csv.gz", dtype={"asset_id": str, "date": str})
    p16 = pd.read_csv(base16, dtype={"asset_id": str, "date": str})
    p16 = p16[p16["model"].isin(MODELS) & p16["year"].isin(YEARS)]
    ic25 = _monthly(p25, "25").pivot_table(index="date", columns="model", values="ic")[SIMPLICITY]
    ic16 = _monthly(p16, "16").pivot_table(index="date", columns="model", values="ic")[SIMPLICITY]
    pd.concat({"25": ic25, "16": ic16}, axis=1).to_csv(out / "monthly_ic_25_vs_16.csv")
    t25, t16 = case_table(ic25), case_table(ic16)
    d = ic25 - ic16
    td = case_table(d).rename(columns={"mean_ic": "diff", "t_nw": "t_diff"})[["model", "case", "diff", "t_diff"]]
    tab = t25.merge(t16[["model", "case", "mean_ic"]].rename(columns={"mean_ic": "ic16"}), on=["model", "case"]) \
             .merge(td, on=["model", "case"])
    tab["rank"] = tab.groupby("case")["mean_ic"].rank(ascending=False, method="min").astype(int)
    tab.to_csv(out / "case_table.csv", index=False, encoding="utf-8-sig")
    v48 = tab[tab["case"] == "V48"].sort_values("mean_ic", ascending=False)
    top3 = list(v48["model"].head(3))
    r = tab.pivot_table(index="model", columns="case", values="rank")
    flags = {m: bool(r.loc[m, "V36"] >= 4 and r.loc[m, "V24"] >= 4) for m in top3}

    # (나) 절차: V36 비교 (P-D2 = ridge(25) + P-C1 + P-C2)
    P = {m: p25[(p25["model"] == m) & p25["year"].isin(PYEARS)][["date", "asset_id", "target", "prediction"]]
         for m in MODELS}
    for k in ("P-C1", "P-C2"):
        P[k] = pd.read_csv(out / f"pred25_{k}.csv.gz", dtype={"asset_id": str, "date": str})[
            ["date", "asset_id", "target", "prediction"]]
    R = {k: v.assign(r=_rank(v)).set_index(["date", "asset_id"]) for k, v in P.items()}
    I = {}
    for k in ("P-C1", "P-C2"):
        I[k] = calculate_monthly_ic(P[k], min_assets=DEFAULT_CONFIG.ic_min_assets).set_index("date")["ic"]
    j = pd.concat([R[c]["r"].rename(c) for c in ("ridge", "P-C1", "P-C2")], axis=1, join="inner")
    e = pd.DataFrame({"target": R["ridge"]["target"].reindex(j.index), "prediction": j.mean(axis=1)}).reset_index()
    I["P-D2"] = calculate_monthly_ic(e, min_assets=DEFAULT_CONFIG.ic_min_assets).set_index("date")["ic"]
    v36 = ic25[ic25.index >= "2019-01"].join(pd.DataFrame(I))
    rows = []
    for m in v36.columns:
        dr = (v36[m] - v36["ridge"]).dropna().to_numpy()
        rows.append({"model": m, "ic_v36": v36[m].mean(), "t_ic": newey_west_tstat(v36[m].dropna().to_numpy(), LAGS),
                     "vs_ridge25": dr.mean(), "t_vs_ridge25": newey_west_tstat(dr, LAGS) if m != "ridge" else np.nan,
                     **{f"ic_{y}": v36[m][v36.index.str[:4] == str(y)].mean() for y in PYEARS}})
    t36 = pd.DataFrame(rows).sort_values("ic_v36", ascending=False).reset_index(drop=True)
    t36["rank_v36"] = np.arange(1, len(t36) + 1)
    t36.to_csv(out / "v36_with_procs.csv", index=False, encoding="utf-8-sig")
    extra = [m for m in t36["model"].head(3) if m.startswith("P-")]
    res = {"top3_v48": top3, "interval_dependent_flag": flags, "added_procs": extra}
    pd.Series(res).to_json(out / "selection.json", force_ascii=False, indent=1)
    print(tab[tab["case"].isin(["V48", "V36", "V24"])].round(4).to_string(index=False))
    print(t36.round(4).to_string(index=False)); print(res)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "procs", "summarize"])
    ap.add_argument("--panel"); ap.add_argument("--out", required=True); ap.add_argument("--base16")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.cmd == "summarize":
        summarize(out, a.base16)
        return
    df = build(load_panel(a.panel))
    (run if a.cmd == "run" else procs)(df, out)


if __name__ == "__main__":
    main()
