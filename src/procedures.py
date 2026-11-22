"""예측력 향상 후보 절차 P-A~P-D (2026-11-22, 규칙은 docs/PIPELINE.md '예측력 향상 후보 절차'에 사전 기록).

각 절차는 평가 연도 Y마다 2015-07 ~ (Y−2)-12로 학습, Y−1년으로 후보를 고르고, 2015-07 ~ (Y−1)-12로 재학습해 Y년을 예측한다.

  python -m src.procedures run --panel <패널> --out <폴더> --procs A1,A2,B,C1,C2
  python -m src.procedures select --out <폴더> --base-preds <h1 out>/preds/base.csv.gz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG
from src.evaluation import calculate_monthly_ic, newey_west_tstat
from src.factors import FROZEN_FACTORS
from src.folds import Fold
from src.interaction import ALL_PAIRS, ENSEMBLES, _fit_predict, add_grid_terms
from src.model import MLP_SEEDS, predict, train_model
from src.pipeline import split_fold
from src.preprocess import rank_by_month
from src.stage2_panel import load_panel

RANK = "f_rank_"
BASE = [RANK + f for f in FROZEN_FACTORS]
PAIRCOLS = [f"{RANK}X_{a}__{b}" for a, b in ALL_PAIRS]
START = "2015-07"
YEARS = (2019, 2020, 2021)
LAGS = DEFAULT_CONFIG.newey_west_lags

GRID_A1 = (0.3, 0.1, 0.03, 0.01, 0.003, 0.001)
GRID_A2 = (1.0, 10.0, 100.0, 1000.0, 10000.0)
GRID_C1 = [{"max_depth": d, "max_iter": n} for d in (1, 2, 3) for n in (50, 100, 200)]
GRID_C2 = [{"hidden_layer_sizes": h, "alpha": a} for h in ((8,), (16,), (32, 16)) for a in (1e-3, 1e-2)]
B_MIN_GAIN, B_MAX = 0.001, 10

SIMPLICITY = ["ridge", "gbrt", "mlp", "P-A2", "P-A1", "P-B", "P-C1", "P-C2",
              "ridge+gbrt", "ridge+mlp", "gbrt+mlp", "ridge+gbrt+mlp", "P-D2", "P-D1"]


def folds(y):
    return (Fold(f"in{y}", START, f"{y - 2}-12", f"{y - 1}-01", f"{y - 1}-12"),
            Fold(f"out{y}", START, f"{y - 1}-12", f"{y}-01", f"{y}-12"))


def ic_mean(d, pred) -> float:
    res = d["meta_valid"].assign(target=d["y_valid"].values, prediction=pred)
    return float(calculate_monthly_ic(res, min_assets=DEFAULT_CONFIG.ic_min_assets)["ic"].mean())


def _X(d, key):
    return d[key].fillna(0.0).to_numpy()


def fit_enet(d, mult):
    from sklearn.linear_model import ElasticNet
    X, y = _X(d, "X_train"), d["y_train"].to_numpy()
    lmax = float(np.max(np.abs((X - X.mean(0)).T @ (y - y.mean()))) / (len(y) * 0.5))
    m = ElasticNet(alpha=lmax * mult, l1_ratio=0.5, max_iter=20000, tol=1e-6).fit(X, y)
    return m.predict(_X(d, "X_valid")), int((m.coef_ != 0).sum())


def fit_ridge(d, alpha):
    from sklearn.linear_model import Ridge
    m = Ridge(alpha=alpha).fit(_X(d, "X_train"), d["y_train"].to_numpy())
    return m.predict(_X(d, "X_valid"))


def select_grid(df, y, cols, cands, fit):
    """내부 검증으로 후보 선택 → 재학습 예측. 동점이면 앞(단순한) 후보."""
    fin, fout = folds(y)
    di, do = split_fold(df, fin, cols, target="rank"), split_fold(df, fout, cols, target="rank")
    scores = [ic_mean(di, fit(di, c)) for c in cands]
    k = int(np.argmax(np.round(scores, 10)))
    return do, fit(do, cands[k]), k, scores


def proc_A1(df, y):
    do, pred, k, sc = select_grid(df, y, BASE + PAIRCOLS, list(GRID_A1), lambda d, c: fit_enet(d, c)[0])
    nz = fit_enet(do, GRID_A1[k])[1]
    return do, pred, {"chosen": f"lambda_mult={GRID_A1[k]}", "nonzero": nz, "inner": sc}


def proc_A2(df, y):
    do, pred, k, sc = select_grid(df, y, BASE + PAIRCOLS, list(GRID_A2), fit_ridge)
    return do, pred, {"chosen": f"alpha={GRID_A2[k]}", "inner": sc}


def proc_B(df, y):
    fin, fout = folds(y)
    allcols = BASE + PAIRCOLS
    di = split_fold(df, fin, allcols, target="rank")
    chosen, path = [], []
    cur = ic_mean({**di, "X_valid": di["X_valid"][BASE]}, fit_ridge(
        {**di, "X_train": di["X_train"][BASE], "X_valid": di["X_valid"][BASE]}, 1.0))
    path.append(("(16개)", cur))
    while len(chosen) < B_MAX:
        best = None
        for c in PAIRCOLS:
            if c in chosen:
                continue
            cols = BASE + chosen + [c]
            dd = {**di, "X_train": di["X_train"][cols], "X_valid": di["X_valid"][cols]}
            s = ic_mean(dd, fit_ridge(dd, 1.0))
            if best is None or s > best[1] + 1e-12:
                best = (c, s)
        if best is None or best[1] - cur < B_MIN_GAIN:
            break
        chosen.append(best[0]); cur = best[1]; path.append((best[0][len(RANK):], cur))
    do = split_fold(df, fout, BASE + chosen, target="rank")
    return do, fit_ridge(do, 1.0), {"chosen": [c[len(RANK):] for c in chosen], "path": path}


def _fit_tree(d, p):
    return predict(train_model(d["X_train"], d["y_train"], name="gbrt", representation="rank", params=p), d["X_valid"])


def _fit_mlp(d, p):
    return np.mean(np.column_stack([predict(train_model(d["X_train"], d["y_train"], name="mlp", representation="rank",
                                                        params={**p, "random_state": s}), d["X_valid"])
                                    for s in MLP_SEEDS]), axis=1)


def proc_C1(df, y):
    do, pred, k, sc = select_grid(df, y, BASE, GRID_C1, _fit_tree)
    return do, pred, {"chosen": str(GRID_C1[k]), "inner": sc}


def proc_C2(df, y):
    do, pred, k, sc = select_grid(df, y, BASE, GRID_C2, _fit_mlp)
    return do, pred, {"chosen": str(GRID_C2[k]), "inner": sc}


PROCS = {"A1": proc_A1, "A2": proc_A2, "B": proc_B, "C1": proc_C1, "C2": proc_C2}


def run(df, out: Path, procs):
    out.mkdir(parents=True, exist_ok=True)
    for p in procs:
        f = out / f"pred_P-{p}.csv.gz"
        if f.exists():
            continue
        preds, logs = [], []
        for y in YEARS:
            do, pred, info = PROCS[p](df, y)
            preds.append(do["meta_valid"].assign(target=do["y_valid"].values, prediction=pred, model=f"P-{p}", year=y))
            logs.append({"proc": f"P-{p}", "year": y, **{k: str(v) for k, v in info.items()}})
            print(f"[P-{p}] {y} {info.get('chosen')}", flush=True)
        pd.concat(preds, ignore_index=True).to_csv(f, index=False)
        pd.DataFrame(logs).to_csv(out / f"log_P-{p}.csv", index=False, encoding="utf-8-sig")


def _rank(p):
    return rank_by_month(p["prediction"], p["date"].astype(str), DEFAULT_CONFIG.rank_low, DEFAULT_CONFIG.rank_high)


def select(out: Path, base_preds: str) -> pd.DataFrame:
    P = {}
    b = pd.read_csv(base_preds, dtype={"asset_id": str, "date": str})
    b = b[b["year"].isin(YEARS)]
    for m in ("ridge", "gbrt", "mlp"):
        P[m] = b[b["model"] == m][["date", "asset_id", "target", "prediction"]]
    for f in sorted(out.glob("pred_P-*.csv.gz")):
        x = pd.read_csv(f, dtype={"asset_id": str, "date": str})
        P[x["model"].iloc[0]] = x[["date", "asset_id", "target", "prediction"]]
    R = {k: v.assign(r=_rank(v)).set_index(["date", "asset_id"]) for k, v in P.items()}
    combos = {**{k: list(v) for k, v in ENSEMBLES.items()},
              "P-D1": ["P-A1", "P-B", "P-C1", "P-C2"], "P-D2": ["ridge", "P-C1", "P-C2"]}
    for name, comp in combos.items():
        if all(c in R for c in comp):
            j = pd.concat([R[c]["r"].rename(c) for c in comp], axis=1, join="inner")
            t = R[comp[0]]["target"].reindex(j.index)
            P[name] = pd.DataFrame({"target": t, "prediction": j.mean(axis=1)}).reset_index()
    ics = {k: calculate_monthly_ic(v, min_assets=DEFAULT_CONFIG.ic_min_assets).set_index("date")["ic"] for k, v in P.items()}
    I = pd.DataFrame(ics)
    I.to_csv(out / "all_candidates_monthly_ic.csv")
    cands = [c for c in SIMPLICITY if c in I.columns]
    means = I[cands].mean()
    best = means.idxmax()
    rows = []
    for c in cands:
        d = (I[best] - I[c]).dropna().to_numpy()
        dr = (I[c] - I["ridge"]).dropna().to_numpy()
        rows.append({"candidate": c, "ic_2019_2021": means[c], "t_ic": newey_west_tstat(I[c].dropna().to_numpy(), LAGS),
                     "vs_ridge": dr.mean(), "t_vs_ridge": newey_west_tstat(dr, LAGS) if c != "ridge" else np.nan,
                     "best_minus_c": d.mean(), "t_best_minus_c": newey_west_tstat(d, LAGS) if c != best else np.nan,
                     **{f"ic_{y}": I[c][I.index.str[:4] == str(y)].mean() for y in YEARS}})
    tab = pd.DataFrame(rows)
    chosen = best
    for c in cands[:cands.index(best)]:
        t = tab.set_index("candidate").loc[c, "t_best_minus_c"]
        if np.isfinite(t) and abs(t) < 1.645:
            chosen = c
            break
    tab = tab.assign(best_by_ic=best, chosen_by_rule=chosen)
    tab.to_csv(out / "selection.csv", index=False, encoding="utf-8-sig")
    return tab


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "select"])
    ap.add_argument("--panel")
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", default="A1,A2,B,C1,C2")
    ap.add_argument("--base-preds")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.cmd == "run":
        df = add_grid_terms(load_panel(a.panel), {"all120"})
        run(df, out, a.procs.split(","))
    else:
        print(select(out, a.base_preds).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
