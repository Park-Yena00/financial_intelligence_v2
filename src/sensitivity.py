"""보고 전용 민감도 (2026-11-22, 규칙은 docs/PIPELINE.md '보고 전용 민감도'에 사전 기록). 결과로 주 설정을 바꾸지 않는다.

  S-HP: 제한적 하이퍼파라미터 탐색 (중첩: 내부 학습 2015-07~(Y−2)-12, 내부 검증 Y−1년, 평가 Y ∈ 2019~2021)
  S-RB: 중간보고서 방식 강건성 (V24·V36·V48·V60, 학습 2015-07 ~ 검증 시작 전, 한 번 학습 후 고정)

  python -m src.sensitivity hp --panel <패널> --out <폴더>
  python -m src.sensitivity rb --panel <패널> --out <폴더>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG
from src.evaluation import calculate_monthly_ic, newey_west_tstat
from src.factors import FROZEN_FACTORS, signs
from src.folds import Fold
from src.interaction import ENSEMBLES, SIMPLICITY, _fit_predict, ensemble_ics
from src.model import MLP_SEEDS
from src.pipeline import split_fold
from src.stage2_panel import load_panel

RANK = "f_rank_"
COLS = [RANK + f for f in FROZEN_FACTORS]
START = "2015-07"
LAGS = DEFAULT_CONFIG.newey_west_lags

GRID = {
    "ridge": [{"alpha": 1.0}, {"alpha": 100.0}, {"alpha": 1000.0}],
    "gbrt": [{"max_depth": 3, "max_iter": 200}, {"max_depth": 3, "max_iter": 100},
             {"max_depth": 2, "max_iter": 200}, {"max_depth": 2, "max_iter": 100}],
    "mlp": [{"hidden_layer_sizes": (32, 16)}, {"hidden_layer_sizes": (16,)}],
}   # 각 목록의 첫 번째가 기본값
HP_YEARS = (2019, 2020, 2021)
RB = {"V24": "2020-01", "V36": "2019-01", "V48": "2018-01", "V60": "2017-01"}


def _tag(params: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in params.items())


def _ic(d, pred) -> pd.DataFrame:
    res = d["meta_valid"].assign(target=d["y_valid"].values, prediction=pred)
    return calculate_monthly_ic(res, min_assets=DEFAULT_CONFIG.ic_min_assets)


def run_hp(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    rows = []
    for y in HP_YEARS:
        inner = split_fold(df, Fold(f"in{y}", START, f"{y - 2}-12", f"{y - 1}-01", f"{y - 1}-12"), COLS, target="rank")
        outer = split_fold(df, Fold(f"out{y}", START, f"{y - 1}-12", f"{y}-01", f"{y}-12"), COLS, target="rank")
        for m, cands in GRID.items():
            for i, p in enumerate(cands):
                ic_in = _ic(inner, _fit_predict(m, inner, p, MLP_SEEDS))["ic"].mean()
                ic_out = _ic(outer, _fit_predict(m, outer, p, MLP_SEEDS)).assign(
                    year=y, model=m, cand=i, params=_tag(p), inner_ic=ic_in)
                rows.append(ic_out)
                print(f"[hp] {y} {m} {_tag(p)} 내부 {ic_in:.4f} 평가 {ic_out['ic'].mean():.4f}", flush=True)
    g = pd.concat(rows, ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    g.to_csv(out / "hp_grid_monthly.csv", index=False)
    return g


def summarize_hp(g: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    pick = (g.groupby(["year", "model", "cand", "params"])["inner_ic"].first().reset_index()
            .sort_values(["year", "model", "inner_ic", "cand"], ascending=[True, True, False, True])
            .groupby(["year", "model"]).head(1))
    sel = pick.rename(columns={"cand": "chosen", "params": "chosen_params"})
    rows = []
    for m in GRID:
        tuned = pd.concat([g[(g.model == m) & (g.year == r.year) & (g.cand == r.chosen)]
                           for r in sel[sel.model == m].itertuples()])
        base = g[(g.model == m) & (g.cand == 0)]
        j = tuned[["date", "ic"]].merge(base[["date", "ic"]], on="date", suffixes=("_tuned", "_default"))
        d = (j["ic_tuned"] - j["ic_default"]).to_numpy()
        rows.append({"model": m, "ic_default": j["ic_default"].mean(), "ic_tuned": j["ic_tuned"].mean(),
                     "diff": d.mean(), "t_nw": newey_west_tstat(d, LAGS), "n_months": len(d),
                     "no_effect": bool(abs(d.mean()) < 0.005 or abs(newey_west_tstat(d, LAGS)) < 1.645)})
    return pd.DataFrame(rows), sel


def run_rb(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    sg = signs(list(FROZEN_FACTORS))
    allic = []
    for case, vs in RB.items():
        te = (pd.Period(vs, "M") - 1).strftime("%Y-%m")
        d = split_fold(df, Fold(case, START, te, vs, "2021-12"), COLS, target="rank")
        preds = []
        for m in ("ridge", "gbrt", "mlp"):
            p = _fit_predict(m, d, {}, MLP_SEEDS)
            preds.append(d["meta_valid"].assign(target=d["y_valid"].values, prediction=p, model=m, year=0))
            allic.append(_ic(d, p).assign(case=case, model=m))
        ra = sum(np.nan_to_num(d["X_valid"][RANK + f].to_numpy() * sg[f]) for f in FROZEN_FACTORS)
        allic.append(_ic(d, ra / len(FROZEN_FACTORS)).assign(case=case, model="rank_average"))
        e = ensemble_ics(pd.concat(preds, ignore_index=True), case)
        allic.append(e.drop(columns="spec").assign(case=case))
        print(f"[rb] {case} 학습 {START}~{te} 완료", flush=True)
    ic = pd.concat(allic, ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    ic.to_csv(out / "rb_single_fit_monthly.csv", index=False)
    return ic


def summarize_rb(ic: pd.DataFrame, wf: pd.DataFrame | None) -> pd.DataFrame:
    rows = []
    for (case, m), g in ic.groupby(["case", "model"]):
        v = g["ic"].dropna().to_numpy()
        r = {"case": case, "model": m, "ic_single_fit": v.mean(), "t_nw": newey_west_tstat(v, LAGS), "n": len(v)}
        if wf is not None and m != "rank_average":
            w = wf[(wf.model == m) & (wf.spec == "base") & (wf.date >= RB[case])][["date", "ic"]]
            j = g[["date", "ic"]].merge(w, on="date", suffixes=("_s", "_w"))
            dd = (j["ic_s"] - j["ic_w"]).to_numpy()
            r.update({"ic_walk_forward": j["ic_w"].mean(), "single_minus_wf": dd.mean(),
                      "t_diff": newey_west_tstat(dd, LAGS)})
        rows.append(r)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["hp", "rb", "enet"])
    ap.add_argument("--panel", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wf", default=None, help="walk-forward 월 IC (ensemble_grid_monthly_ic.csv), S-RB 비교용")
    a = ap.parse_args(argv)
    out = Path(a.out)
    df = load_panel(a.panel)
    if a.cmd == "enet":
        run_enet(df, out)
        return
    if a.cmd == "hp":
        s, sel = summarize_hp(run_hp(df, out))
        s.to_csv(out / "hp_summary.csv", index=False, encoding="utf-8-sig")
        sel.to_csv(out / "hp_selected.csv", index=False, encoding="utf-8-sig")
        print(s.round(4).to_string(index=False)); print(sel.to_string(index=False))
    else:
        wf = pd.read_csv(a.wf, dtype={"date": str}) if a.wf else None
        s = summarize_rb(run_rb(df, out), wf)
        s.to_csv(out / "rb_summary.csv", index=False, encoding="utf-8-sig")
        print(s.round(4).to_string(index=False))



# ---------------------------------------------------------------- S-EN (2026-11-22, 보고 전용)
EN_MULTS = (0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0001)


def _enet_fit(X, y, alpha, l1):
    from sklearn.linear_model import ElasticNet
    m = ElasticNet(alpha=alpha, l1_ratio=l1, fit_intercept=True, max_iter=20000, tol=1e-6)
    return m.fit(X.fillna(0.0).to_numpy(), y.to_numpy())


def _lambda_max(X, y, l1):
    Xc = X.fillna(0.0).to_numpy()
    Xc = Xc - Xc.mean(axis=0)
    yc = y.to_numpy() - y.mean()
    return float(np.max(np.abs(Xc.T @ yc)) / (len(yc) * l1))


def run_enet(df: pd.DataFrame, out: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sel, coefs, ics = [], [], []
    for l1, name in ((0.5, "enet"), (1.0, "lasso")):
        for y in HP_YEARS:
            inner = split_fold(df, Fold(f"in{y}", START, f"{y - 2}-12", f"{y - 1}-01", f"{y - 1}-12"), COLS, target="rank")
            outer = split_fold(df, Fold(f"out{y}", START, f"{y - 1}-12", f"{y}-01", f"{y}-12"), COLS, target="rank")
            lmax = _lambda_max(inner["X_train"], inner["y_train"], l1)
            best = None
            for k in EN_MULTS:            # 큰 λ부터 → 동점이면 먼저 나온(큰) λ 유지
                m = _enet_fit(inner["X_train"], inner["y_train"], lmax * k, l1)
                ic = _ic(inner, m.predict(inner["X_valid"].fillna(0.0).to_numpy()))["ic"].mean()
                sel.append({"method": name, "year": y, "mult": k, "lambda": lmax * k, "inner_ic": ic,
                            "n_nonzero_inner": int((m.coef_ != 0).sum())})
                if best is None or ic > best[1] + 1e-12:
                    best = (k, ic)
            lmax_o = _lambda_max(outer["X_train"], outer["y_train"], l1)
            m = _enet_fit(outer["X_train"], outer["y_train"], lmax_o * best[0], l1)
            coefs.append(pd.DataFrame({"method": name, "year": y, "chosen_mult": best[0],
                                       "factor": list(FROZEN_FACTORS), "coef": m.coef_}))
            ics.append(_ic(outer, m.predict(outer["X_valid"].fillna(0.0).to_numpy())).assign(method=name, year=y))
            print(f"[enet] {name} {y} λ배수 {best[0]} 남은 팩터 {(m.coef_ != 0).sum()}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    S, C, I = pd.DataFrame(sel), pd.concat(coefs, ignore_index=True), pd.concat(ics, ignore_index=True)
    S.to_csv(out / "enet_lambda_path.csv", index=False)
    C.to_csv(out / "enet_coefs.csv", index=False, encoding="utf-8-sig")
    I.to_csv(out / "enet_monthly_ic.csv", index=False)
    return S, C, I


if __name__ == "__main__":
    main()
