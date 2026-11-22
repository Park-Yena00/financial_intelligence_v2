"""상호작용 조합 발견-확인 선별 S-DC (2026-11-22, 규칙은 docs/PIPELINE.md 'S-DC'에 사전 기록).

  python -m src.screening discover --panel <패널> --out <폴더>          # 1단계 (2015-07 ~ 2018-12만 사용)
  python -m src.screening confirm  --panel <패널> --out <폴더>          # 2단계 (2019~2021, 후보만)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.config import DEFAULT_CONFIG
from src.evaluation import calculate_monthly_ic, newey_west_tstat
from src.factors import FROZEN_FACTORS, signs
from src.folds import Fold
from src.interaction import ALL_PAIRS, _fit_predict, add_grid_terms, holm
from src.model import MLP_SEEDS, train_model
from src.pipeline import split_fold
from src.preprocess import rank_by_month
from src.stage2_panel import load_panel

RANK = "f_rank_"
BASE = [RANK + f for f in FROZEN_FACTORS]
START = "2015-07"
DISC_END = "2018-12"
DISC_YEARS = (2017, 2018)
CONF_YEARS = (2019, 2020, 2021)
LAGS = DEFAULT_CONFIG.newey_west_lags
Q_BH = 0.10
PLACEBO_SEEDS = (1, 2, 3)


def term(a, b):
    return f"{RANK}X_{a}__{b}"


def pair_name(a, b):
    return f"{a}×{b}"


def bh(p: pd.Series, q: float = Q_BH) -> pd.Series:
    """Benjamini-Hochberg: 통과 여부(True/False)."""
    p = p.dropna()
    m = len(p)
    order = p.sort_values()
    thr = q * np.arange(1, m + 1) / m
    ok = np.where(order.to_numpy() <= thr)[0]
    k = ok.max() + 1 if len(ok) else 0
    passed = pd.Series(False, index=p.index)
    passed[order.index[:k]] = True
    return passed


def p_one(t):
    return float(1 - norm.cdf(t)) if np.isfinite(t) else np.nan


def p_two(t):
    return float(2 * (1 - norm.cdf(abs(t)))) if np.isfinite(t) else np.nan


def _spearman(a, b, min_n):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < min_n:
        return np.nan
    a, b = pd.Series(a[ok]).rank().to_numpy(), pd.Series(b[ok]).rank().to_numpy()
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


# ---------------------------------------------------------------- (a) 조건부 IC 240개

def conditional_grid(df: pd.DataFrame, start: str, end: str, min_n: int = 30) -> pd.DataFrame:
    sg = signs(list(FROZEN_FACTORS))
    sub = df[(df["date"] >= start) & (df["date"] <= end) & df["target"].notna()]
    rows = []
    for dt, g in sub.groupby("date"):
        y = g["target"].to_numpy()
        for z in FROZEN_FACTORS:
            zv = g[RANK + z].to_numpy()
            for x in FROZEN_FACTORS:
                if x == z:
                    continue
                xv = sg[x] * g[RANK + x].to_numpy()
                ok = np.isfinite(zv) & np.isfinite(xv) & np.isfinite(y)
                if ok.sum() < 3 * min_n:
                    rows.append((dt, x, z, np.nan, np.nan)); continue
                zr = pd.Series(zv[ok]).rank(method="first").to_numpy()
                q = pd.qcut(zr, 3, labels=False)
                lo = _spearman(xv[ok][q == 0], y[ok][q == 0], min_n)
                hi = _spearman(xv[ok][q == 2], y[ok][q == 2], min_n)
                rows.append((dt, x, z, lo, hi))
    out = pd.DataFrame(rows, columns=["date", "x", "z", "ic_low_z", "ic_high_z"])
    return out.assign(d=out["ic_high_z"] - out["ic_low_z"])


def summarize_conditional(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (x, z), g in m.groupby(["x", "z"]):
        v = g["d"].dropna().to_numpy()
        t = newey_west_tstat(v, LAGS)
        rows.append({"x": x, "z": z, "pair": pair_name(*sorted((x, z), key=FROZEN_FACTORS.index)),
                     "d_mean": v.mean(), "t": t, "p_two": p_two(t), "n_months": len(v),
                     "ic_low_z": g["ic_low_z"].mean(), "ic_high_z": g["ic_high_z"].mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- (b)(c) 곱 항 단독 추가

def wf(y):
    return Fold(f"wf{y}", START, f"{y - 1}-12", f"{y}-01", f"{y}-12")


def _ic(d, pred):
    res = d["meta_valid"].assign(target=d["y_valid"].values, prediction=pred)
    return calculate_monthly_ic(res, min_assets=DEFAULT_CONFIG.ic_min_assets).set_index("date")["ic"]


def add_one_ics(df, years, models, pairs, extra=None, seeds=MLP_SEEDS, log=None) -> pd.DataFrame:
    """'16개' 및 '16개 + 항 하나'의 월별 IC. 열: date, model, spec, ic."""
    specs = [("base", BASE)] + [(pair_name(a, b), BASE + [term(a, b)]) for a, b in pairs] + (extra or [])
    rows = []
    for y in years:
        for spec, cols in specs:
            d = split_fold(df, wf(y), cols, target="rank", config=DEFAULT_CONFIG)
            for m in models:
                ic = _ic(d, _fit_predict(m, d, {}, seeds))
                rows.append(pd.DataFrame({"date": ic.index, "ic": ic.values, "model": m, "spec": spec, "year": y}))
        if log:
            print(f"[{log}] {y} 완료", flush=True)
    return pd.concat(rows, ignore_index=True)


def delta_table(ics: pd.DataFrame, years) -> pd.DataFrame:
    rows = []
    for m, g in ics.groupby("model"):
        w = g.pivot(index="date", columns="spec", values="ic")
        for spec in w.columns:
            if spec == "base":
                continue
            dd = (w[spec] - w["base"]).dropna()
            t = newey_west_tstat(dd.to_numpy(), LAGS)
            r = {"model": m, "spec": spec, "ic_base": w["base"].mean(), "ic_with": w[spec].mean(),
                 "delta": dd.mean(), "t": t, "p_one": p_one(t), "n_months": len(dd)}
            for y in years:
                r[f"delta_{y}"] = dd[dd.index.str[:4] == str(y)].mean()
            rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- (d) Friedman H (보고 전용)

def friedman_h(df, n=200, seed=0) -> pd.DataFrame:
    d = split_fold(df, Fold("hd", START, "2018-11", DISC_END, DISC_END), BASE, target="rank", config=DEFAULT_CONFIG)
    m = train_model(d["X_train"], d["y_train"], name="gbrt", representation="rank")
    X = d["X_train"].fillna(0.0).sample(n, random_state=seed).reset_index(drop=True)
    A = X.to_numpy()

    def pd_at(idx):
        out = np.empty(n)
        for i in range(n):
            B = A.copy()
            B[:, idx] = A[i, idx]
            out[i] = m.predict(pd.DataFrame(B, columns=X.columns)).mean()
        return out - out.mean()

    one = {j: pd_at([j]) for j in range(len(BASE))}
    rows = []
    for a, b in ALL_PAIRS:
        j, k = FROZEN_FACTORS.index(a), FROZEN_FACTORS.index(b)
        pjk = pd_at([j, k])
        den = (pjk ** 2).sum()
        h2 = ((pjk - one[j] - one[k]) ** 2).sum() / den if den > 0 else np.nan
        rows.append({"pair": pair_name(a, b), "H": float(np.sqrt(max(h2, 0))), "pd_scale": float(np.sqrt(den / n))})
    return pd.DataFrame(rows).sort_values("H", ascending=False)


# ---------------------------------------------------------------- 실행

def discover(df, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    assert df.loc[df["date"] <= DISC_END, "date"].max() <= DISC_END
    f = out / "disc_conditional_monthly.csv"
    if not f.exists():
        conditional_grid(df, START, DISC_END).to_csv(f, index=False)
    ca = summarize_conditional(pd.read_csv(f, dtype={"date": str}))
    ca["bh_pass"] = bh(ca.set_index(["x", "z"])["p_two"]).reindex(ca.set_index(["x", "z"]).index).fillna(False).astype(bool).to_numpy()
    ca.sort_values("p_two").to_csv(out / "disc_a_conditional.csv", index=False, encoding="utf-8-sig")
    tabs = {}
    for m in ("ridge", "gbrt"):
        f = out / f"disc_ic_{m}.csv"
        if not f.exists():
            add_one_ics(df, DISC_YEARS, (m,), ALL_PAIRS, log=f"disc-{m}").to_csv(f, index=False)
        t = delta_table(pd.read_csv(f, dtype={"date": str}), DISC_YEARS)
        t["bh_pass"] = bh(t.set_index("spec")["p_one"]).reindex(t["spec"]).fillna(False).astype(bool).to_numpy()
        t.sort_values("p_one").to_csv(out / f"disc_{'b' if m == 'ridge' else 'c'}_{m}.csv", index=False,
                                      encoding="utf-8-sig")
        tabs[m] = t
    f = out / "disc_d_friedman_h.csv"
    if not f.exists():
        friedman_h(df).to_csv(f, index=False, encoding="utf-8-sig")
    cands = sorted(set(ca.loc[ca["bh_pass"], "pair"]) | set(tabs["ridge"].loc[tabs["ridge"]["bh_pass"], "spec"])
                   | set(tabs["gbrt"].loc[tabs["gbrt"]["bh_pass"], "spec"]))
    info = {"candidates": cands, "reference_only": False,
            "n_pass": {"a": int(ca["bh_pass"].sum()), "b": int(tabs["ridge"]["bh_pass"].sum()),
                       "c": int(tabs["gbrt"]["bh_pass"].sum())}}
    if not cands:
        both = pd.concat([tabs["ridge"], tabs["gbrt"]]).groupby("spec")["p_one"].min().sort_values()
        info.update(candidates=list(both.index[:5]), reference_only=True)
    (out / "candidates.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False), flush=True)
    return info


def _placebo_cols(df):
    new = {}
    for s in PLACEBO_SEEDS:
        new[f"{RANK}PLC{s}"] = rank_by_month(pd.Series(np.random.default_rng(s).uniform(size=len(df)), index=df.index),
                                             df["date"], DEFAULT_CONFIG.rank_low, DEFAULT_CONFIG.rank_high)
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


def confirm(df, out: Path):
    info = json.loads((out / "candidates.json").read_text(encoding="utf-8"))
    name2pair = {pair_name(a, b): (a, b) for a, b in ALL_PAIRS}
    pairs = [name2pair[c] for c in info["candidates"]]
    df = _placebo_cols(df)
    extra = [(f"placebo{s}", BASE + [f"{RANK}PLC{s}"]) for s in PLACEBO_SEEDS]
    for m in ("ridge", "gbrt", "mlp"):
        f = out / f"conf_ic_{m}.csv"
        if not f.exists():
            add_one_ics(df, CONF_YEARS, (m,), pairs, extra=extra, log=f"conf-{m}").to_csv(f, index=False)
    t = pd.concat([delta_table(pd.read_csv(out / f"conf_ic_{m}.csv", dtype={"date": str}), CONF_YEARS)
                   for m in ("ridge", "gbrt", "mlp")], ignore_index=True)
    plc = t[t["spec"].str.startswith("placebo")].groupby("model")["delta"].max()
    j = t[~t["spec"].str.startswith("placebo")].copy()
    j["placebo_max"] = j["model"].map(plc)
    judged = j["model"].isin(["ridge", "gbrt"])
    j.loc[judged, "p_holm"] = holm(j.loc[judged].set_index(["model", "spec"])["p_one"]).to_numpy()
    j["years_pos"] = (j[[f"delta_{y}" for y in CONF_YEARS]] > 0).sum(axis=1)
    j["pass"] = judged & (j["p_holm"] < 0.05) & (j["delta"] > j["placebo_max"]) & (j["years_pos"] >= 2)
    if info["reference_only"]:
        j["pass"] = False
    # 확인 구간 조건부 d (보고 전용)
    cm = summarize_conditional(conditional_grid(df, "2019-01", "2021-12"))
    ca = pd.read_csv(out / "disc_a_conditional.csv")
    cc = ca.merge(cm, on=["x", "z", "pair"], suffixes=("_disc", "_conf"))
    cc = cc[cc["pair"].isin(info["candidates"])]
    cc.assign(same_sign=np.sign(cc["d_mean_disc"]) == np.sign(cc["d_mean_conf"])).to_csv(
        out / "conf_conditional.csv", index=False, encoding="utf-8-sig")
    j.to_csv(out / "conf_judgement.csv", index=False, encoding="utf-8-sig")
    t[t["spec"].str.startswith("placebo")].to_csv(out / "conf_placebo.csv", index=False, encoding="utf-8-sig")
    print(j.round(4).to_string(index=False), flush=True)
    return j


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["discover", "confirm"])
    ap.add_argument("--panel", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    df = add_grid_terms(load_panel(a.panel), {"all120"})
    if a.cmd == "discover":
        discover(df[df["date"] <= DISC_END].copy(), Path(a.out))
    else:
        confirm(df, Path(a.out))


if __name__ == "__main__":
    main()
