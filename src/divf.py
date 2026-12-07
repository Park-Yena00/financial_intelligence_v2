"""S2 보완 (나) 배당 팩터 구축·점검 (2026-12-01).

  python -m src.divf build     # 레코드 → 9개 팩터 → factor_panel_div_2001-2021.csv.gz
  python -m src.divf check     # 손계산 대조용 표, 결측률, 분포, 기존 팩터와 순위상관
  python -m src.divf leak      # 2020-12 이후 레코드 교란 → 2021-01 이전 행 불변
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG
from src.data_loader import load_data
from src.factors.dividend import DIV_COLS, build_div_factors, div_records
from src.preprocess import rank_by_month, winsorize_by_month

W = Path("/home/claude/work")
OUT = W / "divf"
NEWF_PANEL = W / "newf" / "factor_panel_newf_2001-2021.csv.gz"
DIV_PANEL = OUT / "factor_panel_div_2001-2021.csv.gz"
END = pd.Timestamp("2021-12-31")


def _cut(df):
    df = df[df.index <= END]
    assert df.index.max() <= END
    return df


def inputs():
    return {"dps": _cut(pd.read_pickle(W / "dps_wide.pkl")), "dividend": _cut(pd.read_pickle(W / "div_wide.pkl")),
            "ni": _cut(pd.read_pickle(W / "NI.pkl")), "equity_all": _cut(pd.read_pickle(W / "newf" / "equity_all.pkl")),
            "avail_e": _cut(pd.read_pickle(W / "newf" / "avail_e.pkl")),
            "close": _cut(pd.read_pickle(W / "newf" / "close_adj_recon.pkl"))}


def compute(L, raw="data/raw", fy=None):
    rec, st = div_records(L["dps"], L["dividend"], L["ni"], L["equity_all"], L["avail_e"], fy)
    panel = load_data(raw, include_test=False)
    f = build_div_factors(panel, rec, L["close"])
    return rec, st, pd.concat([panel[["date", "asset_id"]], f], axis=1)


def build(a):
    OUT.mkdir(parents=True, exist_ok=True)
    rec, st, m = compute(inputs(), a.raw)
    rec.to_csv(OUT / "div_records.csv.gz", index=False)
    m.to_csv(OUT / "div_monthly.csv.gz", index=False)
    df = pd.read_csv(NEWF_PANEL, dtype={"asset_id": str, "date": str})
    df = df.merge(m, on=["date", "asset_id"], how="left")
    c = DEFAULT_CONFIG
    for x in DIV_COLS:
        v = df[x].replace([np.inf, -np.inf], np.nan)
        df[f"f_raw_{x}"] = winsorize_by_month(v, df["date"], c.winsor_lower, c.winsor_upper)
        df[f"f_rank_{x}"] = rank_by_month(v, df["date"], c.rank_low, c.rank_high)
    df = df.drop(columns=DIV_COLS)
    assert df["date"].max() < "2022-01"
    df.to_csv(DIV_PANEL, index=False)
    s = df[(df["date"] >= "2015-07") & df["ret_t"].notna()]
    rep = {"stats": st, "missing_pct_2015_07": {x: round(100 * s[f"f_raw_{x}"].isna().mean(), 2) for x in DIV_COLS}}
    (OUT / "build_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(rep, ensure_ascii=False, default=str))


def leak(a):
    """2020-12 이후 회계 분기 값과 2021-01 이후 공시일을 교란 → 2021-01 이전 행 불변."""
    from src.ingest.dataguide_build import fiscal_year_end_from_lag
    L = inputs()
    fy0 = fiscal_year_end_from_lag(L["equity_all"], L["avail_e"])       # 결산월 = 고정 속성(두 실행에 같게)
    _, _, m0 = compute(L, a.raw, fy0)
    rng = np.random.default_rng(7)
    L2 = {k: v.astype(float).copy() for k, v in L.items()}
    for k in ("dps", "dividend", "ni", "equity_all"):
        fut = L2[k].index >= "2020-12-01"
        L2[k].loc[fut] = rng.uniform(0, 1e6, size=L2[k].loc[fut].shape)
    fut = L2["close"].index >= "2021-01-01"
    L2["close"].loc[fut] = rng.uniform(1e3, 1e5, size=L2["close"].loc[fut].shape)
    fy1 = fiscal_year_end_from_lag(L2["equity_all"], L2["avail_e"])
    fy_changed = sorted(c for c in set(fy0) | set(fy1) if fy0.get(c) != fy1.get(c))
    _, _, m1 = compute(L2, a.raw, fy0)
    up = (m0["date"] <= "2021-01").to_numpy()
    same = {x: bool(np.allclose(m0.loc[up, x].fillna(-9).to_numpy(), m1.loc[up, x].fillna(-9).to_numpy())) for x in DIV_COLS}
    later = {x: int((~np.isclose(m0.loc[~up, x].fillna(-9), m1.loc[~up, x].fillna(-9))).sum()) for x in DIV_COLS}
    rep = {"rows_le_2021-01_unchanged": same, "later_cells_changed": later,
           "fy_estimate_changed_by_perturbation": fy_changed}
    (OUT / "leak.json").write_text(json.dumps(rep, indent=1)); print(rep)


def check(a):
    m = pd.read_csv(OUT / "div_monthly.csv.gz", dtype={"asset_id": str})
    rec = pd.read_csv(OUT / "div_records.csv.gz", dtype={"asset_id": str})
    ex = {}
    for code in ("005930", "005380", "105560"):
        ex[code] = m[(m["asset_id"] == code) & m["date"].between("2020-09", "2021-06")][["date"] + DIV_COLS].round(4).to_dict("records")
        r = rec[(rec["asset_id"] == code) & (rec["item"] == "dps") & rec["period_end"].between("2019-12", "2021-06-30")]
        ex[code + "_dps_records"] = r[["period_end", "value", "available_at"]].to_dict("records")
    df = pd.read_csv(DIV_PANEL, dtype={"asset_id": str, "date": str})
    s = df[(df["date"] >= "2015-07") & df["ret_t"].notna()]
    desc = s[[f"f_raw_{x}" for x in DIV_COLS]].describe().round(4).to_dict()
    base = ["BM", "EP", "SIZE", "ROE", "IVOL", "vol_3m", "MAX4_S", "TURNOVER", "cfp", "REV"]
    cols = [f"f_rank_{x}" for x in DIV_COLS] + [f"f_rank_{x}" for x in base]
    cm = s.groupby("date")[cols].corr(method="spearman").groupby(level=1).mean().loc[[f"f_rank_{x}" for x in DIV_COLS], cols]
    cm.round(3).to_csv(OUT / "rank_corr.csv")
    rep = {"examples": ex, "describe": desc}
    (OUT / "check.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(ex, ensure_ascii=False, default=str)[:4000]); print(cm.round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["build", "check", "leak"])
    ap.add_argument("--raw", default="data/raw")
    a = ap.parse_args()
    {"build": build, "check": check, "leak": leak}[a.step](a)
