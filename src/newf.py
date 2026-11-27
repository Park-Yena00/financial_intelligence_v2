"""NEWF 실행 (2026-11-27, 규칙: docs/PIPELINE.md 'NEWF').

  python -m src.newf build --src /home/claude/work/newf --cache /home/claude/work --raw data/raw \
      --panel /home/claude/work/handoff/factor_panel_2001-2021.csv.gz --out /home/claude/work/newf
  python -m src.newf check --out /home/claude/work/newf
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG
from src.data_loader import load_data
from src.factors.newf import NEWF_COLS, build_newf_monthly, reconstruct_adjusted_close
from src.preprocess import rank_by_month, winsorize_by_month

END = "2021-12-31"


def _cut(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df.index <= END]
    if df.index.max() > pd.Timestamp(END):
        raise AssertionError
    return df


def load_inputs(src: Path, cache: Path) -> dict:
    d = {n: _cut(pd.read_pickle(src / f"{n}.pkl")) for n in
         ("net_for", "net_inst", "net_indiv", "open_adj", "high_adj", "low_adj", "ret_pct")}
    d["close_raw"] = _cut(pd.read_pickle(cache / "ClosingPrice.pkl"))     # 수정 전 종가(공유용1). 2022 이후는 즉시 버림
    d["volume"] = _cut(pd.read_pickle(cache / "CumulativeVolume.pkl"))
    idx = d["ret_pct"].index
    cols = d["ret_pct"].columns
    for k in d:
        if list(d[k].columns) != list(cols):
            raise ValueError(f"{k}: 종목 열 순서가 다릅니다.")
        d[k] = d[k].reindex(idx)
    return d


def professor_mcap(raw_dir: str) -> pd.DataFrame:
    p = load_data(raw_dir, include_test=False)
    w = p.pivot(index="date", columns="asset_id", values="raw_mcap")
    w.index = pd.PeriodIndex(w.index, freq="M")
    return w


def build(a):
    src, out = Path(a.src), Path(a.out)
    d = load_inputs(src, Path(a.cache))
    adj, width = reconstruct_adjusted_close(d["close_raw"], d["ret_pct"], d["high_adj"], d["low_adj"])
    adj.to_pickle(out / "close_adj_recon.pkl"); width.to_pickle(out / "f_width.pkl")
    codes6 = [c[1:] if c.startswith("A") and len(c) == 7 else c for c in d["ret_pct"].columns]
    mc = professor_mcap(a.raw).reindex(columns=codes6)
    mc.columns = d["ret_pct"].columns
    m = build_newf_monthly(d["ret_pct"], d["volume"], d["net_for"], d["net_inst"], d["net_indiv"],
                           d["open_adj"], adj, width, mc)
    m["asset_id"] = m["asset_id"].str.replace(r"^A(?=\w{6}$)", "", regex=True)
    m["date"] = (pd.PeriodIndex(m["month"], freq="M") + 1).astype(str)          # 월 m -> 예측 월 t = m+1
    m.to_csv(out / "newf_monthly.csv.gz", index=False)
    panel = pd.read_csv(a.panel, dtype={"asset_id": str, "date": str})
    df = panel.merge(m[["date", "asset_id", *NEWF_COLS]], on=["date", "asset_id"], how="left")
    c = DEFAULT_CONFIG
    for f in NEWF_COLS:
        x = df[f].replace([np.inf, -np.inf], np.nan)
        df[f"f_raw_{f}"] = winsorize_by_month(x, df["date"], c.winsor_lower, c.winsor_upper)
        df[f"f_rank_{f}"] = rank_by_month(x, df["date"], c.rank_low, c.rank_high)
    df = df.drop(columns=NEWF_COLS)
    if df["date"].max() >= "2022-01":
        raise AssertionError
    df.to_csv(out / "factor_panel_newf_2001-2021.csv.gz", index=False)
    matched = m.merge(panel[["date", "asset_id"]], on=["date", "asset_id"]).shape[0]
    print("monthly rows", len(m), "matched to panel", matched, "panel rows", len(panel))


def check(a):
    out = Path(a.out)
    df = pd.read_csv(out / "factor_panel_newf_2001-2021.csv.gz", dtype={"asset_id": str, "date": str})
    s = df[(df["date"] >= "2015-07") & df["ret_t"].notna()]
    rows = []
    for f in NEWF_COLS + ["MAX", "IVOL", "TURNOVER"]:
        x = s[f"f_raw_{f}"]
        rows.append({"factor": f, "missing_pct": round(100 * x.isna().mean(), 2), "p1": x.quantile(0.01),
                     "median": x.median(), "p99": x.quantile(0.99)})
    pd.DataFrame(rows).to_csv(out / "newf_basic_stats.csv", index=False)
    base = ["REV", "MOM3", "MOM6", "MOM12_2", "MOM12_6", "SIZE", "BM", "EP", "ROE", "TURNOVER", "MAX",
            "BETA_DG", "IVOL", "IR_EXP", "FX_EXP", "OIL_EXP"]
    cols = [f"f_rank_{f}" for f in NEWF_COLS + base]
    C = s.groupby("date")[cols].corr(method="pearson")      # 순위값의 피어슨 = 스피어만
    C = C.groupby(level=1).mean().reindex(index=cols, columns=cols)
    C.index = C.columns = [c[7:] for c in cols]
    C.round(3).to_csv(out / "newf_rank_corr.csv")
    w = pd.read_pickle(out / "f_width.pkl")
    w = w[w.index >= "2015-07-01"].to_numpy().ravel()
    w = w[np.isfinite(w)]
    rep = {"f_width_share_le_0.001": float((w <= 0.001).mean()), "n": int(w.size)}
    (out / "newf_check.json").write_text(json.dumps(rep, indent=1))
    print(pd.DataFrame(rows).to_string(index=False)); print(rep)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build", "check"])
    ap.add_argument("--src", default="/home/claude/work/newf")
    ap.add_argument("--cache", default="/home/claude/work")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--panel", default="/home/claude/work/handoff/factor_panel_2001-2021.csv.gz")
    ap.add_argument("--out", default="/home/claude/work/newf")
    a = ap.parse_args(argv)
    {"build": build, "check": check}[a.step](a)


if __name__ == "__main__":
    main()
