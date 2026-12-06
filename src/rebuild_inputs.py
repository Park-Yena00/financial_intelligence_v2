"""작업 환경 복구 (2026-12-06): 원자료 → 중간 파일 재생성. 모든 DataGuide 시트는 2022-01-01 행에서 읽기 중단.

  python -m src.rebuild_inputs newf_panel --factors <factor_panel_newf_2001-2021_factors_only.csv.gz>
  python -m src.rebuild_inputs div --dividend <DividendP.xlsx> --ni <NI.xlsx> --equity_all <EquityAll.xlsx> \
        --avail_e <AvailableAtE.xlsx> --close <ClosingPrice.xlsx> --ret <DailyReturn.xlsx> --highlow <highlow.xlsx>

산출(기존 경로와 같음): /home/claude/work/newf/factor_panel_newf_2001-2021.csv.gz, /home/claude/work/{dps_wide,div_wide,NI}.pkl,
/home/claude/work/newf/{equity_all,avail_e,close_adj_recon}.pkl
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data_loader import load_data
from src.factors.newf import reconstruct_adjusted_close
from src.ingest.newf_build import read_sheet_until

W = Path("/home/claude/work")


def best_sheet(path):
    """종목 수가 가장 많은 시트 (dataguide_build.read_dataguide_sheet와 같은 규칙)."""
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True)
    best, n0 = None, -1
    for ws in wb.worksheets:
        for r in ws.iter_rows(min_row=1, max_row=12, values_only=True):
            if r and r[0] == "코드":
                n = sum(v is not None for v in r[1:])
                if n > n0:
                    best, n0 = ws.title, n
                break
    wb.close()
    return best


def newf_panel(a):
    f = pd.read_csv(a.factors, dtype={"asset_id": str, "date": str})
    assert f["date"].max() < "2022-01"
    p = load_data(a.raw, include_test=False)[["date", "asset_id", "target"]].rename(columns={"target": "ret_t"})
    df = f.merge(p, on=["date", "asset_id"], how="left")
    (W / "newf").mkdir(parents=True, exist_ok=True)
    df.to_csv(W / "newf" / "factor_panel_newf_2001-2021.csv.gz", index=False)
    print(df.shape, df["date"].min(), df["date"].max(), "ret_t 결측", round(df["ret_t"].isna().mean(), 4))


def div(a):
    (W / "newf").mkdir(parents=True, exist_ok=True)
    _, dps = read_sheet_until(a.dividend, "DPS"); dps.to_pickle(W / "dps_wide.pkl")
    _, dv = read_sheet_until(a.dividend, "Dividend"); dv.to_pickle(W / "div_wide.pkl")
    _, ni = read_sheet_until(a.ni, best_sheet(a.ni)); ni.to_pickle(W / "NI.pkl")
    _, eq = read_sheet_until(a.equity_all, best_sheet(a.equity_all)); eq.to_pickle(W / "newf" / "equity_all.pkl")
    _, av = read_sheet_until(a.avail_e, best_sheet(a.avail_e)); av.to_pickle(W / "newf" / "avail_e.pkl")
    _, close = read_sheet_until(a.close, best_sheet(a.close))
    _, ret = read_sheet_until(a.ret, best_sheet(a.ret))
    _, hi = read_sheet_until(a.highlow, "High"); _, lo = read_sheet_until(a.highlow, "Low")
    cols = ret.columns; idx = ret.index
    al = lambda x: x.reindex(index=idx, columns=cols)
    adj, _ = reconstruct_adjusted_close(al(close), ret, al(hi), al(lo))
    adj.to_pickle(W / "newf" / "close_adj_recon.pkl")
    for n, x in {"dps": dps, "div": dv, "ni": ni, "eq": eq, "av": av, "adj": adj}.items():
        assert x.index.max() < pd.Timestamp("2022-01-01")
        print(n, x.shape, x.index.min().date(), x.index.max().date())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["newf_panel", "div"])
    for k in ("factors", "dividend", "ni", "equity_all", "avail_e", "close", "ret", "highlow"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--raw", default="data/raw")
    a = ap.parse_args()
    {"newf_panel": newf_panel, "div": div}[a.step](a)
