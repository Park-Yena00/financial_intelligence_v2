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


def leak(a):
    """단계 1 실자료 교란: 2021-01-01 이후 일별 원자료를 모두 바꾼 뒤 재계산 -> 월 2020-12(예측 월 2021-01) 이하 불변."""
    from src.factors.daily import monthly_turnover_max, prepare_daily
    out = Path(a.out)
    d = load_inputs(Path(a.src), Path(a.cache))
    codes6 = [c[1:] if c.startswith("A") and len(c) == 7 else c for c in d["ret_pct"].columns]
    mc = professor_mcap(a.raw).reindex(columns=codes6); mc.columns = d["ret_pct"].columns
    def run(x):
        adj, w = reconstruct_adjusted_close(x["close_raw"], x["ret_pct"], x["high_adj"], x["low_adj"])
        return build_newf_monthly(x["ret_pct"], x["volume"], x["net_for"], x["net_inst"], x["net_indiv"],
                                  x["open_adj"], adj, w, mc)
    sl = lambda x: x[x.index >= "2019-06-01"]          # 계산량 절약: 2019-06 이후만 (60거래일 창 여유 포함)
    base = run({k: sl(v) for k, v in d.items()})
    rng = np.random.default_rng(7)
    p = {}
    for k, v in d.items():
        v = sl(v).astype(float).copy(); fut = v.index >= "2021-01-01"
        v.loc[fut] = v.loc[fut].to_numpy() * rng.uniform(0.3, 3.0, v.loc[fut].shape)
        p[k] = v
    first = p["ret_pct"].index[p["ret_pct"].index >= "2021-01-01"][0]
    p["ret_pct"].loc[first] = 30.0                    # 다음 달 첫 거래일 +30%
    new = run(p)
    k = ["month", "asset_id"]
    A = base[base["month"] <= "2020-12"].set_index(k)[NEWF_COLS]; B = new[new["month"] <= "2020-12"].set_index(k)[NEWF_COLS]
    same = bool(((A == B) | (A.isna() & B.isna())).all().all())
    later_changed = int((base[base["month"] >= "2021-01"].set_index(k)[NEWF_COLS]
                         != new[new["month"] >= "2021-01"].set_index(k)[NEWF_COLS]).sum().sum())
    # 기존 TURNOVER·MAX (실자료 daily.csv)
    daily = pd.read_csv(a.daily, dtype={"asset_id": str})
    daily = daily[daily["date"] >= "2020-06-01"].reset_index(drop=True)
    panel = load_data(a.raw, include_test=False)
    panel = panel[panel["date"] >= "2020-06"].reset_index(drop=True)
    from src.config import DEFAULT_CONFIG as C
    t0 = monthly_turnover_max(panel, prepare_daily(daily), C)
    dp = daily.astype({"volume": float}).copy(); fut = dp["date"] >= "2021-01-01"
    dp.loc[fut, "ret"] = rng.normal(0, 0.1, fut.sum()); dp.loc[fut, "volume"] = rng.integers(1, 10**7, fut.sum())
    t1 = monthly_turnover_max(panel, prepare_daily(dp), C)
    upto = (panel["date"] <= "2021-01").to_numpy()
    old_same = bool(np.allclose(t0[upto].fillna(-9), t1[upto].fillna(-9)))
    old_later = int((~np.isclose(t0[~upto].fillna(-9), t1[~upto].fillna(-9))).sum())
    rep = {"newf_rows_le_2020-12_unchanged": same, "newf_later_cells_changed": later_changed,
           "turnover_max_rows_le_2021-01_unchanged": old_same, "turnover_max_later_cells_changed": old_later}
    (out / "newf_leak.json").write_text(json.dumps(rep, indent=1)); print(rep)


def fund(a):
    """보류 3개(gpa·accruals·cfp) 계산 후 newf 패널에 추가 (2026-11-28)."""
    from src.factors.newf_fund import FUND_COLS, build_fund_newf, fund_records
    src, out = Path(a.src), Path(a.out)
    L = {n: _cut(pd.read_pickle(src / f"{n}.pkl")) for n in ("gp", "oi", "cf", "tassets", "equity_all", "avail_e")}
    rec, st = fund_records(L["gp"], L["oi"], L["cf"], L["tassets"], L["equity_all"], L["avail_e"])
    rec.to_csv(out / "fund_newf_records.csv.gz", index=False)
    panel = load_data(a.raw, include_test=False)
    f = build_fund_newf(panel, rec)
    m = pd.concat([panel[["date", "asset_id"]], f], axis=1)
    pp = out / "factor_panel_newf_2001-2021.csv.gz"
    df = pd.read_csv(pp, dtype={"asset_id": str, "date": str})
    df = df.drop(columns=[c for c in df.columns if any(c == f"f_{k}_{x}" for k in ("raw", "rank") for x in FUND_COLS)])
    df = df.merge(m, on=["date", "asset_id"], how="left")
    c = DEFAULT_CONFIG
    for x in FUND_COLS:
        v = df[x].replace([np.inf, -np.inf], np.nan)
        df[f"f_raw_{x}"] = winsorize_by_month(v, df["date"], c.winsor_lower, c.winsor_upper)
        df[f"f_rank_{x}"] = rank_by_month(v, df["date"], c.rank_low, c.rank_high)
    df = df.drop(columns=FUND_COLS)
    if df["date"].max() >= "2022-01":
        raise AssertionError
    df.to_csv(pp, index=False)
    s = df[(df["date"] >= "2015-07") & df["ret_t"].notna()]
    rep = {"stats": st, "missing_pct_2015_07": {x: round(100 * s[f"f_raw_{x}"].isna().mean(), 2) for x in FUND_COLS}}
    (out / "fund_newf_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(rep, ensure_ascii=False, default=str)[:1500])


def maxn(a):
    """S2-10(보고 전용): 연속 N거래일 단순 합산 누적맥스 N = 1~20 (20거래일 창, t−1월 마지막 거래일에서 끝남)."""
    from src.factors.newf import MIN_VALID, WIN, month_windows
    d = load_inputs(Path(a.src), Path(a.cache))
    r = d["ret_pct"].to_numpy(float) / 100.0
    r = np.where(r > -1, r, np.nan)
    valid = np.isfinite(r) & (d["volume"].to_numpy(float) > 0)
    rv = np.where(valid, r, np.nan)
    cols = [c[1:] if c.startswith("A") and len(c) == 7 else c for c in d["ret_pct"].columns]
    rows = []
    for m, pos in month_windows(d["ret_pct"].index, WIN).items():
        Rw = rv[pos]; ok = np.isfinite(Rw).sum(axis=0) >= MIN_VALID
        res = np.full((len(cols), 20), np.nan)
        for j in np.flatnonzero(ok):
            x = Rw[:, j][np.isfinite(Rw[:, j])]
            cs = np.concatenate([[0.0], np.cumsum(x)])
            for n in range(1, 21):
                if x.size >= n:
                    res[j, n - 1] = (cs[n:] - cs[:-n]).max()
        rows.append(pd.DataFrame(res, columns=[f"MAXN{n}" for n in range(1, 21)]).assign(
            asset_id=cols, date=str(m + 1)))
    out = pd.concat(rows, ignore_index=True)
    out = out[out["date"] <= "2021-12"]
    out.to_csv(Path(a.out) / "maxn_monthly.csv.gz", index=False)
    print(out.shape)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build", "check", "leak", "fund", "maxn"])
    ap.add_argument("--daily", default="data/external/standard/daily.csv")
    ap.add_argument("--src", default="/home/claude/work/newf")
    ap.add_argument("--cache", default="/home/claude/work")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--panel", default="/home/claude/work/handoff/factor_panel_2001-2021.csv.gz")
    ap.add_argument("--out", default="/home/claude/work/newf")
    a = ap.parse_args(argv)
    {"build": build, "check": check, "leak": leak, "fund": fund, "maxn": maxn}[a.step](a)


if __name__ == "__main__":
    main()
