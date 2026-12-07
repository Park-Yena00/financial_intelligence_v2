"""S4: 원자료 → 최종 입력 F35 패널을 한 경로로 계산 (2026-12-06, 규칙: docs/PIPELINE.md 'S4 사전 등록').

자료 끝은 환경변수 TEAM08_DATA_END(기본 2022-01-01, 이 날짜 이상 행은 읽지 않음)로만 정한다.
S4(리허설·검증)는 기본값으로만 실행한다. Test 기간(2022~2025)은 S10에서 한 번만 연다.

  python -m src.s4_build ingest            # DataGuide·IVOL·거시·NEWF 원자료 → 표준 중간 파일 (W/<자료끝>/...)
  python -m src.s4_build panel             # 중간 파일 → F35 패널 (W/<자료끝>/panel_F35.csv.gz)
  python -m src.s4_build verify            # 2021 이하 구간을 11/30 팩터 패널·12/06 F35 패널과 값 대조

walk-forward와 같은 함수(build_feature_table, build_newf_monthly, fund_records/build_fund_newf,
div_records/build_div_factors, ind_values, add_terms)만 호출한다. 계산 규칙을 새로 만들지 않는다.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG
from src.ingest.dataguide_build import data_end
from src.preprocess import rank_by_month, winsorize_by_month

# 경로 (기본값 = 팀 작업 환경). 교수님 실행(2026 추가 평가)에서는 환경변수로 바꾼다:
#   TEAM08_RAW_DIR  : DataGuide 엑셀·거시 CSV가 들어 있는 최상위 폴더(하위 폴더까지 파일 이름으로 찾음)
#   TEAM08_PROF_DIR : 교수님 월별 CSV 폴더 / TEAM08_WORK_DIR : 중간 파일·결과 폴더
U = Path("/mnt/user-data/uploads")
ROOT = Path(os.environ.get("TEAM08_WORK_DIR", "/home/claude/work")) / "s4"
RAW = Path(os.environ.get("TEAM08_PROF_DIR", "/home/claude/fresh/data/raw"))   # 교수님 자료. S10에서만 test 파일 추가
RAW_DIR = os.environ.get("TEAM08_RAW_DIR")


def _find(default: Path, name: str | None = None) -> Path:
    """TEAM08_RAW_DIR가 있으면 그 아래에서 파일 이름으로 찾고(하나만 있어야 함), 없으면 기본 경로."""
    if not RAW_DIR:
        return default
    name = name or default.name
    hits = sorted(p for p in Path(RAW_DIR).rglob(name) if p.is_file() and "_cut_2021" not in p.parts)
    if len(hits) != 1:
        raise FileNotFoundError(f"{RAW_DIR} 아래에서 {name} 를 하나만 찾아야 합니다: {hits}")
    return hits[0]


def _find_macro(kind: str) -> Path:
    """거시 CSV: 기본은 기존 폴더 규칙, TEAM08_RAW_DIR가 있으면 이름(rate/wti/fx 또는 금리/유가/환율)으로 찾음."""
    keys = {"rate": ("rate", "금리"), "wti": ("wti", "유가"), "fx": ("fx", "환율")}[kind]
    if not RAW_DIR:
        mdir = U / "월별거시변수csv" / ("_cut_2021" if not include_test() else "_staging")
        return next(p for p in mdir.glob("*.csv") if kind in p.name)
    hits = sorted(p for p in Path(RAW_DIR).rglob("*.csv") if any(k in p.name for k in keys) and "_cut_2021" not in p.parts)
    if len(hits) != 1:
        raise FileNotFoundError(f"거시 CSV({kind})를 하나만 찾아야 합니다: {hits}")
    return hits[0]
R = "f_rank_"


def W() -> Path:
    return ROOT / data_end().strftime("end_%Y-%m-%d")


def include_test() -> bool:
    return data_end() > pd.Timestamp("2022-01-01")


def _guard(df: pd.DataFrame, col="date"):
    """자료 끝 이후 월 행이 섞이면 중단."""
    last = (data_end() - pd.Timedelta(days=1)).strftime("%Y-%m")
    if df[col].astype(str).str[:7].max() > last:
        raise AssertionError(f"자료 끝({last}) 이후 행이 있습니다.")
    return df


def _wr(df, x, c=DEFAULT_CONFIG):
    v = df[x].replace([np.inf, -np.inf], np.nan)
    return (winsorize_by_month(v, df["date"], c.winsor_lower, c.winsor_upper),
            rank_by_month(v, df["date"], c.rank_low, c.rank_high))


# ----------------------------------------------------------------- 1. 원자료 반입
def ingest():
    from src.ingest import ivol_build, macro_csv
    from src.ingest.dataguide_build import build as dg_build
    from src.ingest.newf_build import SOURCES, read_sheet_until
    from src.rebuild_inputs import best_sheet
    w = W(); std = w / "data" / "external" / "standard"; w.mkdir(parents=True, exist_ok=True)
    if not (std / "fundamentals.csv").exists():
        dg_files = ["ClosingPrice", "UpperLimit", "LowerLimit", "CumulativeVolume", "SharesOutstanding", "MarketCap",
                    "CAPMBeta", "NI", "EquityAll", "AvailableAtN", "AvailableAtE"]
        d1 = {"NI": "공유용2", "EquityAll": "공유용2", "AvailableAtN": "공유용2", "AvailableAtE": "공유용2"}
        dirs = list(dict.fromkeys(_find(U / d1.get(f, "공유용1") / f"{f}.xlsx").parent for f in dg_files))
        dg_build(dirs, out_root=w / "data", cache_dir=w / "cache", verbose=False)
    if not (std / "ivol_monthly.csv").exists():
        ivol_build.build(_find(U / "ivol" / "DailyReturn.xlsx").parent,
                         volume_dir=_find(U / "공유용1" / "CumulativeVolume.xlsx").parent, out=std)
    if not (std / "macro_monthly.csv").exists():
        # S4: 2021-12까지 자른 복사본 / S10: 원본과 같은 전체 기간 복사본(_staging, 파일명 rate·wti·fx). 원본 한글 파일명은 전송 불가
        df = macro_csv.build(_find_macro("rate"), _find_macro("wti"), _find_macro("fx"))
        df.to_csv(std / "macro_monthly.csv", index=False)
    nf = w / "newf"; nf.mkdir(exist_ok=True)
    files = {"netbuying": _find(U / "공유용5" / "Netbuying.xlsx"), "open": _find(U / "공유용5" / "OpenPrice.xlsx"),
             "highlow": _find(U / "공유용6" / "highlow.xlsx"), "ret": _find(U / "ivol" / "DailyReturn.xlsx")}
    gpo, plus, divp = _find(U / "공유용5" / "GPOICF.xlsx"), _find(U / "공유용6" / "plus.xlsx"), _find(U / "공유용7" / "DividendP.xlsx")
    extra = {"gp": (gpo, "GP"), "oi": (gpo, "OI"), "cf": (gpo, "CF"), "tassets": (plus, "Tassets"),
             "dps": (divp, "DPS"), "div": (divp, "Dividend")}
    for k in ("equity_all", "avail_e", "ni"):
        nm = {"equity_all": "EquityAll", "avail_e": "AvailableAtE", "ni": "NI"}[k]
        extra[k] = (_find(U / "공유용2" / f"{nm}.xlsx"), None)
    todo = {n: (files[a], s) for n, (a, s) in SOURCES.items()} | extra
    for n, (p, s) in todo.items():
        f = nf / f"{n}.pkl"
        if f.exists():
            continue
        _, df = read_sheet_until(p, s or best_sheet(p), cutoff=str(data_end().date()))
        df.to_pickle(f); print(n, df.shape, df.index.max().date(), flush=True)


# ----------------------------------------------------------------- 2. 팩터 계산
def _panel():
    from src.data_loader import load_data
    p = load_data(str(RAW), include_test=include_test())
    return p[p["date"] <= (data_end() - pd.Timedelta(days=1)).strftime("%Y-%m")].reset_index(drop=True)


def base16(panel):
    from src.factors import FROZEN_FACTORS
    from src.ingest.standard import load_external
    from src.pipeline import build_feature_table
    ext = load_external(str(W() / "data" / "external" / "standard"), include_test=include_test(), verbose=False)
    feat, _ = build_feature_table(panel, ext, list(FROZEN_FACTORS), DEFAULT_CONFIG, verbose=False)
    keep = ["date", "asset_id"] + [c for c in feat.columns if c.startswith(("f_raw_", "f_rank_"))]
    return feat[keep]


def _L(names):
    return {n: pd.read_pickle(W() / "newf" / f"{n}.pkl") for n in names}


def _adj_close():
    from src.factors.newf import reconstruct_adjusted_close
    f = W() / "newf" / "close_adj_recon.pkl"
    if f.exists():
        return pd.read_pickle(f), pd.read_pickle(W() / "newf" / "f_width.pkl")
    L = _L(["ret_pct", "high_adj", "low_adj"])
    close = pd.read_pickle(W() / "cache" / "ClosingPrice.pkl")
    al = lambda x: x.reindex(index=L["ret_pct"].index, columns=L["ret_pct"].columns)
    adj, width = reconstruct_adjusted_close(al(close), L["ret_pct"], al(L["high_adj"]), al(L["low_adj"]))
    adj.to_pickle(f); width.to_pickle(W() / "newf" / "f_width.pkl")
    return adj, width


def newf(panel):
    from src.factors.newf import NEWF_COLS, build_newf_monthly
    L = _L(["net_for", "net_inst", "net_indiv", "open_adj", "ret_pct"])
    cols = L["ret_pct"].columns
    al = lambda x: x.reindex(index=L["ret_pct"].index, columns=cols)
    vol = al(pd.read_pickle(W() / "cache" / "CumulativeVolume.pkl"))
    adj, width = _adj_close()
    mc = panel.pivot(index="date", columns="asset_id", values="raw_mcap")
    mc.index = pd.PeriodIndex(mc.index, freq="M")
    codes6 = [c[1:] if c.startswith("A") and len(c) == 7 else c for c in cols]
    mc = mc.reindex(columns=codes6); mc.columns = cols
    m = build_newf_monthly(L["ret_pct"], vol, al(L["net_for"]), al(L["net_inst"]), al(L["net_indiv"]),
                           al(L["open_adj"]), adj, width, mc)
    m["asset_id"] = m["asset_id"].str.replace(r"^A(?=\w{6}$)", "", regex=True)
    m["date"] = (pd.PeriodIndex(m["month"], freq="M") + 1).astype(str)
    return m[["date", "asset_id", *NEWF_COLS]], NEWF_COLS


def fund3(panel):
    from src.factors.newf_fund import FUND_COLS, build_fund_newf, fund_records
    L = _L(["gp", "oi", "cf", "tassets", "equity_all", "avail_e"])
    rec, _ = fund_records(L["gp"], L["oi"], L["cf"], L["tassets"], L["equity_all"], L["avail_e"])
    f = build_fund_newf(panel, rec)
    return pd.concat([panel[["date", "asset_id"]], f], axis=1), FUND_COLS


def div(panel):
    from src.factors.dividend import DIV_COLS, build_div_factors, div_records
    L = _L(["dps", "div", "ni", "equity_all", "avail_e"])
    adj, _ = _adj_close()
    rec, _ = div_records(L["dps"], L["div"], L["ni"], L["equity_all"], L["avail_e"], None)
    f = build_div_factors(panel, rec, adj)
    return pd.concat([panel[["date", "asset_id"]], f], axis=1), DIV_COLS


def labels():
    from src.industry_diag import SRC, label_panel, read_text_sheet
    f = W() / "labels_KRXDn.csv.gz"
    if not f.exists():
        label_panel(read_text_sheet(_find(SRC), "KRXDn")).to_csv(f, index=False)
    lab = pd.read_csv(f, dtype={"asset_id": str})
    last = (data_end() - pd.Timedelta(days=1)).strftime("%Y-%m")
    return lab[lab["date"] <= last]               # 마지막 달 말 업종은 그 다음 달 행용 → 쓰지 않음


def panel():
    from src.final_sets import B24, TERMS11
    from src.ind_eval import ind_values
    from src.s2_inter import add_terms, col
    p = _panel()
    df = base16(p)
    for fn in (newf, fund3, div):
        m, cols = fn(p)
        df = df.merge(m, on=["date", "asset_id"], how="left")
        for x in cols:
            df[f"f_raw_{x}"], df[f"f_rank_{x}"] = _wr(df, x)
        df = df.drop(columns=list(cols))
    df = pd.concat([df, ind_values(df, labels())], axis=1)
    df = add_terms(df, TERMS11)
    df = df.merge(p[["date", "asset_id", "target"]], on=["date", "asset_id"], how="left")
    _guard(df)
    keep = ["date", "asset_id", "target"] + B24 + [R + "gpa"] + [col(t) for t in TERMS11] + \
        [c for c in df.columns if c.startswith("f_raw_")] + \
        [R + x for x in ("MOM3", "MAX", "IR_EXP")]                     # A(보고 전용)용
    keep = list(dict.fromkeys(k for k in keep if k in df.columns))
    out = W() / "panel_F35.csv.gz"
    df[keep].to_csv(out, index=False)
    print(out, df[keep].shape, df["date"].min(), df["date"].max())


# ----------------------------------------------------------------- 3. 2021 이하 대조
def verify():
    from src.final_sets import F35, PANEL as FINAL
    assert not include_test()
    new = pd.read_csv(W() / "panel_F35.csv.gz", dtype={"asset_id": str, "date": str})
    old = pd.read_csv(FINAL, dtype={"asset_id": str, "date": str})
    fo = pd.read_csv(Path("/home/claude/work/newf/factor_panel_newf_2001-2021.csv.gz"), dtype={"asset_id": str, "date": str})
    rep = {}
    for tag, ref, cols in (("F35", old, F35 + [R + "gpa"]),
                           ("factors_only", fo, [c for c in fo.columns if c.startswith(("f_raw_", "f_rank_")) and c in new.columns])):
        m = ref[["date", "asset_id"] + cols].merge(new[["date", "asset_id"] + cols], on=["date", "asset_id"],
                                                   how="outer", suffixes=("_o", "_n"), indicator=True)
        r = {"rows_only_old": int((m["_merge"] == "left_only").sum()), "rows_only_new": int((m["_merge"] == "right_only").sum())}
        m = m[m["_merge"] == "both"]
        bad = {}
        for c in cols:
            a, b = m[c + "_o"].to_numpy(float), m[c + "_n"].to_numpy(float)
            nan_diff = int((np.isnan(a) != np.isnan(b)).sum())
            ok = ~np.isnan(a) & ~np.isnan(b)
            mx = float(np.max(np.abs(a[ok] - b[ok]))) if ok.any() else 0.0
            if nan_diff or mx > 1e-9:
                bad[c] = {"nan_diff": nan_diff, "max_abs": mx,
                          "first_month": str(m.loc[(np.abs(np.nan_to_num(a - b)) > 1e-9) | (np.isnan(a) != np.isnan(b)), "date"].min())}
        r["n_cols"] = len(cols); r["mismatch"] = bad
        rep[tag] = r
    (W() / "verify.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps(rep, ensure_ascii=False, indent=1)[:4000])




# ----------------------------------------------------------------- 4. 누수 교란 (S4 사전 등록 4)
def leak_perturb(cut="2021-07-01", seed=0):
    """자료 끝 2022-01-01 중간 파일을 복사해 cut 이후 정보만 무작위로 바꾼 뒤 패널을 다시 만들고,
    date ≤ cut 월(그 달 행은 cut 전날까지 정보만 씀) 행의 F35 입력이 원래와 같은지 확인한다."""
    import shutil
    import src.s4_build as me
    src = W(); dst = ROOT / f"perturb_{cut}_s{seed}"
    rng = np.random.default_rng(seed); c = pd.Timestamp(cut); ci = int(c.strftime("%Y%m%d"))
    if not (dst / "panel_F35.csv.gz").exists():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("panel_F35.csv.gz", "verify.json", "close_adj_recon.pkl", "f_width.pkl"))
        av = pd.read_pickle(dst / "newf" / "avail_e.pkl")
        late = av.fillna(0).astype("int64") >= ci
        for f in list((dst / "newf").glob("*.pkl")) + list((dst / "cache").glob("*.pkl")):
            x = pd.read_pickle(f)
            if f.stem in ("avail_e", "AvailableAtE", "AvailableAtN"):
                m = np.broadcast_to((x.index >= c)[:, None], x.shape)
                x = x.mask(m & x.notna(), ci + 10000)                     # cut 이후 행의 발표일을 1년 뒤로
            else:
                m = np.broadcast_to((x.index >= c)[:, None], x.shape).copy()
                if f.parent.name == "newf" and f.stem in ("gp", "oi", "cf", "tassets", "equity_all", "ni", "dps", "div"):
                    m |= late.reindex(index=x.index, columns=x.columns, fill_value=False).to_numpy()
                noise = rng.lognormal(0, 0.5, x.shape) * np.where(rng.random(x.shape) < 0.5, -1, 1)
                x = x.mask(m, x * noise) if x.dtypes.iloc[0].kind == "f" else x
            x.to_pickle(f)
        std = dst / "data" / "external" / "standard"
        for name, dcol in (("daily", "date"), ("beta_monthly", "date"), ("ivol_monthly", "date"), ("macro_monthly", "date")):
            d = pd.read_csv(std / f"{name}.csv", dtype={"asset_id": str})
            m = pd.to_datetime(d[dcol].astype(str).str[:10]) >= c if name == "daily" else d[dcol].astype(str) >= cut[:7]
            for v in [k for k in d.columns if k not in ("date", "asset_id", "n_obs", "upper_hit", "lower_hit")]:
                d.loc[m, v] = d.loc[m, v] * rng.lognormal(0, 0.5, m.sum())
            d.to_csv(std / f"{name}.csv", index=False)
        fu = pd.read_csv(std / "fundamentals.csv", dtype={"asset_id": str})
        av2 = pd.to_datetime(fu["available_at"], errors="coerce")
        m = (av2 >= c) | (av2.isna() & (pd.to_datetime(fu["period_end"]) + pd.Timedelta(days=45) >= c))   # 발표일 결측 = 기본 규칙(+45/+90일)으로 cut 이후 공개
        fu.loc[m, "value"] = fu.loc[m, "value"] * rng.lognormal(0, 0.5, m.sum()) * np.where(rng.random(m.sum()) < .5, -1, 1)
        fu.to_csv(std / "fundamentals.csv", index=False)
        lab = pd.read_csv(dst / "labels_KRXDn.csv.gz", dtype={"asset_id": str})
        mm = lab["date"] > cut[:7]                                         # t 행 = t−1월 말 업종
        lab.loc[mm, "ind"] = rng.permutation(lab.loc[mm, "ind"].to_numpy())
        lab.to_csv(dst / "labels_KRXDn.csv.gz", index=False)
        p0 = me._panel
        def _pp():
            p = p0().copy(); mm = p["date"] >= cut[:7]
            for v in ("target", "raw_price", "raw_shares", "raw_mcap"):
                p.loc[mm, v] = p.loc[mm, v] * rng.lognormal(0, 0.5, mm.sum())
            return p
        me._panel = _pp; me.W = lambda: dst
        try:
            me.panel()
        finally:
            me._panel = p0
    from src.final_sets import F35
    a = pd.read_csv(src / "panel_F35.csv.gz", dtype={"asset_id": str, "date": str})
    b = pd.read_csv(dst / "panel_F35.csv.gz", dtype={"asset_id": str, "date": str})
    cols = F35 + [R + "gpa"]
    m = a.merge(b, on=["date", "asset_id"], suffixes=("_a", "_b"))
    rep = {}
    for lab_, sel in (("le_cut", m["date"] <= cut[:7]), ("after_cut", m["date"] > cut[:7])):
        mm = m[sel]
        diff = {c_: int(((mm[c_ + "_a"] - mm[c_ + "_b"]).abs() > 1e-12).sum() + (mm[c_ + "_a"].isna() != mm[c_ + "_b"].isna()).sum())
                for c_ in cols}
        rep[lab_] = {"rows": int(len(mm)), "changed_cells": sum(diff.values()),
                     "changed_cols": {k: v for k, v in diff.items() if v}}
    rep["pass"] = rep["le_cut"]["changed_cells"] == 0 and rep["after_cut"]["changed_cells"] > 0
    (dst / "leak.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps({k: (v if k == "pass" else {kk: vv for kk, vv in v.items() if kk != "changed_cols" or k == "le_cut"})
                      for k, v in rep.items()}, ensure_ascii=False, indent=1))


def trunc_check(end="2021-07-01"):
    """자료 끝을 end로 잘라 만든 패널의 end 이전 월 행 = 전체 자료 패널 (S4 사전 등록 4)."""
    from src.final_sets import F35
    a = pd.read_csv(W() / "panel_F35.csv.gz", dtype={"asset_id": str, "date": str})
    b = pd.read_csv(ROOT / f"end_{end}" / "panel_F35.csv.gz", dtype={"asset_id": str, "date": str})
    cols = F35 + [R + "gpa"]
    m = a.merge(b, on=["date", "asset_id"], suffixes=("_a", "_b"))
    diff = {c_: int(((m[c_ + "_a"] - m[c_ + "_b"]).abs() > 1e-12).sum() + (m[c_ + "_a"].isna() != m[c_ + "_b"].isna()).sum())
            for c_ in cols}
    bad = {k: v for k, v in diff.items() if v}
    first = {k: str(m.loc[((m[k + "_a"] - m[k + "_b"]).abs() > 1e-12) | (m[k + "_a"].isna() != m[k + "_b"].isna()), "date"].min())
             for k in bad}
    rep = {"rows": len(m), "months": [m["date"].min(), m["date"].max()], "changed": bad, "first_month": first,
           "pass": not bad}
    (ROOT / f"trunc_{end}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"ingest": ingest, "panel": panel, "verify": verify, "leak": leak_perturb, "trunc": trunc_check}[sys.argv[1]]()
