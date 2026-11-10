"""식별자·상장폐지 대조 (공유용3: ISIN·CompanyName·CRN·Delisting, DataGuide).

팩터 입력이 아니라 데이터 정합성 점검용이다. 교수님 패널(warmup·train)과 비교한다.
1. 종목 커버리지: 교수님 1,086종목이 DataGuide 식별자 파일에 있는지
2. ISIN 일치: 종목별 교수님 ISIN(마지막 관측) vs DataGuide 표준코드(마지막 관측)
3. 상장폐지: DataGuide 상장폐지일 이후 월에 교수님 수익률이 남아 있는지(있으면 이상),
   폐지일 이전에 수익률이 끊긴 기간 길이(정보용)

실행: python -m src.reconcile_ids <공유용3 폴더> [--raw data/raw] [--out outputs]
Test 구간은 열지 않는다(폐지일이 2022년 이후인 종목은 '2021-12 이후 폐지'로만 센다).
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.data_loader import load_data
from src.ingest.dataguide_build import read_dataguide_sheet
from src.schema import ASSET, DATE, TARGET


def _last_obs(wide: pd.DataFrame) -> pd.Series:
    return wide.ffill().iloc[-1] if len(wide) else pd.Series(dtype=object)


def _code6(cols) -> list[str]:
    return [str(c).strip().lstrip("A") for c in cols]


def reconcile(folder: str, raw_dir: str = "data/raw") -> tuple[dict, pd.DataFrame]:
    folder = Path(folder)
    panel = load_data(raw_dir)                                   # warmup + train만
    codes = sorted(panel[ASSET].unique())
    rep: dict = {"n_professor_codes": len(codes)}

    _, isin = read_dataguide_sheet(folder / "ISIN.xlsx", numeric=False)
    isin.columns = _code6(isin.columns)
    _, dl = read_dataguide_sheet(folder / "Delisting.xlsx", sheet="Sheet1", numeric=False)
    dl.columns = _code6(dl.columns)

    rep["missing_in_dataguide_ids"] = sorted(set(codes) - set(isin.columns))
    # ISIN: 교수님 파일의 종목별 마지막 관측 ISIN
    prof = pd.concat([pd.read_csv(Path(raw_dir) / f"{p}__isin.csv", dtype=str).set_index("month")
                      for p in ("warmup_2000", "train_2001_2021")])
    prof_last = _last_obs(prof)
    dg_last = _last_obs(isin)
    common = [c for c in codes if c in dg_last.index and pd.notna(prof_last.get(c)) and pd.notna(dg_last.get(c))]
    mism = [c for c in common if str(prof_last[c]).strip() != str(dg_last[c]).strip()]
    rep["isin_compared"] = len(common)
    rep["isin_not_compared_no_professor_isin"] = int(sum(1 for c in codes if pd.isna(prof_last.get(c))))
    rep["isin_mismatch"] = {c: [str(prof_last[c]), str(dg_last[c])] for c in mism}

    # 상장폐지일
    def _to_date(v):
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return pd.NaT
        if isinstance(v, (int, float)):                     # 20040702 형식
            return pd.to_datetime(str(int(v)), format="%Y%m%d", errors="coerce")
        return pd.to_datetime(v, errors="coerce")
    dl_date = dl.map(_to_date).ffill().iloc[-1] if len(dl) else pd.Series(dtype="datetime64[ns]")
    ret = panel.pivot(index=DATE, columns=ASSET, values=TARGET)
    rows = []
    for c in codes:
        d = dl_date.get(c, pd.NaT)
        s = ret[c].dropna() if c in ret else pd.Series(dtype=float)
        last = s.index.max() if len(s) else None
        rows.append({"asset_id": c, "delisting_date": d, "last_return_month": last})
    t = pd.DataFrame(rows)
    t["delist_month"] = t["delisting_date"].dt.to_period("M").astype(str).where(t["delisting_date"].notna())
    in_train = t["delist_month"].notna() & (t["delist_month"] <= "2021-12")
    t["return_after_delisting"] = in_train & t["last_return_month"].notna() & (t["last_return_month"] > t["delist_month"])
    gap = (pd.PeriodIndex(t.loc[in_train, "delist_month"], freq="M")
           - pd.PeriodIndex(t.loc[in_train, "last_return_month"].fillna("2000-01"), freq="M"))
    t.loc[in_train, "months_last_return_to_delist"] = [g.n for g in gap]
    rep["delisted_by_2021"] = int(in_train.sum())
    rep["delisted_after_2021"] = int((t["delist_month"].notna() & ~in_train).sum())
    rep["never_delisted"] = int(t["delist_month"].isna().sum())
    rep["return_after_delisting"] = t.loc[t["return_after_delisting"], "asset_id"].tolist()
    g = t.loc[in_train, "months_last_return_to_delist"]
    rep["delist_gap_months"] = {"0_or_1": int((g <= 1).sum()), "2_to_12": int(((g > 1) & (g <= 12)).sum()),
                                "over_12": int((g > 12).sum())}
    return rep, t


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args(argv)
    rep, t = reconcile(a.folder, a.raw)
    out = Path(a.out) / f"ids_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "delisting_check.csv", index=False)
    (out / "ids_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2, default=str))
    print(json.dumps({k: (v if not isinstance(v, (list, dict)) or len(v) < 12 else f"{len(v)}건")
                      for k, v in rep.items()}, ensure_ascii=False, indent=1, default=str))
    print("->", out)


if __name__ == "__main__":
    main()
