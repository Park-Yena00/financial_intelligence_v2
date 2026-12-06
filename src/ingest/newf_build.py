"""NEWF 원자료 반입 (2026-11-27, 규칙: docs/PIPELINE.md 'NEWF').

DataGuide 엑셀(날짜 오름차순)을 읽되 cutoff(기본 2022-01-01) 이상인 날짜 행을 만나면 즉시 읽기를 멈춘다.
그 뒤 행(Test 기간 이후)은 해석하지 않는다.

  python -m src.ingest.newf_build --out /home/claude/work/newf \
      --netbuying <Netbuying.xlsx> --open <OpenPrice.xlsx> --highlow <highlow.xlsx> --ret <DailyReturn.xlsx>
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

CUTOFF = __import__("os").environ.get("TEAM08_DATA_END", "2022-01-01")   # Test 실행(S10)에서만 2026-01-01


def read_sheet_until(path, sheet: str | None = None, cutoff: str = CUTOFF) -> tuple[dict, pd.DataFrame]:
    """DataGuide 시트 1개 -> (메타, wide[index=날짜, columns='A'+6자리]). cutoff 이상 날짜 행에서 읽기 중단."""
    import openpyxl

    stop = dt.datetime.fromisoformat(cutoff)
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        ws = wb[sheet] if sheet else wb.worksheets[0]
        meta, idx, body, last = {}, [], [], None
        for r in ws.iter_rows(values_only=True):
            d = r[0]
            if isinstance(d, str):
                if not body:
                    meta[d] = r[1:]
                continue
            if not isinstance(d, dt.datetime):
                continue
            if d >= stop:                      # Test 기간 이후: 여기서 멈춤
                break
            if last is not None and d <= last:
                raise ValueError(f"{path}:{ws.title} 날짜가 오름차순이 아닙니다 ({last} -> {d}).")
            last = d
            idx.append(d)
            body.append(r[1:])
        title = ws.title
    finally:
        wb.close()
    codes = [str(c).strip() if c is not None else "" for c in meta["코드"]]
    keep = [i for i, c in enumerate(codes) if c and c != "None"]
    vals = pd.DataFrame([[b[i] for i in keep] for b in body], index=pd.to_datetime(idx),
                        columns=[codes[i] for i in keep]).apply(pd.to_numeric, errors="coerce")
    if vals.index.max() >= pd.Timestamp(cutoff):
        raise AssertionError("cutoff 이후 행이 남았습니다.")
    return {"sheet": title, "item": (meta.get("아이템코드") or [None])[0], "n_codes": len(keep),
            "first": str(vals.index.min().date()), "last": str(vals.index.max().date())}, vals


SOURCES = {  # 이름: (인자, 시트)
    "net_for": ("netbuying", "NetFor"), "net_inst": ("netbuying", "NetIn"), "net_indiv": ("netbuying", "NetRe"),
    "open_adj": ("open", None), "high_adj": ("highlow", "High"), "low_adj": ("highlow", "Low"),
    "ret_pct": ("ret", None),
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    for k in ("netbuying", "open", "highlow", "ret"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    report = json.loads((out / "newf_build_report.json").read_text()) if (out / "newf_build_report.json").exists() else {}
    for name, (arg, sheet) in SOURCES.items():
        if a.only and name not in a.only:
            continue
        f = out / f"{name}.pkl"
        if f.exists():
            continue
        meta, df = read_sheet_until(getattr(a, arg), sheet)
        df.to_pickle(f)
        report[name] = {**meta, "source": str(getattr(a, arg))}
        (out / "newf_build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
        print(name, meta, flush=True)


if __name__ == "__main__":
    main()
