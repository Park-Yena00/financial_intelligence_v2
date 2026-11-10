"""거시 자료 직접 수집 -> data/external/standard/macro_monthly.csv

- WTI   : FRED DCOILWTICO (일별, 키 불필요) -> 월말(마지막 관측일) 값
- CD91  : ECOS 817Y002 시장금리(일별), 항목 010502000 CD(91일)       (코드 확인 필요)
- USDKRW: ECOS 731Y001 주요국 통화의 대원화환율(일별), 항목 0000001 원/미국달러 (코드 확인 필요)
ECOS 키는 환경변수 ECOS_API_KEY로 주입한다 (코드·저장소에 쓰지 않음).
수집 기록(출처, 시리즈 코드, 수집 시각)은 macro_monthly.meta.json 에 남긴다.

실행: python -m src.ingest.macro_fetch --start 2000-01 --end 2025-12
"""
from __future__ import annotations

import argparse
import io
import json
import os
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.ingest.standard import DEFAULT_EXTERNAL_DIR

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
ECOS_URL = ("https://ecos.bok.or.kr/api/StatisticSearch/{key}/json/kr/1/100000/"
            "{stat}/D/{start}/{end}/{item}")
ECOS_SERIES = {"cd91": ("817Y002", "010502000"), "usdkrw": ("731Y001", "0000001")}


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "fdi-team08-research"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def month_end_last(daily: pd.Series) -> pd.Series:
    """일별 -> 월별 마지막 관측값. index 'YYYY-MM'."""
    s = daily.dropna().sort_index()
    return s.groupby(s.index.strftime("%Y-%m")).last()


def fetch_fred(series: str = "DCOILWTICO") -> pd.Series:
    df = pd.read_csv(io.BytesIO(_get(FRED_URL.format(series=series))), na_values=["."])
    date_col = df.columns[0]
    return pd.Series(pd.to_numeric(df[series], errors="coerce").values,
                     index=pd.to_datetime(df[date_col]), name=series)


def fetch_ecos(stat: str, item: str, start: str, end: str, key: str | None = None) -> pd.Series:
    key = key or os.environ.get("ECOS_API_KEY")
    if not key:
        raise RuntimeError("환경변수 ECOS_API_KEY가 없습니다.")
    url = ECOS_URL.format(key=key, stat=stat, item=item,
                          start=start.replace("-", "") + "01", end=end.replace("-", "") + "31")
    js = json.loads(_get(url))
    if "StatisticSearch" not in js:
        raise RuntimeError(f"ECOS 응답 오류: {js}")
    rows = js["StatisticSearch"]["row"]
    s = pd.Series([float(r["DATA_VALUE"]) for r in rows],
                  index=pd.to_datetime([r["TIME"] for r in rows], format="%Y%m%d"))
    return s


def build_macro_monthly(start: str, end: str) -> pd.DataFrame:
    cols = {"wti": month_end_last(fetch_fred("DCOILWTICO"))}
    for name, (stat, item) in ECOS_SERIES.items():
        cols[name] = month_end_last(fetch_ecos(stat, item, start, end))
    df = pd.DataFrame(cols)
    df = df[(df.index >= start) & (df.index <= end)]
    return df.rename_axis("date").reset_index()[["date", "cd91", "usdkrw", "wti"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2000-01")
    ap.add_argument("--end", default="2025-12")
    ap.add_argument("--out", default=DEFAULT_EXTERNAL_DIR)
    a = ap.parse_args()
    df = build_macro_monthly(a.start, a.end)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "macro_monthly.csv", index=False)
    meta = {"collected_at": datetime.now(timezone.utc).isoformat(), "fred": "DCOILWTICO",
            "ecos": ECOS_SERIES, "rule": "월별 마지막 관측일 값", "start": a.start, "end": a.end}
    (out / "macro_monthly.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"saved {len(df)} months -> {out / 'macro_monthly.csv'}")


if __name__ == "__main__":
    main()
