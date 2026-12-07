"""팀 수집 거시 CSV(경영 팀원 제공, ECOS·FRED 원자료) -> data/external/standard/macro_monthly.csv

입력 3개 (파일명은 인자로 받음, 원본은 수정하지 않음)
- 금리: 년월, 기준일, 월말값, 월평균            (CD 91일물, 연 %)
- 유가: 월, 월말기준일, WTI_말일, WTI_월평균     (USD/bbl)
- 환율: (빈 열), 월평균, 말일  + 2행째 '변환,원자료,원자료'  (원/달러, 천 단위 쉼표)

부록 A2의 ΔX는 월말 수준의 변화이므로 기본은 '월말' 열을 쓴다(level="end").
월평균(level="avg")은 민감도 점검용으로만 둔다.
월말 기준일이 그 달 25일 이전이면(월말 값이 아님) 중단한다.
원본 SHA-256과 사용 열은 macro_monthly.meta.json에 남긴다.

실행: python -m src.ingest.macro_csv --rate <금리.csv> --wti <유가.csv> --fx <환율.csv>
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.ingest.standard import DEFAULT_EXTERNAL_DIR


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _check_month_end(dates: pd.Series, ym: pd.Series, name: str) -> None:
    d = pd.to_datetime(dates)
    if (d.dt.strftime("%Y-%m") != ym.astype(str)).any():
        raise ValueError(f"{name}: 기준일의 연월이 행의 연월과 다릅니다.")
    if (d.dt.day < 25).any():
        raise ValueError(f"{name}: 월말 기준일이 25일 이전인 행이 있습니다(월말 값이 아님).")


def read_rate(path) -> pd.DataFrame:
    r = pd.read_csv(path, encoding="utf-8-sig")
    _check_month_end(r["기준일"], r["년월"], "금리")
    return pd.DataFrame({"date": r["년월"].astype(str), "end": pd.to_numeric(r["월말값"]),
                         "avg": pd.to_numeric(r["월평균"])})


def read_wti(path) -> pd.DataFrame:
    w = pd.read_csv(path, encoding="utf-8-sig")
    _check_month_end(w["월말기준일"], w["월"], "유가")
    return pd.DataFrame({"date": w["월"].astype(str), "end": pd.to_numeric(w["WTI_말일"]),
                         "avg": pd.to_numeric(w["WTI_월평균"])})


def read_fx(path) -> pd.DataFrame:
    f = pd.read_csv(path, encoding="utf-8-sig", thousands=",")
    f = f[f.iloc[:, 0].astype(str).str.match(r"^\d{4}-\d{2}$")]      # '변환' 행 제거
    cols = {c.strip(): c for c in f.columns}
    num = lambda c: pd.to_numeric(f[cols[c]].astype(str).str.replace(",", ""))
    return pd.DataFrame({"date": f.iloc[:, 0].astype(str), "end": num("말일"), "avg": num("월평균")})


def build(rate, wti, fx, level: str = "end") -> pd.DataFrame:
    if level not in ("end", "avg"):
        raise ValueError("level은 'end' 또는 'avg'")
    parts = {"cd91": read_rate(rate), "usdkrw": read_fx(fx), "wti": read_wti(wti)}
    out = None
    for name, d in parts.items():
        if d["date"].duplicated().any():
            raise ValueError(f"{name}: 월 중복")
        from src.ingest.dataguide_build import data_end
        d = d[pd.to_datetime(d["date"].astype(str).str[:7] + "-01") < data_end()]   # 자료 끝 이후 행 버림
        s = d.set_index("date")[level].rename(name)
        out = s.to_frame() if out is None else out.join(s, how="outer")
    out = out.sort_index()
    if (out[["usdkrw", "wti"]] <= 0).any().any():
        raise ValueError("환율·유가에 0 이하 값이 있어 로그 변화율을 만들 수 없습니다.")
    if out["cd91"].max() < 0.5 and out["cd91"].max() > 0:
        raise ValueError("cd91이 소수(0.035)로 보입니다. % 단위(3.5)여야 합니다.")
    return out.rename_axis("date").reset_index()[["date", "cd91", "usdkrw", "wti"]]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", required=True)
    ap.add_argument("--wti", required=True)
    ap.add_argument("--fx", required=True)
    ap.add_argument("--level", default="end", choices=["end", "avg"])
    ap.add_argument("--out", default=DEFAULT_EXTERNAL_DIR)
    a = ap.parse_args(argv)
    df = build(a.rate, a.wti, a.fx, a.level)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "macro_monthly.csv", index=False)
    meta = {"source": "팀 수집 CSV (ECOS CD91·원/달러 매매기준율, FRED WTI)", "level": a.level,
            "rule": "월별 마지막 영업일 값" if a.level == "end" else "월평균",
            "first_month": df["date"].min(), "last_month": df["date"].max(),
            "source_sha256": {k: _sha(v) for k, v in {"rate": a.rate, "wti": a.wti, "fx": a.fx}.items()}}
    (out / "macro_monthly.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"saved {len(df)} months ({df['date'].min()}~{df['date'].max()}, level={a.level}) -> {out / 'macro_monthly.csv'}")


if __name__ == "__main__":
    main()
