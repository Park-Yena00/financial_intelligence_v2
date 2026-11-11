"""표준 형식 외부자료 로드.

폴더 구조 (기본 data/external/standard/). 파일이 없으면 해당 자료는 None -> 관련 팩터는 건너뜀.
  fundamentals.csv   src/schema.FUNDAMENTAL_COLUMNS
  daily.csv          src/schema.DAILY_COLUMNS
  market_daily.csv   src/schema.MARKET_DAILY_COLUMNS
  macro_monthly.csv  src/schema.MACRO_COLUMNS
  beta_monthly.csv   date(YYYY-MM), asset_id, beta  (DataGuide 산출 월말 베타 등 외부 계산 베타)
  ivol_monthly.csv   date(YYYY-MM = 잔차 월 m), asset_id, ivol, n_obs  (src.ingest.ivol_build, FF3 일별 회귀)
  disclosure_scores.csv  asset_id, available_at, score_name, value[, rcept_no]  (2단계 공시 위험도)

test 격리: include_test=False(기본)이면 2022-01-01 이후 날짜/공시의 정보는 읽은 직후 버린다.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.factors.registry import ExternalData
from src.schema import (DAILY_REQUIRED, FUNDAMENTAL_COLUMNS, MACRO_COLUMNS, MARKET_DAILY_COLUMNS,
                        TEST_START, normalize_asset_id, require_columns)

DEFAULT_EXTERNAL_DIR = "data/external/standard"
FILES = {"fundamentals": "fundamentals.csv", "daily": "daily.csv",
         "market_daily": "market_daily.csv", "macro": "macro_monthly.csv",
         "beta_monthly": "beta_monthly.csv", "ivol_monthly": "ivol_monthly.csv",
         "disclosure": "disclosure_scores.csv"}
CUTOFF = pd.Timestamp(TEST_START + "-01")


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"asset_id": str}, encoding="utf-8")


def cut_test(name: str, df: pd.DataFrame) -> pd.DataFrame:
    if name == "disclosure":
        return df[pd.to_datetime(df["available_at"]) < CUTOFF]
    if name == "fundamentals":
        pe = pd.to_datetime(df["period_end"])
        av = pd.to_datetime(df["available_at"], errors="coerce")
        return df[(pe < CUTOFF) & (av.isna() | (av < CUTOFF))]
    if name in ("macro", "beta_monthly", "ivol_monthly"):
        return df[df["date"].astype(str).str[:7] < TEST_START]
    return df[pd.to_datetime(df["date"]) < CUTOFF]


def validate(name: str, df: pd.DataFrame) -> pd.DataFrame:
    required = {"fundamentals": [c for c in FUNDAMENTAL_COLUMNS if c not in ("is_cumulative", "basis", "source")],
                "daily": DAILY_REQUIRED, "market_daily": list(MARKET_DAILY_COLUMNS),
                "macro": list(MACRO_COLUMNS), "beta_monthly": ["date", "asset_id", "beta"],
                "ivol_monthly": ["date", "asset_id", "ivol"],
                "disclosure": ["asset_id", "available_at", "score_name", "value"]}[name]
    require_columns(df, required, name)
    if "asset_id" in df:
        df = df.assign(asset_id=normalize_asset_id(df["asset_id"]))
    return df


def load_external(path: str = DEFAULT_EXTERNAL_DIR, include_test: bool = False, verbose: bool = True) -> ExternalData:
    folder = Path(path)
    out = {}
    for name, fname in FILES.items():
        p = folder / fname
        if not p.exists():
            out[name] = None
            continue
        df = validate(name, _read(p))
        n0 = len(df)
        if not include_test:
            df = cut_test(name, df)
        if verbose:
            print(f"[external] {name}: {len(df):,}행 (test 격리로 제외 {n0 - len(df):,}행)")
        out[name] = df.reset_index(drop=True)
    extra = {}
    for k in ("beta_monthly", "ivol_monthly", "disclosure"):
        v = out.pop(k, None)
        if v is not None:
            extra[k] = v
    return ExternalData(**out, extra=extra)


def save_standard(df: pd.DataFrame, name: str, path: str = DEFAULT_EXTERNAL_DIR) -> Path:
    """파서 결과를 표준 위치에 저장(검증 후)."""
    df = validate(name, df)
    folder = Path(path)
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / FILES[name]
    df.to_csv(p, index=False, encoding="utf-8")
    return p
