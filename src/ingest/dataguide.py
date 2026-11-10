"""DataGuide 원본 -> 표준 형식.

지금 구현된 것 (원본 형식과 무관)
- 값 정리: 콤마·공백·'N/A'·'-' -> float, 엑셀 날짜 시리얼 -> 날짜, 단위 환산(원/천원/백만원/억원)
- 종목코드 정리: 'A005930' -> '005930'
- 명세표(docs/DATA_SPEC_TEMPLATE.csv) 로드·검증
- wide 시트(행=날짜, 열=종목) -> long 변환기: 'Symbol' 같은 라벨 행을 찾아 헤더로 쓰는 파라미터형

원본 수령 후 할 일 (TODO, 파일을 직접 보고 확정)
1. read_dataguide_wide()의 label 값·헤더 위치가 실제 파일과 맞는지 확인 (필요시 인자만 조정)
2. to_fundamentals_standard(): 아이템 코드 -> 표준 항목(ni_parent, equity_parent), 회계기간·분기 해석,
   공시일 아이템(FP50000500) 결합 규칙 확정
3. to_daily_standard(): 수정주가 수익률·거래량·상장주식수·상하한가 아이템 매핑 확정
4. tests/test_dataguide_parser.py 에 실제 파일 일부를 손검산한 테스트 추가
5. src/reports.reconcile()로 경영학우 가공본과 대조
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.schema import normalize_asset_id

UNIT_SCALE = {"원": 1.0, "천원": 1e3, "백만원": 1e6, "억원": 1e8, "주": 1.0, "천주": 1e3,
              "%": 1.0, "배": 1.0, "": 1.0}
NA_TOKENS = {"", "N/A", "NA", "#N/A", "-", "nan", "NaN", "None"}

SPEC_COLUMNS = ["file", "sheet", "item_code", "item_name", "standard_item", "unit", "basis",
                "frequency", "period_start", "period_end", "is_cumulative", "includes_delisted",
                "adjusted", "disclosure_date_item", "asset_id_format", "extracted_at", "notes"]


def to_number(s: pd.Series) -> pd.Series:
    x = s.astype(str).str.strip().str.replace(",", "", regex=False)
    x = x.where(~x.isin(NA_TOKENS))
    return pd.to_numeric(x, errors="coerce")


def to_date(s: pd.Series) -> pd.Series:
    """'2020-03-31', '20200331', 2020-03-31 00:00:00, 엑셀 시리얼(43921) 모두 처리."""
    num = pd.to_numeric(s, errors="coerce")
    serial = num.between(20000, 80000)
    out = pd.to_datetime(s.where(~serial).astype(str).str.strip(), errors="coerce", format="mixed")
    out[serial] = pd.Timestamp("1899-12-30") + pd.to_timedelta(num[serial], unit="D")
    return out


def scale_unit(values: pd.Series, unit: str) -> pd.Series:
    if unit not in UNIT_SCALE:
        raise ValueError(f"알 수 없는 단위 '{unit}'. UNIT_SCALE에 추가하세요.")
    return values * UNIT_SCALE[unit]


def load_spec(path: str = "docs/DATA_SPEC_TEMPLATE.csv") -> pd.DataFrame:
    spec = pd.read_csv(path, dtype=str, encoding="utf-8").fillna("")
    missing = [c for c in SPEC_COLUMNS if c not in spec.columns]
    if missing:
        raise ValueError(f"명세표 컬럼 누락: {missing}")
    bad_unit = sorted(set(spec["unit"]) - set(UNIT_SCALE))
    if bad_unit:
        raise ValueError(f"명세표 단위 확인 필요: {bad_unit}")
    return spec


def read_dataguide_wide(path: str | Path, sheet=0, symbol_label: str = "Symbol",
                        item_label: str | None = "Item", date_label: str | None = None,
                        max_header_rows: int = 30) -> pd.DataFrame:
    """DataGuide식 wide 시트를 long(date, asset_id, item, value)으로 바꾼다.

    가정(원본 확인 후 검증 필요): 첫 열에 'Symbol' 라벨이 있는 행이 종목코드 행이고,
    'Item' 라벨 행이 아이템 코드 행이며, 그 아래 첫 열이 날짜인 데이터 행이 이어진다.
    """
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        raw = pd.read_excel(path, sheet_name=sheet, header=None, dtype=object)
    else:
        raw = None
        for enc in ("utf-8-sig", "cp949"):
            try:
                raw = pd.read_csv(path, header=None, dtype=object, encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        if raw is None:
            raise ValueError(f"인코딩을 알 수 없습니다: {path}")
    first = raw.iloc[:max_header_rows, 0].astype(str).str.strip()

    def row_of(label):
        hits = first.index[first == label]
        if len(hits) == 0:
            raise ValueError(f"{path.name}: 첫 열에서 '{label}' 행을 찾지 못했습니다. 인자를 조정하세요.")
        return hits[0]

    sym_row = row_of(symbol_label)
    item_row = row_of(item_label) if item_label else None
    data_start = (row_of(date_label) + 1) if date_label else max(sym_row, item_row or 0) + 1
    while data_start < len(raw) and to_date(raw.iloc[[data_start], 0]).isna().iloc[0]:
        data_start += 1                                   # 나머지 메타 행 건너뛰기

    codes = normalize_asset_id(raw.iloc[sym_row, 1:].astype(str))
    items = raw.iloc[item_row, 1:].astype(str).str.strip() if item_row is not None else pd.Series("", index=codes.index)
    body = raw.iloc[data_start:, :]
    dates = to_date(body.iloc[:, 0])
    vals = body.iloc[:, 1:]
    vals.columns = pd.MultiIndex.from_arrays([codes.values, items.values], names=["asset_id", "item"])
    vals.index = dates.values
    vals.index.name = "date"
    long = vals.stack(["asset_id", "item"], future_stack=True).rename("raw_value").reset_index()
    long["value"] = to_number(long["raw_value"])
    long = long.dropna(subset=["date"])
    dup = long.duplicated(["date", "asset_id", "item"])
    if dup.any():
        raise ValueError(f"{path.name}: (date, asset_id, item) 중복 {int(dup.sum())}건")
    return long[["date", "asset_id", "item", "value"]]


def to_fundamentals_standard(long: pd.DataFrame, spec: pd.DataFrame) -> pd.DataFrame:  # pragma: no cover
    """TODO(원본 수령 후): DataGuide 재무 long -> src/schema.FUNDAMENTAL_COLUMNS."""
    raise NotImplementedError("DataGuide 재무 원본과 명세 수령 후 작성 (모듈 docstring의 TODO 2)")


def to_daily_standard(long: pd.DataFrame, spec: pd.DataFrame) -> pd.DataFrame:  # pragma: no cover
    """TODO(원본 수령 후): DataGuide 일별 long -> src/schema.DAILY_COLUMNS."""
    raise NotImplementedError("DataGuide 일별 원본과 명세 수령 후 작성 (모듈 docstring의 TODO 3)")


__all__ = ["to_number", "to_date", "scale_unit", "load_spec", "read_dataguide_wide",
           "to_fundamentals_standard", "to_daily_standard", "UNIT_SCALE", "SPEC_COLUMNS", "np"]
