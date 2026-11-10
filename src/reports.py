"""데이터 점검 리포트: 커버리지(매핑·누락)와 가공본 대조."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.schema import ASSET, BASE_PREFIX, DATE, PERIOD, TARGET


def coverage_report(df: pd.DataFrame, factors, periods=("train",)) -> dict[str, pd.DataFrame]:
    """target이 있는 (종목, 월) 중 각 팩터 값이 있는 비율.

    반환: {'by_month': 월 x 팩터, 'by_year': 연 x 팩터, 'overall': 팩터별 요약}
    """
    d = df[df[PERIOD].isin(periods) & df[TARGET].notna()]
    cols = [BASE_PREFIX + f for f in factors]
    have = d[cols].notna().rename(columns=lambda c: c[len(BASE_PREFIX):])
    by_month = have.groupby(d[DATE].values).mean()
    by_month.insert(0, "n_assets", d.groupby(DATE).size().values)
    by_year = have.groupby(d[DATE].str[:4].values).mean()
    first = {f: (d.loc[have[f].values, DATE].min() if have[f].any() else None) for f in have.columns}
    overall = pd.DataFrame({"coverage": have.mean(), "first_month": pd.Series(first)})
    return {"by_month": by_month, "by_year": by_year, "overall": overall}


def mapping_report(panel: pd.DataFrame, external_ids: pd.Series, source: str) -> pd.DataFrame:
    """교수님 유니버스 종목 중 외부자료에 등장하는 종목 비율과 누락 목록."""
    universe = set(panel.loc[panel[TARGET].notna(), ASSET])
    ext = set(external_ids.dropna().astype(str))
    missing = sorted(universe - ext)
    extra = len(ext - universe)
    print(f"[{source}] 유니버스 {len(universe)}종목 중 {len(universe) - len(missing)} 매핑, "
          f"누락 {len(missing)}, 유니버스 밖 코드 {extra}")
    return pd.DataFrame({ASSET: missing, "source": source, "reason": "외부자료에 코드 없음"})


def reconcile(auto: pd.DataFrame, reference: pd.DataFrame, keys, value_cols,
              rtol: float = 1e-6, atol: float = 1e-9) -> tuple[pd.DataFrame, pd.DataFrame]:
    """자동화 결과와 경영학우 가공본(기준값) 대조.

    반환 (summary, mismatches). mismatches의 kind: only_auto | only_reference | value_diff | nan_mismatch
    """
    keys = list(keys)
    a = auto[keys + list(value_cols)]
    r = reference[keys + list(value_cols)]
    m = a.merge(r, on=keys, how="outer", suffixes=("_auto", "_ref"), indicator=True)
    rows, bad = [], []
    for c in value_cols:
        both = m["_merge"] == "both"
        va, vr = m[c + "_auto"], m[c + "_ref"]
        nan_mis = both & (va.isna() != vr.isna())
        close = np.isclose(va.astype(float), vr.astype(float), rtol=rtol, atol=atol)
        val_mis = both & va.notna() & vr.notna() & ~close
        rows.append({"column": c, "n_both": int(both.sum()),
                     "match_rate": 1 - (nan_mis | val_mis).sum() / max(int(both.sum()), 1),
                     "value_diff": int(val_mis.sum()), "nan_mismatch": int(nan_mis.sum())})
        for kind, mask in (("value_diff", val_mis), ("nan_mismatch", nan_mis)):
            x = m.loc[mask, keys + [c + "_auto", c + "_ref"]].rename(
                columns={c + "_auto": "auto", c + "_ref": "reference"})
            bad.append(x.assign(column=c, kind=kind))
    for kind, flag in (("only_auto", "left_only"), ("only_reference", "right_only")):
        bad.append(m.loc[m["_merge"] == flag, keys].assign(kind=kind))
    summary = pd.DataFrame(rows)
    summary.attrs["only_auto"] = int((m["_merge"] == "left_only").sum())
    summary.attrs["only_reference"] = int((m["_merge"] == "right_only").sum())
    return summary, pd.concat(bad, ignore_index=True)
