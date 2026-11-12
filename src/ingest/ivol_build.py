"""IVOL(고유변동성) 원천 자료 -> data/external/standard/ivol_monthly.csv

경영 팀 제공 자료(2026-11-11, 폴더 'ivol')와 'IVOL 논문 기반 회귀식' 문서의 계산 기준을 따른다.

입력 (DataGuide 원본 엑셀, 일별 2000-01-04 ~ 2025-12-30)
- DailyReturn.xlsx : 종목별 일별 수정주가수익률(%)       S41000170F
- KospiReturn.xlsx : KOSPI 일별 수익률(%)                 I.001
- smb.xlsx, hml.xlsx: DataGuide 2x3 SMB·HML 일별 수익률(%) 3FM.2B3.SMB / HML
- cd.xlsx          : 무위험수익률, CD 91일물 유통수익률(연 %) E11.02.003.005 '시장금리:CD유통수익률(91)(%)'
                     (2026-11-12 교체. 회귀식 문서 기준과 일치. 아이템명에 'CD'가 없으면 중단)
  참고: cd_CP91_기존.xlsx = 11/11~11/12 결과에 쓴 CP(91일) E11.02.003.017. 재현·비교용으로 보관
        (python -m src.ingest.ivol_build <ivol 폴더> --volume <공유용1> --rf-file cd_CP91_기존.xlsx --allow-non-cd --out <다른 폴더>)
- (선택) CumulativeVolume.xlsx(공유용1): 거래량 0인 날(거래정지)을 회귀에서 제외하는 데 사용

계산 (월 m, 종목 i)
  R_i,d − Rf,d = α + β_M (R_M,d − Rf,d) + β_S SMB_d + β_H HML_d + ε_i,d    (OLS, 상수항 포함)
  IVOL_i,m = 잔차 ε의 표본표준편차(ddof=1),  관측일 수 N_m < 15 이면 결측
  % -> 소수(/100),  Rf,d = (금리/100)/252
  월 m 값은 파이프라인에서 다음 달 t = m+1 행에 붙는다(src/factors/ivol.py).

거래정지일 처리 — 확정 규칙(2026-11-12, 경영 팀 합의):
  회귀식 문서의 '해당 월의 일별 거래일'은 '그 종목이 실제로 거래된 날(거래량 > 0)'로 해석한다.
  DataGuide 수정주가수익률은 거래량 0인 날에도 0%로 채워져 있어(11/11 확인, 약 7.2만 셀) 이 날을 넣으면
  잔차가 인위적으로 작아진다. 따라서 거래량 0인 날은 그 종목 회귀에서만 제외하고(요인 자료·다른 날은 그대로),
  제외 후 유효 거래일이 15일 미만이면 결측으로 둔다. 파이프라인의 Beta·MAX·Turnover '유효 거래일'
  (수익률 관측 + 거래량 > 0, src/factors/daily.py) 원칙과 같다.
  exclude_nontrading=False(--keep-nontrading)는 경영 팀 원 코드(calculate.py) 재현·비교용이며 확정 규칙이 아니다.

실행: python -m src.ingest.ivol_build <ivol 폴더> [--volume <공유용1 폴더>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.ingest.dataguide_build import read_dataguide_sheet, strip_code
from src.ingest.standard import DEFAULT_EXTERNAL_DIR, save_standard

MIN_OBS = 15
DAYS_PER_YEAR = 252
FILES = {"ret": "DailyReturn", "mkt": "KospiReturn", "smb": "smb", "hml": "hml", "rf": "cd"}
RF_FILE = "cd.xlsx"
RF_REQUIRED = "CD"   # 무위험수익률 아이템명에 반드시 포함 (2026-11-12 결정: CD 91일물)


def check_rf_item(item_name: str, allow_non_cd: bool = False) -> None:
    """무위험수익률 아이템이 CD인지 확인한다. CP 등 다른 금리가 들어오면 조용히 쓰이지 않도록 중단."""
    if RF_REQUIRED not in item_name and not allow_non_cd:
        raise ValueError(f"무위험수익률 아이템이 CD가 아닙니다: '{item_name}'. 확정 기준은 CD 91일물입니다. "
                         "비교·재현용이면 --allow-non-cd 를 쓰고 --out 을 표준 폴더가 아닌 곳으로 지정하세요.")


def _series(path) -> tuple[pd.Series, dict]:
    meta, df = read_dataguide_sheet(path)
    if df.shape[1] != 1:
        raise ValueError(f"{path}: 단일 시계열이어야 합니다 (열 {df.shape[1]}개).")
    return df.iloc[:, 0], {"코드": str(meta["코드"][0]), "아이템코드": str(meta["아이템코드"][0]),
                           "아이템명": str(meta["아이템명"][0])}


def monthly_ivol(ret_pct: pd.DataFrame, mkt_pct: pd.Series, smb_pct: pd.Series, hml_pct: pd.Series,
                 rf_annual_pct: pd.Series, traded: pd.DataFrame | None = None,
                 min_obs: int = MIN_OBS) -> pd.DataFrame:
    """일별 wide(%) -> long DataFrame[month(YYYY-MM), code, ivol, n_obs, ...].

    traded: 같은 모양의 bool(거래량 > 0). 주어지면 False인 날은 그 종목 회귀에서 제외한다.
    """
    idx = ret_pct.index
    fac = pd.DataFrame({"mkt": mkt_pct, "smb": smb_pct, "hml": hml_pct, "rf": rf_annual_pct}).reindex(idx)
    fac = fac.apply(pd.to_numeric, errors="coerce")
    rf_d = fac["rf"] / 100 / DAYS_PER_YEAR
    X_all = np.column_stack([np.ones(len(idx)), fac["mkt"] / 100 - rf_d, fac["smb"] / 100, fac["hml"] / 100])
    Y_all = ret_pct.to_numpy(dtype=float) / 100 - rf_d.to_numpy()[:, None]
    ok_all = np.isfinite(Y_all) & np.isfinite(X_all).all(axis=1)[:, None]
    if traded is not None:
        ok_all &= traded.reindex(index=idx, columns=ret_pct.columns).fillna(False).to_numpy(dtype=bool)
    months = idx.to_period("M")
    rows = []
    codes = list(ret_pct.columns)
    for m in months.unique():
        sel = np.where(months == m)[0]
        X, Y, OK = X_all[sel], Y_all[sel], ok_all[sel]
        n_obs = OK.sum(axis=0)
        for j in np.where(n_obs >= min_obs)[0]:
            v = OK[:, j]
            x, y = X[v], Y[v, j]
            if np.linalg.matrix_rank(x) < x.shape[1]:
                continue
            b = np.linalg.lstsq(x, y, rcond=None)[0]
            e = y - x @ b
            rows.append((str(m), codes[j], float(np.std(e, ddof=1)), int(v.sum())))
    out = pd.DataFrame(rows, columns=["date", "code", "ivol", "n_obs"])
    return out


def build(ivol_dir, volume_dir=None, out: str | Path = DEFAULT_EXTERNAL_DIR, exclude_nontrading: bool = True,
          verbose: bool = True, rf_file: str = RF_FILE, allow_non_cd: bool = False) -> dict:
    if exclude_nontrading and volume_dir is None:
        raise ValueError("확정 규칙(거래량 0인 날 제외)에는 거래량 폴더(--volume, 공유용1)가 필요합니다. "
                         "경영 팀 원 코드 재현(비교용)만 하려면 --keep-nontrading 을 쓰세요.")
    d = Path(ivol_dir)
    paths = {k: d / f"{v}.xlsx" for k, v in FILES.items()}
    paths["rf"] = d / rf_file
    _, ret = read_dataguide_sheet(paths["ret"])
    series, metas = {}, {}
    for k in ("mkt", "smb", "hml", "rf"):
        series[k], metas[k] = _series(paths[k])
        if not series[k].index.equals(ret.index):
            raise ValueError(f"{paths[k].name}: 날짜가 DailyReturn과 다릅니다.")
    check_rf_item(metas["rf"]["아이템명"], allow_non_cd)
    traded = None
    if exclude_nontrading:
        _, vol = read_dataguide_sheet(Path(volume_dir) / "CumulativeVolume.xlsx")
        traded = vol.reindex(index=ret.index, columns=ret.columns) > 0
    long = monthly_ivol(ret, series["mkt"], series["smb"], series["hml"], series["rf"], traded)
    long["asset_id"] = strip_code(long["code"].tolist())
    std = Path(out)
    save_standard(long[["date", "asset_id", "ivol", "n_obs"]], "ivol_monthly", std)
    src = list(paths.values()) + ([Path(volume_dir) / "CumulativeVolume.xlsx"] if traded is not None else [])
    meta = {"rule": "월별 일별 FF3 OLS(상수항) 잔차 표본표준편차, 최소 15일, % -> 소수, Rf=(금리/100)/252, 월 m -> t=m+1",
            "exclude_nontrading_days": exclude_nontrading, "min_obs": MIN_OBS,
            "decision": ("확정 규칙(2026-11-12 경영 팀 합의): 거래량 0인 날 제외, 15일 미만 결측" if exclude_nontrading
                         else "비교용 실행: 거래량 0인 날 포함(경영 팀 원 코드 재현), 확정 규칙 아님"),
            "rf_source_item": metas["rf"]["아이템명"], "rf_source_code": metas["rf"]["아이템코드"],
            "rf_file": paths["rf"].name, "series": metas,
            "months": [long["date"].min(), long["date"].max()], "rows": int(len(long)),
            "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in src}}
    (std / "ivol_monthly.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    if verbose:
        print(json.dumps({k: meta[k] for k in ("months", "rows", "rf_file", "rf_source_item", "rf_source_code",
                                                    "exclude_nontrading_days")},
                         ensure_ascii=False))
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("ivol_dir")
    ap.add_argument("--volume", default=None, help="CumulativeVolume.xlsx 가 있는 폴더(공유용1)")
    ap.add_argument("--keep-nontrading", action="store_true",
                    help="비교용: 거래량 0인 날도 회귀에 포함(경영 팀 원 코드 재현). 확정 규칙 아님")
    ap.add_argument("--rf-file", default=RF_FILE, help="무위험수익률 파일명(기본 cd.xlsx = CD 91일물)")
    ap.add_argument("--allow-non-cd", action="store_true",
                    help="비교·재현용: CD가 아닌 금리(예: cd_CP91_기존.xlsx) 허용. --out 을 다른 폴더로 지정할 것")
    ap.add_argument("--out", default=DEFAULT_EXTERNAL_DIR)
    a = ap.parse_args(argv)
    if a.allow_non_cd and Path(a.out).resolve() == Path(DEFAULT_EXTERNAL_DIR).resolve():
        raise SystemExit("--allow-non-cd 결과는 표준 폴더(data/external/standard)에 쓸 수 없습니다. --out 을 지정하세요.")
    build(a.ivol_dir, a.volume, a.out, exclude_nontrading=not a.keep_nontrading, rf_file=a.rf_file,
          allow_non_cd=a.allow_non_cd)


if __name__ == "__main__":
    main()
