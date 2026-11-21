"""IVOL 시점 검증 (2026-11-21, 교수님 피드백: '코드에서 확인해야 할 부분' 두 가지만 검증).

① 월별로 나눠서 회귀: IVOL_m 은 월 m 의 일별 자료만으로 계산되는가
   (a) 독립 재계산: 생산 코드와 다른 방식(날짜 문자열로 달 선택, 정규방정식)으로 월 m 일별 자료만 써서
       다시 계산한 값이 표준 파일 ivol_monthly.csv 와 같은지 (전체 종목·월)
   (b) 이웃 달 교란: 월 m 의 앞·뒤 달 일별 자료(주식·KOSPI·SMB·HML·금리)를 임의 값으로 바꿔도
       생산 함수(monthly_ivol)가 내는 IVOL_m 이 그대로인지 (지정한 달)
② 계산 결과를 다음 달로 이동: 행 t(예측 대상 월)의 IVOL 이 정확히 월 m = t−1 값인지 (전체 행)

Test 기간(2022~)은 보지 않는다: 계산월 2021-11 까지(행 t 2021-12 까지)만 검사한다.

사용:
  python -m src.verify_ivol_timing <ivol 폴더> --volume <공유용1> --raw-dir data/raw \
      --external-dir data/external/standard --out outputs/ivol_timing
출력: summary.csv(검증 항목별 통과 여부), ivol_timing_detail.csv(종목·월별 IVOL과 통과 여부)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import load_data
from src.factors import ExternalData
from src.ingest.dataguide_build import read_dataguide_sheet, strip_code
from src.ingest.ivol_build import DAYS_PER_YEAR, FILES, MIN_OBS, RF_FILE, monthly_ivol
from src.ingest.standard import load_external
from src.pipeline import build_feature_table

LAST_CALC_MONTH = "2021-11"      # 행 t = 2021-12 까지 (Test 미개봉)
TOL = 1e-10


def load_daily(ivol_dir: str, volume_dir: str):
    d = Path(ivol_dir)
    _, ret = read_dataguide_sheet(d / f"{FILES['ret']}.xlsx")
    fac = {}
    for k in ("mkt", "smb", "hml"):
        _, s = read_dataguide_sheet(d / f"{FILES[k]}.xlsx")
        fac[k] = s.iloc[:, 0]
    _, s = read_dataguide_sheet(d / RF_FILE)
    fac["rf"] = s.iloc[:, 0]
    _, vol = read_dataguide_sheet(Path(volume_dir) / "CumulativeVolume.xlsx")
    traded = vol.reindex(index=ret.index, columns=ret.columns) > 0
    return ret, pd.DataFrame(fac).reindex(ret.index).apply(pd.to_numeric, errors="coerce"), traded


def independent_ivol(ret: pd.DataFrame, fac: pd.DataFrame, traded: pd.DataFrame, month: str) -> pd.Series:
    """월 month 의 일별 자료만 골라 정규방정식으로 FF3 잔차 표준편차를 다시 계산한다 (생산 코드와 독립)."""
    days = [i for i, dt in enumerate(ret.index) if pd.Timestamp(dt).strftime("%Y-%m") == month]
    R, F, T = ret.iloc[days], fac.iloc[days], traded.iloc[days]
    rf = F["rf"] / 100 / DAYS_PER_YEAR
    X = np.column_stack([np.ones(len(days)), F["mkt"] / 100 - rf, F["smb"] / 100, F["hml"] / 100])
    out = {}
    for c in R.columns:
        y = R[c].to_numpy(dtype=float) / 100 - rf.to_numpy()
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1) & T[c].fillna(False).to_numpy(dtype=bool)
        if ok.sum() < MIN_OBS:
            continue
        x, yy = X[ok], y[ok]
        if np.linalg.matrix_rank(x) < 4:
            continue
        b = np.linalg.solve(x.T @ x, x.T @ yy)
        e = yy - x @ b
        out[c] = float(np.sqrt(e @ e / (len(e) - 1)))
    return pd.Series(out, dtype=float)


def check_independent(ret, fac, traded, std: pd.DataFrame) -> pd.DataFrame:
    months = sorted({pd.Timestamp(d).strftime("%Y-%m") for d in ret.index})
    months = [m for m in months if m <= LAST_CALC_MONTH]
    rows = []
    for m in months:
        s = independent_ivol(ret, fac, traded, m)
        s.index = strip_code(list(s.index))
        rows.append(pd.DataFrame({"calc_month": m, "asset_id": s.index, "ivol_independent": s.values}))
    ind = pd.concat(rows, ignore_index=True)
    prod = std[std["date"] <= LAST_CALC_MONTH].rename(columns={"date": "calc_month", "ivol": "ivol_file"})
    m = prod.merge(ind, on=["calc_month", "asset_id"], how="outer", indicator=True)
    m["abs_diff"] = (m["ivol_file"] - m["ivol_independent"]).abs()
    m["pass_①a"] = (m["_merge"] == "both") & (m["abs_diff"] <= TOL)
    return m.drop(columns="_merge")


def check_neighbor_perturb(ret, fac, traded, month: str, seed: int = 0) -> pd.DataFrame:
    """월 month 의 앞·뒤 달을 포함해 넣고, 앞·뒤 달 값만 임의로 바꿔 생산 함수 결과를 비교한다."""
    per = ret.index.to_period("M")
    m = pd.Period(month, "M")
    keep = (per >= m - 1) & (per <= m + 1)
    R, F, T = ret[keep], fac[keep], traded[keep]
    base = monthly_ivol(R, F["mkt"], F["smb"], F["hml"], F["rf"], T)
    rng = np.random.default_rng(seed)
    nb = (R.index.to_period("M") != m)
    R2, F2 = R.copy(), F.copy()
    R2.loc[nb] = rng.normal(0, 20, size=R2.loc[nb].shape)          # 주식 일별 수익률(%)
    for c, sc in (("mkt", 10), ("smb", 5), ("hml", 5), ("rf", 3)):
        F2.loc[nb, c] = rng.normal(0, sc, size=nb.sum())
    pert = monthly_ivol(R2, F2["mkt"], F2["smb"], F2["hml"], F2["rf"], T)
    a = base[base["date"] == month].set_index("code")["ivol"]
    b = pert[pert["date"] == month].set_index("code")["ivol"]
    j = pd.concat({"ivol_original": a, "ivol_neighbors_perturbed": b}, axis=1)
    j["pass_①b"] = (j["ivol_original"] - j["ivol_neighbors_perturbed"]).abs().fillna(np.inf) <= 0
    j.index = strip_code(list(j.index))
    # 같은 함수에서 앞·뒤 달 값은 실제로 바뀌었는지 (교란이 효과가 있었는지)
    other = base[base["date"] != month].merge(pert[pert["date"] != month], on=["date", "code"])
    changed = float((other["ivol_x"] - other["ivol_y"]).abs().gt(1e-6).mean()) if len(other) else np.nan
    return j.rename_axis("asset_id").reset_index().assign(calc_month=month, neighbor_changed_share=changed)


def check_shift(raw_dir: str, external_dir: str, std: pd.DataFrame) -> pd.DataFrame:
    panel = load_data(raw_dir, include_test=False)
    ext = load_external(external_dir, include_test=False)
    feat, _ = build_feature_table(panel, ExternalData(extra={"ivol_monthly": ext.extra["ivol_monthly"]}),
                                  ["IVOL"], verbose=False)
    f = feat[["date", "asset_id", "x_IVOL"]].copy()
    f["calc_month"] = (pd.PeriodIndex(f["date"], freq="M") - 1).astype(str)
    s = std.rename(columns={"date": "calc_month", "ivol": "ivol_file"})[["calc_month", "asset_id", "ivol_file"]]
    m = f.merge(s, on=["calc_month", "asset_id"], how="left")
    same_month = f.merge(s.rename(columns={"calc_month": "date", "ivol_file": "ivol_same_month"}),
                         on=["date", "asset_id"], how="left")["ivol_same_month"].values
    m["ivol_same_month_file"] = same_month
    both_nan = m["x_IVOL"].isna() & m["ivol_file"].isna()
    m["pass_②"] = both_nan | ((m["x_IVOL"] - m["ivol_file"]).abs() <= 0)
    return m.rename(columns={"date": "use_month_t", "x_IVOL": "ivol_used_in_row_t"})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ivol_dir")
    ap.add_argument("--volume", required=True)
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--external-dir", default="data/external/standard")
    ap.add_argument("--perturb-months", default="2015-06,2015-07,2008-10,2020-03")
    ap.add_argument("--out", default="outputs/ivol_timing")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    std = pd.read_csv(Path(a.external_dir) / "ivol_monthly.csv", dtype={"asset_id": str})
    std["date"] = std["date"].astype(str).str[:7]

    ret, fac, traded = load_daily(a.ivol_dir, a.volume)
    ind = check_independent(ret, fac, traded, std)
    pert = pd.concat([check_neighbor_perturb(ret, fac, traded, m) for m in a.perturb_months.split(",")])
    sh = check_shift(a.raw_dir, a.external_dir, std)

    rows = [
        {"검증": "①a 월별 회귀: 월 m 일별 자료만으로 독립 재계산한 값 = 표준 파일 값",
         "대상": f"{ind['calc_month'].min()} ~ {ind['calc_month'].max()} 전체 종목·월", "건수": len(ind),
         "불일치": int((~ind['pass_①a']).sum()), "최대 차이": float(ind["abs_diff"].max())},
        {"검증": "①b 월별 회귀: 앞·뒤 달 자료를 임의로 바꿔도 월 m IVOL 불변",
         "대상": a.perturb_months, "건수": len(pert), "불일치": int((~pert['pass_①b']).sum()),
         "최대 차이": float((pert["ivol_original"] - pert["ivol_neighbors_perturbed"]).abs().max()),
         "비고": f"교란한 앞·뒤 달 IVOL이 실제로 바뀐 비율 {pert['neighbor_changed_share'].min():.1%} 이상"},
        {"검증": "② 다음 달 이동: 행 t 의 IVOL = 월 t−1 값",
         "대상": f"행 t {sh['use_month_t'].min()} ~ {sh['use_month_t'].max()} 전체", "건수": len(sh),
         "불일치": int((~sh['pass_②']).sum()), "최대 차이": float((sh["ivol_used_in_row_t"] - sh["ivol_file"]).abs().max()),
         "비고": f"행 t 값이 같은 달(t) 값과 같은 경우 {(sh['ivol_used_in_row_t'] == sh['ivol_same_month_file']).mean():.2%} (우연 일치만 가능)"},
    ]
    summ = pd.DataFrame(rows)
    summ["통과"] = summ["불일치"] == 0
    summ.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    detail = sh[["asset_id", "use_month_t", "calc_month", "ivol_used_in_row_t", "pass_②"]].merge(
        ind[["asset_id", "calc_month", "ivol_file", "ivol_independent", "pass_①a"]], on=["asset_id", "calc_month"], how="left")
    detail = detail[detail["ivol_used_in_row_t"].notna() | detail["ivol_file"].notna()]
    detail.to_csv(out / "ivol_timing_detail.csv.gz", index=False, encoding="utf-8-sig")
    pert.to_csv(out / "ivol_neighbor_perturb.csv", index=False, encoding="utf-8-sig")
    print(summ.to_string(index=False))
    return summ


if __name__ == "__main__":
    main()
