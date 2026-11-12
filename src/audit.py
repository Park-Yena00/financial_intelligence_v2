"""실데이터 파이프라인 점검(audit).

    python -m src.audit                       # data/raw + data/external/standard (+ data/external/cache)

검사 항목
1. test 격리: feature table·외부자료에 2022-01 이후 정보가 없는지
2. 실데이터 누수 검사: 기준월 T 이후의 모든 원천 값(교수님 수익률·가격, 일별, 재무 발표분, 베타)을
   무작위로 바꿔도 T 이하 행의 팩터가 그대로인지 (여러 T)
3. 손계산 대조: 무작위 표본 행에서 가격 팩터(교수님 CSV)와 TURNOVER·MAX·BETA_DG(DataGuide 원본 캐시)를
   파이프라인과 독립된 단순 계산으로 다시 구해 비교
4. 커버리지·매핑: 팩터별 확보율과 연도별 최저 확보율
결과: outputs/audit_<시각>/audit_report.json, coverage_by_year.csv
"""
from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.asof import impute_available_at
from src.config import DEFAULT_CONFIG
from src.data_loader import load_data
from src.factors import REGISTRY
from src.factors.registry import ExternalData
from src.ingest.standard import load_external
from src.pipeline import build_feature_table
from src.reports import coverage_report
from src.schema import ASSET, BASE_PREFIX, DATE, RAW_MCAP, RAW_PRICE, RAW_SHARES, TARGET, TEST_START


def perturb_after(panel: pd.DataFrame, ext: ExternalData, T: str, seed: int = 0):
    """T월 이후(포함) 정보만 무작위로 바꾼 (panel, external)."""
    rng = np.random.default_rng(seed)
    p = panel.copy()
    fut = p[DATE] >= T
    for c in (TARGET, RAW_PRICE, RAW_SHARES, RAW_MCAP):
        p.loc[fut, c] = p.loc[fut, c] * rng.uniform(0.3, 3.0, fut.sum())
    cut = pd.Timestamp(T + "-01")
    out = {}
    if ext.fundamentals is not None:
        f = impute_available_at(ext.fundamentals, DEFAULT_CONFIG).drop(columns="available_imputed")
        ff = f["available_at"] >= cut
        f.loc[ff, "value"] = f.loc[ff, "value"] * rng.uniform(-3, 3, ff.sum())
        out["fundamentals"] = f
    if ext.daily is not None:
        d = ext.daily.copy()
        df_ = pd.to_datetime(d["date"]) >= cut
        d.loc[df_, "volume"] = d.loc[df_, "volume"] * rng.uniform(0.1, 10, df_.sum())
        if "upper_hit" in d:
            d.loc[df_, "upper_hit"] = rng.random(df_.sum()) < 0.3
        out["daily"] = d
    extra = dict(ext.extra)
    if "beta_monthly" in extra:
        b = extra["beta_monthly"].copy()
        bf = b["date"].astype(str).str[:7] >= T
        b.loc[bf, "beta"] = rng.normal(1, 1, bf.sum())
        extra["beta_monthly"] = b
    if "ivol_monthly" in extra:
        v = extra["ivol_monthly"].copy()
        vf = v["date"].astype(str).str[:7] >= T
        v.loc[vf, "ivol"] = rng.uniform(0.001, 0.2, vf.sum())
        extra["ivol_monthly"] = v
    if "disclosure" in extra:
        dd = extra["disclosure"].copy()
        dm = pd.to_datetime(dd["available_at"]) >= cut
        dd.loc[dm, "value"] = rng.integers(0, 5, dm.sum()).astype(float) + 10
        extra["disclosure"] = dd
    macro = ext.macro
    if macro is not None:
        macro = macro.copy()
        mf = macro["date"].astype(str).str[:7] >= T
        for c in ("cd91", "usdkrw", "wti"):
            macro.loc[mf, c] = macro.loc[mf, c] * rng.uniform(0.5, 2.0, mf.sum())
    pert = ExternalData(fundamentals=out.get("fundamentals"), daily=out.get("daily"),
                        market_daily=ext.market_daily, macro=macro, extra=extra)
    base = ExternalData(fundamentals=(impute_available_at(ext.fundamentals, DEFAULT_CONFIG)
                                      .drop(columns="available_imputed") if ext.fundamentals is not None else None),
                        daily=ext.daily, market_daily=ext.market_daily, macro=ext.macro, extra=dict(ext.extra))
    return p, pert, base


def leak_check(panel, ext, T: str, factors) -> dict:
    p2, pert, base = perturb_after(panel, ext, T)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a, _ = build_feature_table(panel, base, factors, verbose=False)
        b, _ = build_feature_table(p2, pert, factors, verbose=False)
    upto, after = a[DATE] <= T, a[DATE] > T
    res = {}
    for f in factors:
        c = BASE_PREFIX + f
        same = np.allclose(a.loc[upto, c].fillna(-9e99), b.loc[upto, c].fillna(-9e99), rtol=0, atol=0)
        changed = not np.allclose(a.loc[after, c].fillna(0), b.loc[after, c].fillna(0))
        res[f] = {"unchanged_up_to_T": bool(same), "changed_after_T": bool(changed)}
    return res


def hand_check(feat: pd.DataFrame, raw_dir: str, cache_dir: str, n: int = 30, seed: int = 0) -> pd.DataFrame:
    """파이프라인과 독립된 계산으로 표본 행의 팩터를 재계산."""
    rng = np.random.default_rng(seed)
    ret = pd.concat([pd.read_csv(Path(raw_dir) / f"{p}__adjusted_monthly_return.csv", dtype={"month": str})
                     .set_index("month") for p in ("warmup_2000", "train_2001_2021")])
    mc = pd.concat([pd.read_csv(Path(raw_dir) / f"{p}__raw_month_end_market_cap.csv", dtype={"month": str})
                    .set_index("month") for p in ("warmup_2000", "train_2001_2021")])
    cache = Path(cache_dir)
    have_cache = (cache / "ClosingPrice.pkl").exists()
    if have_cache:
        C = pd.read_pickle(cache / "ClosingPrice.pkl")
        V = pd.read_pickle(cache / "CumulativeVolume.pkl")
        SH = pd.read_pickle(cache / "SharesOutstanding.pkl")
        U = pd.read_pickle(cache / "UpperLimit.pkl")
        L = pd.read_pickle(cache / "LowerLimit.pkl")
        B = pd.read_pickle(cache / "CAPMBeta.pkl")
        cmonth = C.index.to_period("M")
    cand = feat[(feat["period"] == "train") & feat[TARGET].notna() & (feat[DATE] >= "2002-01")]
    rows = cand.iloc[rng.choice(len(cand), size=min(n, len(cand)), replace=False)]
    out = []
    for _, row in rows.iterrows():
        code, t = row[ASSET], pd.Period(row[DATE])
        r = ret[code]
        get = lambda k: r.get(str(t - k), np.nan)
        comp = lambda a, b: np.prod([1 + get(k) for k in range(a, b - 1, -1)]) - 1
        exp = {"REV": get(1), "MOM3": comp(3, 1), "MOM6": comp(6, 1), "MOM12_2": comp(12, 2),
               "MOM12_6": comp(12, 7), "SIZE": np.log(mc[code].get(str(t - 1), np.nan))}
        A = "A" + code
        if have_cache and A in C.columns:
            w = cmonth == (t - 1)
            traded = C.loc[w, A].notna() & (V.loc[w, A] > 0)
            if traded.sum() >= DEFAULT_CONFIG.min_trading_days:
                exp["TURNOVER"] = (V.loc[w, A] / SH.loc[w, A])[traded].sum()
                up = ((C.loc[w, A] == U.loc[w, A]) & (U.loc[w, A] > 0) & traded).sum()
                dn = ((C.loc[w, A] == L.loc[w, A]) & (L.loc[w, A] > 0) & traded).sum()
                exp["MAX"] = (up - dn) / traded.sum()
            bw = B.index.to_period("M") == (t - 1)
            if bw.any():
                exp["BETA_DG"] = B.loc[bw, A].iloc[0]
        for k, v in exp.items():
            if BASE_PREFIX + k not in row:
                continue
            got = row[BASE_PREFIX + k]
            ok = (pd.isna(got) and pd.isna(v)) or (pd.notna(got) and pd.notna(v) and np.isclose(got, v, rtol=1e-9))
            out.append({"asset_id": code, "date": str(t), "factor": k, "pipeline": got, "hand": v, "match": bool(ok)})
    return pd.DataFrame(out)


def _usable(d: pd.Timestamp) -> pd.Period:
    """발표일 d -> 처음 쓸 수 있는 target 월 (월말 당일 발표는 한 달 더)."""
    m = pd.Period(d, "M") + 1
    return m + 1 if d.is_month_end else m


def hand_check_fundamentals(feat, mc_raw: pd.DataFrame, cache_dir: str, n: int = 40, seed: int = 1) -> pd.DataFrame:
    """12월 결산 기업 표본으로 EP·BM·ROE를 DataGuide 원본(달력 분기)에서 직접 재계산.

    자본은 EquityAll(주재무제표, 분기 말 잔액)이 캐시에 있으면 그것을, 없으면 Equity(연결, 결산)를 쓴다.
    발표일이 없거나 기간 말 이전인 경우 파이프라인과 같은 대체 규칙(4분기 = 결산 + 90일 월말, 나머지 = 분기 말 + 45일)을
    직접 적용한다. BM = 쓸 수 있는 가장 최근 자본 / MC_(t-1), ROE = TTM 순이익 / (자본_q + 자본_(q-4)) / 2.
    """
    cache = Path(cache_dir)
    if not (cache / "NI.pkl").exists():
        return pd.DataFrame()
    quarterly = (cache / "EquityAll.pkl").exists()
    NI = pd.read_pickle(cache / "NI.pkl")
    EQ = pd.read_pickle(cache / ("EquityAll.pkl" if quarterly else "Equity.pkl"))
    AN, AE = pd.read_pickle(cache / "AvailableAtN.pkl"), pd.read_pickle(cache / "AvailableAtE.pkl")
    from src.ingest.dataguide_build import fiscal_year_end_from_lag, fiscal_year_end_months
    if quarterly:
        dec = {c for c, m in fiscal_year_end_from_lag(EQ, AE.reindex(columns=EQ.columns)).items() if m == 12}
    else:
        dec = set()
        for c, m in fiscal_year_end_months(EQ).items():
            v = EQ[c].dropna()
            chg = v.index[1:][v.values[1:] != v.values[:-1]]
            if m == 12 and all(d.month == 1 for d in chg):
                dec.add(c)
    rng = np.random.default_rng(seed)
    cand = feat[(feat["period"] == "train") & feat["target"].notna() & (feat[DATE] >= "2006-01")
                & ("A" + feat[ASSET]).isin(dec) & feat["x_EP"].notna()]
    rows = cand.iloc[rng.choice(len(cand), size=min(n, len(cand)), replace=False)]
    q_idx = NI.index.to_period("Q")
    max_age = DEFAULT_CONFIG.max_fundamental_age_months

    def avail_of(raw, q):
        d = pd.to_datetime(str(int(raw)), format="%Y%m%d") if pd.notna(raw) else pd.NaT
        qe = q.end_time.normalize()
        if pd.isna(d) or d <= qe:                       # 결측·기간 말 이전 발표일 -> 대체 규칙
            if q.quarter == 4:
                d = qe + pd.Timedelta(days=DEFAULT_CONFIG.fallback_lag_days_annual) + pd.offsets.MonthEnd(0)
            else:
                d = qe + pd.Timedelta(days=DEFAULT_CONFIG.fallback_lag_days_quarter)
        return d

    out = []
    for _, row in rows.iterrows():
        code, t = row[ASSET], pd.Period(row[DATE])
        A = "A" + code
        mc = mc_raw[code].get(str(t - 1), np.nan)
        exp = {}
        # 순이익: 분기 단독값, TTM = 연속 4분기 합
        qv, qa = NI[A].groupby(q_idx).last(), AN[A].groupby(q_idx).last()
        # TTM 레코드는 연속 4분기가 모두 있을 때만 생기고, 4개 발표일 중 가장 늦은 날에 공개된다.
        # 쓸 수 있는 TTM 중 회계기간이 가장 최근인 것을 쓴다(최근 분기가 비면 이전 TTM으로 거슬러 감).
        ttm = np.nan
        for q in sorted((q for q in qv.index if pd.notna(qv.get(q))), reverse=True):
            four = [q - k for k in range(4)]
            if not all(pd.notna(qv.get(x)) for x in four):
                continue
            if _usable(max(avail_of(qa.get(x), x) for x in four)) <= t:
                if (t - q.asfreq("M", "end")).n <= max_age:
                    ttm = sum(qv[x] for x in four) * 1e3
                    exp["EP"] = ttm / mc
                break
        # 자본
        if quarterly:
            ev = EQ[A].groupby(q_idx).last()
            ea = AE[A].groupby(AE.index.to_period("Q")).last()
            av = {q: avail_of(ea.get(q), q) for q in ev.index if pd.notna(ev.get(q))}
            usable_e = [q for q in av if _usable(av[q]) <= t]
            if usable_e:
                q = max(usable_e)
                if (t - q.asfreq("M", "end")).n <= max_age:
                    e = ev[q] * 1e3
                    exp["BM"] = e / mc if e > 0 else np.nan
            # ROE 분모: (자본_q + 자본_(q-4))/2, 두 값이 모두 공개된 가장 최근 q
            usable_avg = [q for q in av if (q - 4) in av and _usable(max(av[q], av[q - 4])) <= t]
            if usable_avg and pd.notna(ttm):
                q = max(usable_avg)
                if (t - q.asfreq("M", "end")).n <= max_age:
                    avg = (ev[q] + ev[q - 4]) * 1e3 / 2
                    exp["ROE"] = ttm / avg if avg > 0 else np.nan
        else:
            y_idx = EQ.index.to_period("Y")
            ev = EQ[A].groupby(y_idx).last()
            ea = AE[A][AE.index.month == 12].groupby(AE.index[AE.index.month == 12].to_period("Y")).last()
            yq = lambda y: pd.Period(f"{y.year}Q4")
            usable_y = [y for y in ev.index if pd.notna(ev.get(y)) and _usable(avail_of(ea.get(y), yq(y))) <= t]
            if usable_y and pd.notna(ttm):
                y = max(usable_y)
                if (t - pd.Period(f"{y.year}-12", "M")).n <= max_age:
                    e = ev[y] * 1e3
                    exp["BM"] = e / mc if e > 0 else np.nan
                    if pd.notna(ev.get(y - 1)):
                        avg = (e + ev[y - 1] * 1e3) / 2
                        exp["ROE"] = ttm / avg if avg > 0 else np.nan
        for k, v in exp.items():
            got = row[BASE_PREFIX + k]
            ok = (pd.isna(got) and pd.isna(v)) or (pd.notna(got) and pd.notna(v) and np.isclose(got, v, rtol=1e-9))
            out.append({"asset_id": code, "date": str(t), "factor": k, "pipeline": got, "hand": v, "match": bool(ok)})
    return pd.DataFrame(out)


def hand_check_macro(feat, panel, macro, n: int = 40, seed: int = 2) -> pd.DataFrame:
    """거시 노출 독립 재계산: 원본 월말 수준에서 변화량을 다시 만들고, 종목별 과거 창으로 np.polyfit 기울기.

    X_Exp_{i,t} = ΔX_{t-1} × β_{i,t-1},  β_{i,t-1} = 월 t-60..t-1(창 안에서 r·ΔX 모두 관측) 단순회귀 기울기.
    """
    w, k = DEFAULT_CONFIG.macro_beta_window_months, DEFAULT_CONFIG.macro_beta_min_months
    lv = macro.copy()
    lv["date"] = lv["date"].astype(str).str[:7]
    lv = lv.set_index("date").sort_index()
    dx = {"IR_EXP": lv["cd91"].astype(float).diff(),
          "FX_EXP": np.log(lv["usdkrw"].astype(float)).diff(),
          "OIL_EXP": np.log(lv["wti"].astype(float)).diff()}
    ret = panel.pivot(index=DATE, columns=ASSET, values=TARGET)
    months = list(ret.index)
    rng = np.random.default_rng(seed)
    cand = feat[feat[DATE] >= "2006-01"].dropna(subset=[BASE_PREFIX + "IR_EXP"])
    sample = cand.iloc[rng.choice(len(cand), size=min(n, len(cand)), replace=False)]
    rows = []
    for _, r in sample.iterrows():
        t, a = r[DATE], r[ASSET]
        i = months.index(t)
        win = months[max(0, i - w):i]                       # t-60 .. t-1
        for f, x in dx.items():
            xs = x.reindex(win).values
            ys = ret.loc[win, a].values
            ok = ~np.isnan(xs) & ~np.isnan(ys)
            exp = np.nan
            if ok.sum() >= k:
                beta = np.polyfit(xs[ok], ys[ok], 1)[0]
                exp = beta * x.get(months[i - 1], np.nan)
            got = r[BASE_PREFIX + f]
            rows.append({"date": t, "asset_id": a, "factor": f, "expected": exp, "pipeline": got,
                         "match": bool(np.isclose(exp, got, rtol=1e-6, atol=1e-10)
                                       or (np.isnan(exp) and np.isnan(got)))})
    return pd.DataFrame(rows)


def hand_check_ivol(feat, ivol_dir: str, cache_dir: str, n: int = 40, seed: int = 3,
                    external_dir: str = "data/external/standard") -> pd.DataFrame:
    """IVOL 독립 재계산: DataGuide 원본 엑셀에서 월 m=t−1 일별 자료를 다시 읽어 정규방정식으로 FF3 회귀.

    파이프라인(np.linalg.lstsq)과 다른 풀이(np.linalg.solve(X'X, X'y))를 쓴다. 거래량 0인 날은 제외(원본 캐시).
    """
    from src.ingest.dataguide_build import read_dataguide_sheet
    d = Path(ivol_dir)
    _, R = read_dataguide_sheet(d / "DailyReturn.xlsx")
    s = {k: read_dataguide_sheet(d / f"{k}.xlsx")[1].iloc[:, 0] for k in ("KospiReturn", "smb", "hml", "cd")}
    # 표준 파일이 어떤 무위험수익률로 만들어졌는지 확인: 손계산은 ivol 폴더의 cd.xlsx(CD 91일물)로 한다
    meta_p = Path(external_dir) / "ivol_monthly.meta.json"
    if meta_p.exists():
        import json
        rf_file = json.loads(meta_p.read_text()).get("rf_file", "cd.xlsx")
        if rf_file != "cd.xlsx":
            raise ValueError(f"ivol_monthly.csv 가 {rf_file} 로 만들어졌습니다. 손계산 기준(cd.xlsx)과 다릅니다.")
    V = pd.read_pickle(Path(cache_dir) / "CumulativeVolume.pkl").reindex(index=R.index, columns=R.columns)
    cand = feat[(feat["period"] == "train") & feat["target"].notna() & feat[BASE_PREFIX + "IVOL"].notna()]
    rows = cand.iloc[np.random.default_rng(seed).choice(len(cand), size=min(n, len(cand)), replace=False)]
    out = []
    for _, r in rows.iterrows():
        m = pd.Period(r[DATE]) - 1
        sel = R.index.to_period("M") == m
        A = "A" + r[ASSET]
        rf = s["cd"][sel] / 100 / 252
        y = R.loc[sel, A] / 100 - rf
        X = pd.DataFrame({"c": 1.0, "m": s["KospiReturn"][sel] / 100 - rf, "s": s["smb"][sel] / 100,
                          "h": s["hml"][sel] / 100})
        ok = y.notna() & X.notna().all(axis=1) & (V.loc[sel, A] > 0)
        exp = np.nan
        if ok.sum() >= 15:
            Xv, yv = X[ok].to_numpy(), y[ok].to_numpy()
            b = np.linalg.solve(Xv.T @ Xv, Xv.T @ yv)
            e = yv - Xv @ b
            exp = float(np.sqrt(((e - e.mean()) ** 2).sum() / (len(e) - 1)))
        got = r[BASE_PREFIX + "IVOL"]
        out.append({"date": r[DATE], "asset_id": r[ASSET], "factor": "IVOL", "expected": exp, "pipeline": got,
                    "match": bool(np.isclose(exp, got, rtol=1e-8, atol=1e-12) or (np.isnan(exp) and np.isnan(got)))})
    return pd.DataFrame(out)


def run_audit(raw_dir="data/raw", external_dir="data/external/standard", cache_dir="data/external/cache",
              cut_months=("2005-06", "2012-03", "2018-12"), n_hand=40, out_root="outputs",
              ivol_dir: str | None = None) -> dict:
    panel = load_data(raw_dir)
    ext = load_external(external_dir, verbose=False) if Path(external_dir).exists() else ExternalData()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        feat, info = build_feature_table(panel, ext, verbose=False)
    factors = info.computed
    rep = {"factors": factors, "skipped": info.skipped}

    # 1. test 격리
    iso = {"feature_max_date": feat[DATE].max(), "has_test_rows": bool((feat["period"] == "test").any())}
    if ext.daily is not None:
        iso["daily_max_date"] = str(pd.to_datetime(ext.daily["date"]).max().date())
    if ext.fundamentals is not None:
        iso["fund_max_available"] = str(pd.to_datetime(ext.fundamentals["available_at"]).max().date())
    if "beta_monthly" in ext.extra:
        iso["beta_max_month"] = str(ext.extra["beta_monthly"]["date"].max())
    if ext.macro is not None:
        iso["macro_max_month"] = str(ext.macro["date"].max())
    if "ivol_monthly" in ext.extra:
        iso["ivol_max_month"] = str(ext.extra["ivol_monthly"]["date"].max())
    iso["ok"] = (not iso["has_test_rows"]) and all(
        str(v)[:7] < TEST_START for k, v in iso.items() if k.endswith(("date", "available", "month")))
    rep["test_isolation"] = iso

    # 2. 실데이터 누수 검사
    rep["leak"] = {T: leak_check(panel, ext, T, factors) for T in cut_months}
    rep["leak_ok"] = all(v["unchanged_up_to_T"] for r in rep["leak"].values() for v in r.values())

    # 3. 손계산 대조
    hc = hand_check(feat, raw_dir, cache_dir, n=n_hand)
    mc_raw = pd.concat([pd.read_csv(Path(raw_dir) / f"{p}__raw_month_end_market_cap.csv", dtype={"month": str})
                        .set_index("month") for p in ("warmup_2000", "train_2001_2021")])
    hc = pd.concat([hc, hand_check_fundamentals(feat, mc_raw, cache_dir, n=n_hand)], ignore_index=True)
    if ext.macro is not None and any(f in factors for f in ("IR_EXP", "FX_EXP", "OIL_EXP")):
        hc = pd.concat([hc, hand_check_macro(feat, panel, ext.macro, n=n_hand)], ignore_index=True)
    if ivol_dir and "IVOL" in factors:
        hc = pd.concat([hc, hand_check_ivol(feat, ivol_dir, cache_dir, n=n_hand, external_dir=external_dir)], ignore_index=True)
    rep["hand_check"] = {"n_checks": int(len(hc)), "n_mismatch": int((~hc["match"]).sum()),
                         "by_factor": hc.groupby("factor")["match"].agg(["count", "sum"]).to_dict("index")}

    # 4. 커버리지
    cov = coverage_report(feat, factors)
    rep["coverage"] = cov["overall"]["coverage"].round(4).to_dict()
    rep["coverage_min_year"] = cov["by_year"].min().round(4).to_dict()

    out = Path(out_root) / f"audit_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    hc.to_csv(out / "hand_check.csv", index=False)
    cov["by_year"].to_csv(out / "coverage_by_year.csv")
    (out / "audit_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2, default=str))
    print(f"[audit] test 격리 {'OK' if iso['ok'] else 'FAIL'} | 누수 {'OK' if rep['leak_ok'] else 'FAIL'} | "
          f"손계산 {rep['hand_check']['n_checks'] - rep['hand_check']['n_mismatch']}/{rep['hand_check']['n_checks']} 일치"
          f" -> {out}")
    return rep


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--external", default="data/external/standard")
    ap.add_argument("--cache", default="data/external/cache")
    ap.add_argument("--n-hand", type=int, default=40)
    ap.add_argument("--ivol-dir", default=None, help="IVOL 원본 엑셀 폴더(있으면 IVOL 손계산 포함)")
    a = ap.parse_args()
    run_audit(a.raw, a.external, a.cache, n_hand=a.n_hand, ivol_dir=a.ivol_dir)
