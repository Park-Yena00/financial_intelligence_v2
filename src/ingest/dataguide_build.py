"""DataGuide 실제 추출본(2026-11 경영학우 수집본) -> 표준 형식.

원본 레이아웃 (모든 파일 공통, 확인 완료)
  1~8행  : Refresh / 달력기준 / 코드 포트폴리오 / 아이템 포트폴리오 / 출력주기 / 비영업일 / 주말포함 / 기간
  9행    : '코드'        A005930 ...  (A + 6자리)
  10행   : '코드명'
  11행   : '유형'        (예: NFS-IFRS(M) 주재무제표, NFS-IFRS(C) 연결, FSP-IFRS(M))
  12행   : '아이템코드'
  13행   : '아이템명'
  14행   : '집계주기'    (일간 / 3=분기 단독 / 결산=연간)
  15행~  : 첫 열 날짜, 이후 종목별 값
여러 시트가 있으면 '코드' 열 수가 가장 많은 시트(전 종목)를 쓴다.

파일 -> 용도
  ClosingPrice(=DailyEnd) 일별 종가(원, 수정 전) / UpperLimit·LowerLimit 일별 상·하한가(원, 거래정지일 0)
  CumulativeVolume 일별 거래량(주) / SharesOutstanding 일별 상장주식수(보통주)
  MarketCap 월말 시가총액(백만원) / CAPMBeta 월말 52주 로그베타(DataGuide 산출)
  NI 당기순이익(지배, 천원, 분기 단독, 달력월 -> 그 월이 속한 분기 값)
  EquityAll 자본총계(지배, 천원, 주재무제표 M000903003, 집계주기 3=분기 말 잔액, 달력월 -> 그 월이 속한 분기 말 값)
           2026-11-11 재추출본. 있으면 우선 사용한다.
  Equity   자본총계(지배, 천원, 연결 6000903003, 결산=연간). EquityAll이 없을 때만 사용(11/10 이전 결과 재현용).
           연결재무제표가 없는 기업은 비어 있어 B/M 69%, ROE 62%만 계산됐다.
  AvailableAtN / AvailableAtE  위 값의 발표일(YYYYMMDD, 달력월 -> 그 월이 속한 분기의 발표일)

일별 수정 수익률 (Beta 등 일별 계산용, 교수님 월별 target 과는 별개)
  거래소 기준가 = (상한가 + 하한가) / 2 로 복원하여, 기준가가 직전 종가와 3% 넘게 다른 날
  (액면분할·병합·무상증자·유상증자 권리락 등)에는 수익률을 종가/기준가 - 1 로 계산한다.
  현금배당은 반영하지 않는 '가격' 수익률이다.
"""
from __future__ import annotations

import datetime as dt
import os

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ("코드", "코드명", "유형", "아이템코드", "아이템명", "집계주기")
EVENT_THRESHOLD = 0.03          # 기준가/직전종가 괴리가 이보다 크면 권리·분할 이벤트로 본다


# ---------------------------------------------------------------------------
# 1. 원본 읽기
# ---------------------------------------------------------------------------
def data_end() -> pd.Timestamp:
    """원자료 읽기 중단 시점(이 날짜 이상 행은 읽지 않음). 기본 2022-01-01 = Test 이전.
    Test 실행(S10)에서만 TEAM08_DATA_END=2026-01-01 로 연다."""
    return pd.Timestamp(os.environ.get("TEAM08_DATA_END", "2022-01-01"))


def read_dataguide_sheet(path: str | Path, sheet: str | None = None, numeric: bool = True) -> tuple[dict, pd.DataFrame]:
    """DataGuide 엑셀 1개 -> (메타, wide DataFrame[index=날짜, columns='A'+6자리]).

    numeric=False: 값 변환 없이 원값 유지(ISIN·상장폐지일 같은 식별자 파일용).
    """
    import openpyxl

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        if sheet is None:                      # 종목 수가 가장 많은 시트
            best, best_n = None, -1
            for ws in wb.worksheets:
                for r in ws.iter_rows(min_row=1, max_row=12, values_only=True):
                    if r and r[0] == "코드":
                        n = sum(v is not None for v in r[1:])
                        if n > best_n:
                            best, best_n = ws, n
                        break
            ws = best if best is not None else wb.worksheets[0]
        else:
            ws = wb[sheet]
        meta, body = {}, []
        stop = data_end()
        for r in ws.iter_rows(values_only=True):
            if not body and isinstance(r[0], str):
                meta[r[0]] = r[1:]
                continue
            if r[0] is None:
                continue
            if isinstance(r[0], (dt.datetime, dt.date)) and pd.Timestamp(r[0]) >= stop:
                break                          # 자료 끝(TEAM08_DATA_END) 이후 행은 읽지 않음
            body.append(r)
    finally:
        wb.close()
    if "코드" not in meta:
        raise ValueError(f"{path}: '코드' 행을 찾지 못했습니다 (DataGuide 레이아웃이 아님).")
    codes = [str(c).strip() for c in meta["코드"]]
    keep = [i for i, c in enumerate(codes) if c and c != "None"]
    codes = [codes[i] for i in keep]
    if len(set(codes)) != len(codes):
        raise ValueError(f"{path}: 같은 코드 열이 중복됩니다 (집계주기만 다른 열이 섞인 시트일 수 있음).")
    idx = pd.to_datetime([b[0] for b in body])
    vals = pd.DataFrame([[b[1 + i] for i in keep] for b in body], index=idx, columns=codes)
    if numeric:
        vals = vals.apply(pd.to_numeric, errors="coerce")
    meta = {k: [v for i, v in enumerate(meta[k]) if i in keep] if k in LABELS else meta[k] for k in meta}
    meta["sheet"] = ws.title
    return meta, vals


def strip_code(cols) -> list[str]:
    return [c[1:] if c.startswith("A") and len(c) == 7 else c for c in cols]


# ---------------------------------------------------------------------------
# 2. 일별: 수정 수익률(proxy), 상·하한가 도달
# ---------------------------------------------------------------------------
def exchange_base_price(upper: pd.DataFrame, lower: pd.DataFrame) -> pd.DataFrame:
    """상·하한가의 중간값 = 거래소 기준가 근사 (거래정지일의 0은 결측 처리)."""
    return (upper.where(upper > 0) + lower.where(lower > 0)) / 2


def adjusted_daily_return(close: pd.DataFrame, upper: pd.DataFrame, lower: pd.DataFrame,
                          threshold: float = EVENT_THRESHOLD, shares: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """일별 수정 수익률과 이벤트(기준가 조정일) 표시.

    r_d = 종가_d / 기준_d - 1, 기준_d = 직전 유효 종가 (이벤트일에는 거래소 기준가).
    """
    prev = close.ffill().shift(1)
    base = exchange_base_price(upper, lower)
    # 기준가가 직전 종가와 다르고, 그날 종가가 상·하한가 범위 안에 있을 때만 기준가를 믿는다
    in_band = (close <= upper.where(upper > 0)) & (close >= lower.where(lower > 0))
    event = ((base / prev - 1).abs() > threshold) & base.notna() & in_band
    ref = prev.where(~event, base)
    if shares is not None:
        # 감자·병합 후 재상장일처럼 상·하한가가 갱신되지 않은 날: 주식수 변화 비율로 보정
        k = (shares / shares.ffill().shift(1)).where(lambda x: x > 0)
        raw = (close / prev).where(lambda x: x > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            lk, lr = np.log(k), np.log(raw)
            split_like = (~event) & (lk.abs() > 0.05) & ((lr + lk).abs() < lr.abs() - 0.5 * lk.abs())
        ref = ref.where(~split_like, prev / k)
        event = event | split_like.fillna(False)
    r = close / ref - 1
    return r.where(close.notna()), event


def limit_hits(close, upper, lower):
    """종가 == 그날 상한가(하한가). 

    '>=' 로 판정하면 안 된다: 감자·병합 후 재상장일처럼 가격제한이 없거나 상·하한가가 갱신되지 않은 날은
    종가가 표시된 상한가를 넘어서도 상한가 도달이 아니다. 상·하한가 0(거래정지)도 판정하지 않는다.
    """
    up = (close == upper.where(upper > 0)) & close.notna()
    down = (close == lower.where(lower > 0)) & close.notna()
    return up, down


# ---------------------------------------------------------------------------
# 3. 월별 패널 (교수님 파일 형식으로 저장 -> load_data() 그대로 사용)
# ---------------------------------------------------------------------------
def monthly_panel(close, ret_d, shares, mcap_m) -> dict[str, pd.DataFrame]:
    month = close.index.to_period("M")
    last_rows = pd.Series(close.index, index=close.index).groupby(month).max()
    price_m = close.loc[last_rows.values]
    shares_m = shares.loc[last_rows.values]
    gross = (1 + ret_d).groupby(month).prod(min_count=1)
    # 월말 종가가 있고 직전 월말 종가도 있어야 월 수익률 정의
    has_prev = price_m.shift(1).notna().values
    ret_m = gross.where(price_m.notna().values & has_prev) - 1
    out_idx = [str(p) for p in last_rows.index]
    mc = mcap_m.copy()
    mc.index = mc.index.to_period("M").astype(str)
    frames = {
        "adjusted_monthly_return": ret_m.set_axis(out_idx),
        "raw_month_end_price": price_m.set_axis(out_idx),
        "raw_month_end_shares_outstanding": shares_m.set_axis(out_idx),
        "raw_month_end_market_cap": (mc * 1e6).reindex(out_idx),       # 백만원 -> 원
    }
    return {k: v.set_axis(strip_code(v.columns), axis=1).rename_axis("month") for k, v in frames.items()}


def write_professor_format(frames: dict, out_dir: str | Path, include_test: bool = False) -> Path:
    """교수님 파일 형식으로 저장 (대조용). Test 구간은 기본적으로 쓰지 않는다."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    spans = {"warmup_2000": ("2000-01", "2000-12"), "train_2001_2021": ("2001-01", "2021-12")}
    if include_test:
        spans["test_2022_2025"] = ("2022-01", "2025-12")
    for prefix, (s, e) in spans.items():
        for var, wide in frames.items():
            wide.loc[s:e].reset_index().to_csv(out / f"{prefix}__{var}.csv", index=False, encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# 4. 재무 (NI 분기 단독, Equity 연간) + 발표일
# ---------------------------------------------------------------------------
def _yyyymmdd(x: pd.DataFrame) -> pd.DataFrame:
    s = x.stack().dropna()
    d = pd.to_datetime(s.astype("int64").astype(str), format="%Y%m%d", errors="coerce")
    return d.unstack()


def _runs(values: pd.Series, avail: pd.Series | None, length: int, chunk_from: str = "end") -> pd.Series:
    """한 종목의 월별 값 -> 회계기간 번호. 값(또는 발표일)이 바뀌는 곳에서 새 기간이 시작한다.

    DataGuide '달력기준' 월별 출력은 그 달이 속한 회계기간 값을 반복해서 보여 준다.
    결산월이 12월이 아닌 기업(3월·6월 결산 등)은 달력 분기·연도와 기간이 어긋나므로,
    달력으로 자르지 않고 '값이 바뀌는 지점'으로 기간을 나눈다. 같은 값이 length 개월보다 길게
    이어지면(연속 기간 값이 우연히 같은 경우) 끝에서부터 length 개월씩 자른다.
    """
    key = values.astype("float64").fillna(np.inf).astype(str)
    if avail is not None:
        key = key + "|" + avail.astype("float64").fillna(-1).astype(str)
    run = (key != key.shift()).cumsum()
    # chunk_from="start": 긴 동일값 구간을 앞에서부터 자른다(이후 달 값에 영향받지 않음, 2026-12-01 배당 팩터부터).
    # 기본 "end"는 기존 팩터 재현용으로 유지(구간 끝이 미래 값에 따라 달라질 수 있음 — 발표일 결측 구간에서만).
    pos = run.groupby(run).cumcount(ascending=(chunk_from == "start"))
    return run.astype(str) + "_" + (pos // length).astype(str)


def _quarter_frame(values: pd.DataFrame, avail: pd.DataFrame, item: str, scale: float,
                   annual: bool, fy_end_month: dict | None = None, chunk_from: str = "end") -> tuple[pd.DataFrame, dict]:
    """달력월 행 -> (종목, 회계기간) 레코드. 기간은 값·발표일이 바뀌는 지점으로 나눈다(_runs).

    period_end = 기간 마지막 달의 말일, available_at = 그 달 행의 발표일.
    분기 레코드의 회계분기 번호는 종목별 결산월(fy_end_month, 연간 자료에서 추정)로 매긴다.
    """
    length = 12 if annual else 3
    a = avail.reindex(index=values.index, columns=values.columns)
    a_num = a.apply(pd.to_numeric, errors="coerce")
    rows, irregular = [], 0
    month_end = values.index.to_period("M").to_timestamp(how="end").normalize()
    for code in values.columns:
        v = values[code]
        if v.notna().sum() == 0:
            continue
        av = a_num[code]
        # 연간 값(자본)은 발표일 자료가 분기별이라 발표일로 나누면 안 된다 -> 값만으로 기간을 나누고,
        # 발표일은 기간 마지막 달(결산월) 행의 값(= 사업보고서 발표일)을 쓴다.
        seg = _runs(v, None if annual else av, length, chunk_from)
        df = pd.DataFrame({"value": v.values, "avail": av.values, "seg": seg.values, "pe": month_end})
        last = df.groupby("seg", sort=False).tail(1)
        size = df.groupby("seg", sort=False).size().reindex(last["seg"]).values
        last = last.assign(n_months=size)
        last = last[last["value"].notna()]
        last["code"] = code
        rows.append(last)
    rec = pd.concat(rows, ignore_index=True)
    # 데이터 시작(2000-01)·끝에서 잘린 기간은 period_end 가 틀릴 수 있다 -> 기간 길이가 맞는 것만 사용
    first_month = values.index.min().to_period("M")
    starts_at_data_begin = (rec["pe"].dt.to_period("M") - first_month).apply(lambda x: x.n) + 1 == rec["n_months"]
    truncated = (rec["n_months"] < length) & starts_at_data_begin
    rec = rec[~truncated]
    pe_month = rec["pe"].dt.month
    if annual:
        rec["fiscal_quarter"] = 4
        rec["fiscal_year"] = rec["pe"].dt.year
    else:
        # 결산월을 모르는 종목(연간 자본 자료 없음): 분기 말 달의 위상(월 % 3)으로 추정해 분기 번호가 연속되게 한다
        phase = rec.groupby("code")["pe"].agg(lambda x: int((x.dt.month % 3).mode().iloc[0]))
        guess = phase.map({0: 12, 1: 10, 2: 11})
        fy_end = rec["code"].map(fy_end_month or {}).fillna(rec["code"].map(guess)).fillna(12).astype(int)
        k = (pe_month - fy_end) % 12
        irregular = int((k % 3 != 0).sum())
        rec = rec[k % 3 == 0]
        k = k[k % 3 == 0]
        rec["fiscal_quarter"] = np.where(k == 0, 4, k // 3)
        # 회계연도 = 그 분기가 속한 결산월의 연도
        months_to_fy_end = (12 - k) % 12
        rec["fiscal_year"] = (rec["pe"].dt.year * 12 + rec["pe"].dt.month - 1 + months_to_fy_end) // 12
    d = pd.to_datetime(rec["avail"].dropna().astype("int64").astype(str), format="%Y%m%d", errors="coerce")
    rec["available_at"] = d.reindex(rec.index).dt.strftime("%Y-%m-%d")
    rec["period_end"] = rec["pe"].dt.strftime("%Y-%m-%d")
    rec["asset_id"] = strip_code(rec["code"].tolist())
    rec["item"] = item
    rec["value"] = rec["value"] * scale
    rec["is_cumulative"] = annual          # 연간 값은 그 자체로 누적(=연간), 분기 NI는 단독
    rec["basis"] = "consolidated"
    rec["source"] = f"dataguide:{item}"
    stats = {"records": int(len(rec)), "irregular_period_end": irregular,
             "truncated_at_data_start": int(truncated.sum()),
             "available_missing": float(rec["available_at"].isna().mean())}
    cols = ["asset_id", "fiscal_year", "fiscal_quarter", "period_end", "item", "value",
            "is_cumulative", "basis", "available_at", "source"]
    return rec[cols].reset_index(drop=True), stats


def fiscal_year_end_months(equity: pd.DataFrame) -> dict:
    """연간 자본 값이 바뀌기 직전 달 = 결산월. 종목별 최빈값."""
    out = {}
    for code in equity.columns:
        v = equity[code].dropna()
        if len(v) < 13:
            continue
        chg = v.index[1:][v.values[1:] != v.values[:-1]]
        if len(chg) == 0:
            continue
        months = pd.Series([(d - pd.offsets.MonthEnd(1)).month for d in chg])
        out[code] = int(months.mode().iloc[0])
    return out


FY_CUT = pd.Timestamp("2022-01-01")


def fiscal_year_end_from_lag(values: pd.DataFrame, avail: pd.DataFrame, min_margin_days: float = 10.0) -> dict:
    """분기 자료의 '회계기간 말 -> 발표일' 간격으로 결산월을 추정한다.

    법정 제출 기한이 사업보고서(연간) 90일, 분기·반기보고서 45일이므로, 종목별로 분기 말 달(월)마다
    간격 중앙값을 구해 가장 긴 달을 결산월로 본다. 1위와 2위 차이가 min_margin_days 미만이면 추정하지 않는다
    (호출 측에서 12월로 간주). 결산월을 바꾼 기업(예: 2013년 3월 -> 12월)은 기간 전체의 대표값 하나만 나온다.
    """
    # 결산월 추정은 학습 구간 자료(2021-12 이하)로만 고정한다(S4, 2026-12-06). Test 기간 발표 간격이 과거 값에
    # 영향을 주지 않게 하기 위함. 2022 이후 신규 종목은 추정값이 없어 호출 측 기본(12월)을 쓴다.
    values, avail = values[values.index < FY_CUT], avail[avail.index < FY_CUT]
    rec, _ = _quarter_frame(values, avail, "_fy", 1.0, annual=False)
    back = dict(zip(strip_code(list(values.columns)), values.columns))     # asset_id -> 원래 열 이름
    rec["asset_id"] = rec["asset_id"].map(back)
    pe = pd.to_datetime(rec["period_end"])
    lag = (pd.to_datetime(rec["available_at"]) - pe).dt.days
    d = pd.DataFrame({"code": rec["asset_id"], "m": pe.dt.month, "lag": lag})
    d = d[(d["lag"] > 0) & (d["lag"] < 200)]
    med = d.groupby(["code", "m"])["lag"].median().unstack()
    out = {}
    for code, r in med.iterrows():
        r = r.dropna().sort_values(ascending=False)
        if len(r) >= 2 and r.iloc[0] - r.iloc[1] >= min_margin_days:
            out[code] = int(r.index[0])
    return out


def fundamentals_standard(ni, avail_n, equity, avail_e, equity_annual: bool = True) -> tuple[pd.DataFrame, dict]:
    """equity_annual=True: 결산 자본(Equity, 연결). False: 분기 자본(EquityAll, 주재무제표)."""
    if equity_annual:
        fy = fiscal_year_end_months(equity)
        fy_source = "equity_value_change"
    else:
        fy = fiscal_year_end_from_lag(equity, avail_e)
        fy_source = "report_lag(AvailableAtE)"
    n, sn = _quarter_frame(ni, avail_n, "ni_parent", 1e3, annual=False, fy_end_month=fy)
    e, se = _quarter_frame(equity, avail_e, "equity_parent", 1e3, annual=equity_annual, fy_end_month=fy)
    e["is_cumulative"] = True            # 잔액(stock)이라 누적 여부와 무관. 연간·분기 모두 그 시점 값
    basis = "consolidated" if equity_annual else "primary"
    n["basis"] = "primary"               # NI는 주재무제표(M000908004)
    e["basis"] = basis
    stats = {"ni_parent": sn, "equity_parent": se, "equity_periodicity": "annual" if equity_annual else "quarterly",
             "fiscal_year_end_source": fy_source,
             "fiscal_year_end_month_counts": pd.Series(fy).value_counts().sort_index().to_dict()}
    return pd.concat([n, e], ignore_index=True), stats


# ---------------------------------------------------------------------------
# 5. 전체 빌드
# ---------------------------------------------------------------------------
FILES = {"close": "ClosingPrice", "upper": "UpperLimit", "lower": "LowerLimit", "volume": "CumulativeVolume",
         "shares": "SharesOutstanding", "mcap": "MarketCap", "beta": "CAPMBeta", "ni": "NI",
         "equity": ("EquityAll", "Equity"), "avail_n": "AvailableAtN", "avail_e": "AvailableAtE"}
# 값이 튜플이면 앞쪽 파일을 우선 사용한다 (EquityAll = 주재무제표 분기 자본, 2026-11-11 재추출본)


def load_all(src_dirs, cache_dir: str | Path | None = None, verbose: bool = True) -> dict[str, pd.DataFrame]:
    """원본 엑셀들을 읽는다 (cache_dir 가 있으면 pickle 캐시 사용)."""
    cache = Path(cache_dir) if cache_dir else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    out, hashes, metas = {}, {}, {}
    for key, stems in FILES.items():
        stems = stems if isinstance(stems, tuple) else (stems,)
        path = next((Path(d) / f"{st}.xlsx" for st in stems for d in src_dirs if (Path(d) / f"{st}.xlsx").exists()), None)
        if path is None:
            raise FileNotFoundError(f"{' 또는 '.join(s + '.xlsx' for s in stems)} 를 {src_dirs} 에서 찾지 못했습니다.")
        stem = path.stem
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hashes[stem] = digest
        cp = cache / f"{stem}.pkl" if cache else None
        hp = cache / f"{stem}.sha256" if cache else None
        mp = cache / f"{stem}.meta.json" if cache else None
        # 캐시는 원본 해시가 같을 때만 쓴다 (원본을 새로 받았는데 옛 캐시를 읽는 사고 방지)
        if cp is not None and cp.exists() and hp.exists() and mp.exists() and hp.read_text().strip() == digest:
            out[key] = pd.read_pickle(cp)
            metas[key] = json.loads(mp.read_text())
            continue
        meta, v = read_dataguide_sheet(path)
        m = {"file": path.name, "아이템코드": str(meta["아이템코드"][0]), "아이템명": str(meta["아이템명"][0]),
             "집계주기": sorted({str(x) for x in meta["집계주기"]}), "유형": sorted({str(x) for x in meta.get("유형", [])})}
        if verbose:
            print(f"[dataguide] {stem}: {v.shape}, 시트 {meta['sheet']}, 아이템 {m['아이템명']}, 집계주기 {m['집계주기']}")
        if cp is not None:
            v.to_pickle(cp)
            hp.write_text(digest)
            mp.write_text(json.dumps(m, ensure_ascii=False))
        out[key] = v
        metas[key] = m
    codes = out["close"].columns
    for k, v in out.items():
        if not v.columns.equals(codes):
            extra = sorted(set(v.columns) - set(codes))
            if extra:
                warnings.warn(f"{FILES[k]}: 종가 파일에 없는 코드 {len(extra)}개는 버립니다 (예: {extra[:5]})")
            out[k] = v.reindex(columns=codes)
    out["_source_sha256"] = hashes
    out["_meta"] = metas
    return out


def build(src_dirs, out_root: str | Path = "data", cache_dir: str | Path | None = "data/external/cache",
          verbose: bool = True) -> dict:
    """원본 -> data/external/standard/*.csv (+ 교수님 자료 대조용 월별 패널 data/external/dataguide_monthly/)."""
    from src.ingest.standard import save_standard

    d = load_all(src_dirs, cache_dir, verbose)
    source_hashes = d.pop("_source_sha256")
    metas = d.pop("_meta")
    out_root = Path(out_root)
    ret_d, event = adjusted_daily_return(d["close"], d["upper"], d["lower"], shares=d["shares"])
    up, down = limit_hits(d["close"], d["upper"], d["lower"])
    report = {"source_sha256": source_hashes, "source_items": metas,
              "n_assets": int(d["close"].shape[1]), "n_days": int(d["close"].shape[0]),
              "event_days": int(event.sum().sum())}

    frames = monthly_panel(d["close"], ret_d, d["shares"], d["mcap"])
    write_professor_format(frames, out_root / "external" / "dataguide_monthly")   # 대조용 (target 아님)

    # 일별 표준 형식 (종가가 있는 날만)
    mask = d["close"].notna()
    long = pd.DataFrame({
        "ret": ret_d.where(mask).stack(future_stack=True),
        "volume": d["volume"].where(mask).stack(future_stack=True),
        "shares": d["shares"].where(mask).stack(future_stack=True),
        "upper_hit": up.where(mask).stack(future_stack=True),
        "lower_hit": down.where(mask).stack(future_stack=True),
    })
    long = long[mask.stack(future_stack=True).values].reset_index()
    long.columns = ["date", "code", "ret", "volume", "shares", "upper_hit", "lower_hit"]
    long["asset_id"] = strip_code(long["code"].tolist())
    long["date"] = long["date"].dt.strftime("%Y-%m-%d")
    std = out_root / "external" / "standard"
    save_standard(long[["date", "asset_id", "ret", "volume", "shares", "upper_hit", "lower_hit"]], "daily", std)

    eq_cycle = metas["equity"]["집계주기"]
    if eq_cycle == ["결산"]:
        equity_annual = True
    elif eq_cycle == ["3"]:
        equity_annual = False
    else:
        raise ValueError(f"자본 파일 집계주기를 해석할 수 없습니다: {eq_cycle} (결산 또는 3=분기만 지원)")
    fund, fstats = fundamentals_standard(d["ni"], d["avail_n"], d["equity"], d["avail_e"], equity_annual=equity_annual)
    save_standard(fund, "fundamentals", std)

    beta = d["beta"].copy()
    beta.index = beta.index.to_period("M").astype(str)
    bl = beta.stack().dropna().rename("beta").reset_index()
    bl.columns = ["date", "code", "beta"]
    bl["asset_id"] = strip_code(bl["code"].tolist())
    save_standard(bl[["date", "asset_id", "beta"]], "beta_monthly", std)

    report.update({"daily_rows": len(long), "fundamentals": fstats, "beta_rows": len(bl)})
    (std / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    if verbose:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="DataGuide 원본 -> 표준 형식 + proxy 월별 패널")
    ap.add_argument("src", nargs="+", help="원본 엑셀 폴더들")
    ap.add_argument("--out", default="data")
    ap.add_argument("--cache", default="data/external/cache")
    a = ap.parse_args()
    build(a.src, a.out, a.cache)
