"""NEWF 파생변수 팩터 (2026-11-27, 규칙: docs/PIPELINE.md 'NEWF').

모든 값은 월 m의 마지막 거래일에서 끝나는 창으로 계산하고 예측 월 t = m+1 행에 붙인다.
창 = 시장 거래일 기준 마지막 20거래일(vol_3m 60거래일). 창 밖 날짜는 어떤 계산에도 쓰지 않는다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WIN, WIN_LONG = 20, 60
MIN_VALID, MIN_VALID_LONG = 15, 45
EVENT_TOL = 0.005        # 조정일 탐지: |(1+r_adj)/(C_d/C_{d-1}) − 1| > 0.5%
ROUND_TOL = 3e-4         # 수정가격 원 단위 반올림 여유
F_WIDTH_MAX = 0.001      # 조정계수 범위 폭이 이보다 넓은 날은 장중·오버나잇 계산에서 제외
MAX_NS = (2, 3, 4, 5)


def reconstruct_adjusted_close(close_raw: pd.DataFrame, ret_pct: pd.DataFrame, high_adj: pd.DataFrame,
                               low_adj: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """수정종가 = f × 수정 전 종가. f는 같은 날 [수정저가/종가, 수정고가/종가]의 구간 교집합(그날까지만).

    반환: (수정종가, f 범위 폭). 폭이 F_WIDTH_MAX를 넘는 날은 호출하는 쪽에서 제외한다.
    """
    C = close_raw.where(close_raw > 0).to_numpy(float)
    R = ret_pct.to_numpy(float) / 100.0
    H = high_adj.where(high_adj > 0).to_numpy(float)
    L = low_adj.where(low_adj > 0).to_numpy(float)
    prevC = np.vstack([np.full((1, C.shape[1]), np.nan), C[:-1]])
    k = (1 + R) / (C / prevC)
    event = np.abs(k - 1) > EVENT_TOL
    lo = L / C * (1 - ROUND_TOL)
    hi = H / C * (1 + ROUND_TOL)
    F = np.full(C.shape, np.nan)
    W = np.full(C.shape, np.nan)
    for j in range(C.shape[1]):
        sl, sh = -np.inf, np.inf
        for i in range(C.shape[0]):
            if event[i, j]:
                sl, sh = -np.inf, np.inf
            a, b = lo[i, j], hi[i, j]
            if not (np.isfinite(a) and np.isfinite(b)):
                continue
            nl, nh = max(sl, a), min(sh, b)
            if nl > nh:                       # 탐지되지 않은 조정일: 새 구간
                nl, nh = a, b
            sl, sh = nl, nh
            F[i, j] = np.sqrt(sl * sh)
            W[i, j] = sh / sl - 1
    idx, cols = close_raw.index, close_raw.columns
    return pd.DataFrame(F * C, index=idx, columns=cols), pd.DataFrame(W, index=idx, columns=cols)


def month_windows(dates: pd.DatetimeIndex, n: int) -> dict[pd.Period, np.ndarray]:
    """월 m -> m의 마지막 거래일에서 끝나는 마지막 n거래일의 행 위치. 이력이 n일보다 짧으면 제외."""
    per = dates.to_period("M")
    out = {}
    for m in per.unique():
        last = np.flatnonzero(per == m)[-1]
        if last + 1 >= n:
            out[m] = np.arange(last + 1 - n, last + 1)
    return out


def _max_runs(r: np.ndarray, n: int) -> tuple[float, float]:
    """유효일 순서의 수익률 배열에서 연속 n일 단순 합 / 복리 누적의 최댓값."""
    if r.size < n:
        return np.nan, np.nan
    cs = np.concatenate([[0.0], np.cumsum(r)])
    lg = np.concatenate([[0.0], np.cumsum(np.log1p(r))])
    s = cs[n:] - cs[:-n]
    c = np.expm1(lg[n:] - lg[:-n])
    return float(s.max()), float(c.max())


def build_newf_monthly(ret_pct: pd.DataFrame, volume: pd.DataFrame, net_for: pd.DataFrame, net_inst: pd.DataFrame,
                       net_indiv: pd.DataFrame, open_adj: pd.DataFrame, close_adj: pd.DataFrame,
                       f_width: pd.DataFrame, mcap_m: pd.DataFrame) -> pd.DataFrame:
    """월 m 기준 팩터 (long: month=m, asset_id, 팩터들). 모든 입력은 같은 일별 index·종목 columns.

    mcap_m: index=월(Period), columns=종목, 월말 시가총액(원).
    """
    dates = ret_pct.index
    r = ret_pct.to_numpy(float) / 100.0
    r = np.where(r > -1, r, np.nan)
    valid = np.isfinite(r) & (volume.to_numpy(float) > 0)
    rv = np.where(valid, r, np.nan)
    nb_fi = (net_for.to_numpy(float) + net_inst.to_numpy(float)) * 1e4      # 만원 -> 원
    nb_in = net_indiv.to_numpy(float) * 1e4
    O = open_adj.where(open_adj > 0).to_numpy(float)
    A = close_adj.to_numpy(float)
    okA = (f_width.to_numpy(float) <= F_WIDTH_MAX) & np.isfinite(A)
    intra = np.where(valid & okA & np.isfinite(O), A / O, np.nan)
    prevA = np.vstack([np.full((1, A.shape[1]), np.nan), np.where(okA, A, np.nan)[:-1]])
    over = np.where(valid & okA & np.isfinite(O) & np.isfinite(prevA), O / prevA, np.nan)
    cols = ret_pct.columns
    w20, w60 = month_windows(dates, WIN), month_windows(dates, WIN_LONG)
    rows = []
    for m, pos in w20.items():
        V = valid[pos]
        nval = V.sum(axis=0)
        ok = nval >= MIN_VALID
        mc = mcap_m.reindex(index=[m], columns=cols).to_numpy(float)[0] if m in mcap_m.index else np.full(len(cols), np.nan)
        mc = np.where(mc > 0, mc, np.nan)
        rec = {"month": str(m), "n_valid20": nval}
        with np.errstate(invalid="ignore", divide="ignore"):
            fi = np.nansum(np.where(np.isfinite(nb_fi[pos]), nb_fi[pos], 0.0), axis=0)
            fi_n = np.isfinite(nb_fi[pos]).sum(axis=0)
            ind = np.nansum(np.where(np.isfinite(nb_in[pos]), nb_in[pos], 0.0), axis=0)
            ind_n = np.isfinite(nb_in[pos]).sum(axis=0)
            rec["for_inst_flow_1m"] = np.where(ok & (fi_n > 0), fi / mc, np.nan)
            rec["indiv_flow_1m"] = np.where(ok & (ind_n > 0), ind / mc, np.nan)
            Rw = rv[pos]
            rec["MAX1"] = np.where(ok, np.nanmax(np.where(np.isfinite(Rw), Rw, -np.inf), axis=0), np.nan)
            iw, ow = intra[pos], over[pos]
            ni, no = np.isfinite(iw).sum(axis=0), np.isfinite(ow).sum(axis=0)
            rec["intraday_ret_1m"] = np.where(ok & (ni >= MIN_VALID), np.expm1(np.nansum(np.log(iw), axis=0)), np.nan)
            rec["overnight_ret_1m"] = np.where(ok & (no >= MIN_VALID), np.expm1(np.nansum(np.log(ow), axis=0)), np.nan)
        for n in MAX_NS:
            s_arr, c_arr = np.full(len(cols), np.nan), np.full(len(cols), np.nan)
            for j in np.flatnonzero(ok):
                x = Rw[:, j][np.isfinite(Rw[:, j])]
                s_arr[j], c_arr[j] = _max_runs(x, n)
            rec[f"MAX{n}_S"], rec[f"MAX{n}_C"] = s_arr, c_arr
        if m in w60:
            p60 = w60[m]
            R60 = rv[p60]
            n60 = np.isfinite(R60).sum(axis=0)
            with np.errstate(invalid="ignore"):
                rec["vol_3m"] = np.where(n60 >= MIN_VALID_LONG, np.nanstd(R60, axis=0, ddof=1), np.nan)
        else:
            rec["vol_3m"] = np.full(len(cols), np.nan)
        rows.append(pd.DataFrame({"asset_id": cols, **rec}))
    return pd.concat(rows, ignore_index=True)


NEWF_COLS = ["for_inst_flow_1m", "indiv_flow_1m", "MAX1", *[f"MAX{n}_{k}" for n in MAX_NS for k in "SC"],
             "intraday_ret_1m", "overnight_ret_1m", "vol_3m"]
