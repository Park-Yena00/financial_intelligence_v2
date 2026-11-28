import numpy as np
import pandas as pd

from src.factors.newf import (NEWF_COLS, _max_runs, build_newf_monthly, month_windows,
                              reconstruct_adjusted_close)


def _daily(n_days=140, n_stocks=6, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    cols = [f"A00000{i}" for i in range(n_stocks)]
    r = rng.normal(0, 2, (n_days, n_stocks))
    raw_close = 10000 * np.exp(np.cumsum(r / 100, axis=0))
    f = np.ones_like(raw_close); f[:60, 0] = 0.5          # 종목 0: 61번째 날 이후 2:1 분할이 있었던 것처럼(과거 가격 조정)
    raw_close[:60, 0] *= 2                                 # 분할 전 수정 전 가격은 두 배
    ret_pct = pd.DataFrame(r, index=dates, columns=cols)
    hi = raw_close * (1 + np.abs(rng.normal(0, 0.01, raw_close.shape)))
    lo = raw_close * (1 - np.abs(rng.normal(0, 0.01, raw_close.shape)))
    hit = rng.random(raw_close.shape) < 0.3                # 종가 = 고가인 날
    hi = np.where(hit, raw_close, hi)
    op = raw_close * (1 + rng.normal(0, 0.005, raw_close.shape))
    D = lambda x: pd.DataFrame(np.round(x), index=dates, columns=cols)
    return dict(dates=dates, cols=cols, ret_pct=ret_pct, close_raw=D(raw_close), high_adj=D(hi * f),
                low_adj=D(lo * f), open_adj=D(op * f), f=f, raw_close=raw_close,
                volume=pd.DataFrame(1000.0, index=dates, columns=cols),
                nb=pd.DataFrame(rng.normal(0, 100, (n_days, n_stocks)), index=dates, columns=cols))


def _build(d, **over):
    x = {**d, **over}
    adj, w = reconstruct_adjusted_close(x["close_raw"], x["ret_pct"], x["high_adj"], x["low_adj"])
    months = pd.period_range(x["dates"][0], x["dates"][-1], freq="M")
    mc = pd.DataFrame(1e10, index=months, columns=x["cols"])
    return build_newf_monthly(x["ret_pct"], x["volume"], x["nb"], x["nb"], x["nb"], x["open_adj"], adj, w, mc)


def test_month_window_ends_at_last_trading_day():
    dates = pd.bdate_range("2020-01-01", "2020-04-30")
    w = month_windows(dates, 20)
    for m, pos in w.items():
        assert len(pos) == 20
        assert dates[pos[-1]] == dates[dates.to_period("M") == m].max()


def test_max_runs_simple_and_compound():
    s, c = _max_runs(np.array([0.1, 0.3, -0.2, 0.05]), 2)
    assert np.isclose(s, 0.4) and np.isclose(c, 1.1 * 1.3 - 1)


def test_reconstruct_recovers_adjusted_close():
    d = _daily()
    adj, w = reconstruct_adjusted_close(d["close_raw"], d["ret_pct"], d["high_adj"], d["low_adj"])
    good = (w.to_numpy() <= 0.001)
    true = d["raw_close"] * d["f"]
    rel = np.abs(adj.to_numpy() / true - 1)[good]
    assert good.mean() > 0.7 and np.nanmax(rel) < 1e-3


def test_no_data_after_month_end_used():
    """월 m 값은 m월 말 이후(다음 달 첫날 상한가·급등 포함) 자료를 바꿔도 변하지 않는다."""
    d = _daily()
    base = _build(d)
    m = pd.Period("2020-03", "M")
    after = d["dates"] > d["dates"][d["dates"].to_period("M") == m].max()
    pert = {}
    rng = np.random.default_rng(9)
    for k in ("ret_pct", "close_raw", "high_adj", "low_adj", "open_adj", "volume", "nb"):
        x = d[k].copy()
        x.loc[after] = x.loc[after] * rng.uniform(0.5, 1.5, x.loc[after].shape)
        pert[k] = x
    first_next = np.flatnonzero(after)[0]
    pert["ret_pct"].iloc[first_next] = 30.0                 # 다음 달 첫날 +30%
    new = _build(d, **pert)
    a = base[base["month"] <= str(m)].set_index(["month", "asset_id"])[NEWF_COLS]
    b = new[new["month"] <= str(m)].set_index(["month", "asset_id"])[NEWF_COLS]
    pd.testing.assert_frame_equal(a, b)
    assert not base[base["month"] > str(m)][["MAX1"]].equals(new[new["month"] > str(m)][["MAX1"]])


def test_last_day_limit_up_not_extended():
    """월 마지막 거래일 +30%: MAX2는 그날과 전날의 합까지만, 다음 달 첫날은 더하지 않는다."""
    d = _daily()
    r = d["ret_pct"].copy() * 0 + 0.1
    m = pd.Period("2020-03", "M")
    last = np.flatnonzero(d["dates"].to_period("M") == m)[-1]
    r.iloc[last] = 30.0
    r.iloc[last + 1] = 30.0
    out = _build(d, ret_pct=r)
    row = out[out["month"] == str(m)].iloc[0]
    assert np.isclose(row["MAX1"], 0.30)
    assert np.isclose(row["MAX2_S"], 0.301)


def test_fund_factor_timing_and_values():
    """분기 레코드는 발표일 다음 달 행부터 반영되고, gpa·accruals·cfp가 정의대로 계산된다."""
    from src.factors.newf_fund import build_fund_newf
    months = pd.period_range("2019-01", "2020-12", freq="M").astype(str)
    panel = pd.DataFrame({"date": months, "asset_id": "000001", "raw_mcap": 1e12})
    q_ends = ["2019-03-31", "2019-06-30", "2019-09-30", "2019-12-31", "2020-03-31"]
    avail = ["2019-05-10", "2019-08-10", "2019-11-10", "2020-02-20", "2020-05-15"]
    rows = []
    for i, (pe, av) in enumerate(zip(q_ends, avail)):
        fy, fq = int(pe[:4]), (int(pe[5:7]) // 3)
        for item, v, cum in (("gp", 10.0 + i, False), ("oi", 4.0, False), ("cfo", 3.0, False), ("total_assets", 100.0 + i, True)):
            rows.append({"asset_id": "000001", "fiscal_year": fy, "fiscal_quarter": fq, "period_end": pe, "item": item,
                         "value": v * 1e9, "available_at": av, "is_cumulative": cum, "basis": "primary"})
    out = build_fund_newf(panel, pd.DataFrame(rows))
    out.index = panel["date"]
    # 2019-12 기간(4번째 분기)은 2020-02-20 발표 -> 2020-03 행부터. TTM gp = 10+11+12+13 = 46, 자산 103
    assert np.isnan(out.loc["2020-02", "gpa"])
    assert np.isclose(out.loc["2020-03", "gpa"], 46 / 103)
    # 2020-03 기간은 2020-05-15 발표 -> 2020-06 행부터. TTM gp = 11+12+13+14 = 50, 자산 104
    assert np.isclose(out.loc["2020-05", "gpa"], 46 / 103) and np.isclose(out.loc["2020-06", "gpa"], 50 / 104)
    assert np.isclose(out.loc["2020-06", "accruals"], (16 - 12) / 104)
    assert np.isclose(out.loc["2020-06", "cfp"], 12e9 / 1e12)
