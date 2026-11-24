"""R-CHECK A5: 순위·3분위·시장 국면이 같은 달(국면은 과거 달)만 쓰는지."""
import numpy as np
import pandas as pd

from src.explore import market_states, tercile_sign
from src.preprocess import rank_by_month
from src.screening import RANK


def _panel(n_months=30, n_assets=40, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.period_range("2015-01", periods=n_months, freq="M").astype(str)
    df = pd.DataFrame([(d, f"A{i:03d}") for d in dates for i in range(n_assets)], columns=["date", "asset_id"])
    df["f_raw_REV"] = rng.normal(0, 0.1, len(df))
    df[RANK + "X"] = rank_by_month(pd.Series(rng.normal(size=len(df))), df["date"])
    return df


def test_rank_and_tercile_same_month_only():
    df = _panel()
    one = df[df["date"] == "2016-03"].copy()
    full_rank = rank_by_month(df["f_raw_REV"], df["date"])
    one_rank = rank_by_month(one["f_raw_REV"], one["date"])
    assert np.allclose(full_rank.loc[one.index], one_rank)
    full_t = tercile_sign(df, "X")
    one_t = tercile_sign(one, "X")
    assert (full_t.loc[one.index] == one_t).all()


def test_market_states_ignore_future_months():
    df = _panel()
    cut = "2016-06"
    past = df[df["date"] <= cut]
    fake = df[df["date"] > cut].copy()
    fake["f_raw_REV"] = np.random.default_rng(9).normal(0, 0.3, len(fake))
    a = market_states(df).loc[:cut]
    b = market_states(pd.concat([past, fake])).loc[:cut]
    c = market_states(past)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(a, c)
