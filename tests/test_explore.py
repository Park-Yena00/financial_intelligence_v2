import numpy as np
import pandas as pd

from src.explore import market_states, tercile_sign


def _panel(seed=0, n_months=30, n=40):
    rng = np.random.default_rng(seed)
    dates = pd.period_range("2015-01", periods=n_months, freq="M").astype(str)
    df = pd.DataFrame([(d, i) for d in dates for i in range(n)], columns=["date", "asset_id"])
    df["f_raw_REV"] = rng.normal(0, 0.1, len(df))
    df["f_rank_SIZE"] = rng.uniform(-0.5, 0.5, len(df))
    return df


def test_market_states_use_no_future():
    df = _panel()
    a = market_states(df)
    df2 = df.copy()
    df2.loc[df2["date"] > "2016-06", "f_raw_REV"] = 9.0          # 미래 값 변경
    b = market_states(df2)
    cut = a.index <= "2016-06"
    pd.testing.assert_frame_equal(a[cut], b[cut])


def test_tercile_sign_values():
    df = _panel(n_months=1, n=30)
    t = tercile_sign(df, "SIZE")
    assert set(t.unique()) <= {-1.0, 0.0, 1.0} and (t == 1).sum() == 10 and (t == -1).sum() == 10
