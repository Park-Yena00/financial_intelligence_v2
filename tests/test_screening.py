import pandas as pd

from src.screening import bh


def test_bh_step_up():
    p = pd.Series([0.001, 0.02, 0.03, 0.5], index=list("abcd"))
    assert bh(p, 0.10).tolist() == [True, True, True, False]   # 0.03 <= 0.1*3/4
    assert bh(pd.Series([0.2, 0.3]), 0.10).tolist() == [False, False]
