import unittest

import numpy as np
import pandas as pd

from src.config import PipelineConfig
from src.factors.daily import build_beta, build_turnover_max
from src.factors.macro import build_macro_factors
from src.factors.registry import ExternalData
from tests.helpers import make_panel, row


def bdays(start, end):
    return pd.bdate_range(start, end)


class TestTurnoverMax(unittest.TestCase):
    def setUp(self):
        self.p = make_panel({"000020": [0.0] * 4}, start="2015-05", shares={"000020": [1000.0] * 4})

    def run_daily(self, rets, start, end, extra=None):
        days = bdays(start, end)
        d = pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "asset_id": "000020",
                          "ret": rets(len(days)), "volume": 100.0, **(extra or {})})
        f = build_turnover_max(self.p, ExternalData(daily=d), PipelineConfig(min_trading_days=5))
        f["date"], f["asset_id"] = self.p["date"], self.p["asset_id"]
        return f, days

    def test_turnover_attached_to_next_month(self):
        f, days = self.run_daily(lambda n: np.zeros(n), "2015-05-01", "2015-05-31")
        n_may = len(days)
        self.assertTrue(np.isnan(row(f, "000020", "2015-05")["TURNOVER"]))
        self.assertAlmostEqual(row(f, "000020", "2015-06")["TURNOVER"], n_may * 100 / 1000)

    def test_max_uses_limit_regime(self):
        # 0.16 상승: 2015-06-15 이전(±15%)에는 상한가, 이후(±30%)에는 아님
        f, _ = self.run_daily(lambda n: np.full(n, 0.16), "2015-05-01", "2015-07-31")
        self.assertAlmostEqual(row(f, "000020", "2015-06")["MAX"], 1.0)     # 5월 전부 상한가
        jun = pd.bdate_range("2015-06-01", "2015-06-30")
        self.assertAlmostEqual(row(f, "000020", "2015-07")["MAX"], (jun < "2015-06-15").sum() / len(jun))
        self.assertAlmostEqual(row(f, "000020", "2015-08")["MAX"], 0.0)

    def test_flags_override_approximation(self):
        days = bdays("2015-05-01", "2015-05-31")
        f, _ = self.run_daily(lambda n: np.zeros(n), "2015-05-01", "2015-05-31",
                              {"upper_hit": [True] + [False] * (len(days) - 1),
                               "lower_hit": [False] * (len(days) - 2) + [True, True]})
        self.assertAlmostEqual(row(f, "000020", "2015-06")["MAX"], (1 - 2) / len(days))


class TestBeta(unittest.TestCase):
    def test_exact_beta_and_min_days(self):
        p = make_panel({"000020": [0.0] * 15}, start="2010-01")
        days = bdays("2010-01-01", "2011-03-31")
        rng = np.random.default_rng(0)
        x = rng.normal(0, 0.01, len(days))
        rf = 3.65
        rfd = rf / 100 / 365
        market = pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "mkt_ret": x + rfd, "rf_annual_pct": rf})
        daily = pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "asset_id": "000020",
                              "ret": 1.3 * x + 0.001 + rfd, "volume": 1.0})
        cfg = PipelineConfig(beta_window_months=12, beta_min_days=120)
        f = build_beta(p, ExternalData(daily=daily, market_daily=market), cfg)
        f["date"], f["asset_id"] = p["date"], p["asset_id"]
        self.assertTrue(np.isnan(row(f, "000020", "2010-04")["BETA"]))       # 1~3월 < 120일
        self.assertAlmostEqual(row(f, "000020", "2011-01")["BETA"], 1.3, places=8)


class TestMacro(unittest.TestCase):
    def test_exposure_is_lagged_change_times_beta(self):
        n = 50
        rng = np.random.default_rng(1)
        fx = 1000 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
        dfx = np.r_[np.nan, np.diff(np.log(fx))]
        rets = np.r_[np.nan, 2.0 * dfx[1:]]                    # r = 2 × ΔlnFX  -> β = 2
        p = make_panel({"000020": list(rets)}, start="2000-01")
        months = list(pd.period_range("2000-01", periods=n, freq="M").astype(str))
        macro = pd.DataFrame({"date": months, "cd91": np.linspace(5, 3, n), "usdkrw": fx, "wti": 50.0})
        cfg = PipelineConfig(macro_beta_window_months=24, macro_beta_min_months=12)
        f = build_macro_factors(p, ExternalData(macro=macro), cfg)
        i = 30
        self.assertAlmostEqual(f["FX_EXP"].iloc[i], dfx[i - 1] * 2.0, places=10)
        self.assertTrue(np.isnan(f["FX_EXP"].iloc[5]))          # 최소 개월 수 미달
        self.assertTrue(np.isnan(f["OIL_EXP"].iloc[i]))         # ΔOil = 0 -> 분산 0 -> NaN


if __name__ == "__main__":
    unittest.main()
