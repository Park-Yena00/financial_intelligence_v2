import unittest

import numpy as np

from src.factors.price import assert_full_grid, build_price_factors
from tests.helpers import make_panel


class TestPriceFactors(unittest.TestCase):
    def setUp(self):
        self.r = [0.01 * (i + 1) for i in range(14)]          # 2000-01 ~ 2001-02
        self.panel = make_panel({"000020": self.r}, mcap={"000020": [100.0 * (i + 1) for i in range(14)]})
        self.f = build_price_factors(self.panel)

    def at(self, col, i):
        return self.f[col].iloc[i]

    def test_rev_is_previous_month_return(self):
        self.assertTrue(np.isnan(self.at("REV", 0)))
        self.assertAlmostEqual(self.at("REV", 5), self.r[4])

    def test_mom3_compounds_t3_to_t1(self):
        i = 6
        expect = np.prod([1 + x for x in self.r[i - 3:i]]) - 1
        self.assertAlmostEqual(self.at("MOM3", i), expect)
        self.assertTrue(np.isnan(self.at("MOM3", 2)))          # 3개월 미만

    def test_mom12_2_uses_t12_to_t2_eleven_months(self):
        i = 12
        expect = np.prod([1 + x for x in self.r[i - 12:i - 1]]) - 1
        self.assertAlmostEqual(self.at("MOM12_2", i), expect)

    def test_mom12_6_uses_t12_to_t7(self):
        i = 13
        expect = np.prod([1 + x for x in self.r[i - 12:i - 6]]) - 1
        self.assertAlmostEqual(self.at("MOM12_6", i), expect)

    def test_size_is_log_of_previous_mcap(self):
        self.assertAlmostEqual(self.at("SIZE", 3), np.log(300.0))

    def test_missing_month_breaks_momentum_not_filled(self):
        r = list(self.r)
        r[4] = np.nan
        f = build_price_factors(make_panel({"000020": r}))
        self.assertTrue(np.isnan(f["MOM3"].iloc[6]))           # t-3~t-1 = 3,4,5 중 4 결측
        self.assertFalse(np.isnan(f["MOM3"].iloc[8]))          # 5,6,7 은 정상

    def test_no_cross_asset_leak(self):
        p = make_panel({"000020": self.r, "000040": [0.5] * 14})
        f = build_price_factors(p)
        self.assertTrue(np.isnan(f["REV"].iloc[14]))            # 두 번째 종목 첫 달

    def test_gap_in_grid_raises(self):
        with self.assertRaises(ValueError):
            assert_full_grid(self.panel.drop(index=5))


if __name__ == "__main__":
    unittest.main()
