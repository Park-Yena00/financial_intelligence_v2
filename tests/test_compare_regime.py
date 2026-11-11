"""제도 변화 전후 IC 차이 검정 (Newey-West) 단위 테스트."""
import unittest

import numpy as np

from src.compare import hac_mean_diff, holm


class TestHacMeanDiff(unittest.TestCase):
    def test_diff_equals_mean_difference(self):
        rng = np.random.default_rng(0)
        y = np.r_[rng.normal(0.05, 0.1, 100), rng.normal(0.01, 0.1, 60)]
        post = np.r_[np.zeros(100), np.ones(60)]
        r = hac_mean_diff(y, post, lags=3)
        self.assertAlmostEqual(r["diff"], y[100:].mean() - y[:100].mean())

    def test_lag0_matches_heteroskedasticity_robust_se(self):
        rng = np.random.default_rng(1)
        a, b = rng.normal(0, 1, 80), rng.normal(0.3, 2, 50)
        r = hac_mean_diff(np.r_[a, b], np.r_[np.zeros(80), np.ones(50)], lags=0)
        se = np.sqrt(a.var() / len(a) + b.var() / len(b))      # ddof=0 (White)
        self.assertAlmostEqual(r["se_nw"], se, places=10)

    def test_autocorrelation_widens_se(self):
        rng = np.random.default_rng(2)
        e = np.zeros(200)
        for t in range(1, 200):
            e[t] = 0.7 * e[t - 1] + rng.normal()
        post = np.r_[np.zeros(100), np.ones(100)]
        self.assertGreater(hac_mean_diff(e, post, 6)["se_nw"], hac_mean_diff(e, post, 0)["se_nw"])


class TestHolm(unittest.TestCase):
    def test_holm(self):
        np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


if __name__ == "__main__":
    unittest.main()
