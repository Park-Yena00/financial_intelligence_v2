"""1단계 재설계(2026-11-12) 확정 규칙 테스트: walk-forward, MLP 시드 평균, GBRT 결정성, 판정·관문."""
import unittest

import numpy as np
import pandas as pd

from src.model import WF_YEARS, get_folds
from src.model import DEFAULT_PARAMS, MLP_SEEDS, predict, train_model


class TestWalkForward(unittest.TestCase):
    def test_windows(self):
        for w, start in [("1A", "2001-01"), ("1B", "2015-07"), ("1C", "2001-01")]:
            fs = get_folds(f"wf_{w}")
            self.assertEqual([f.valid_start for f in fs], [f"{y}-01" for y in WF_YEARS])
            self.assertEqual([f.valid_end for f in fs], [f"{y}-12" for y in WF_YEARS])
            for f, y in zip(fs, WF_YEARS):
                self.assertEqual(f.train_start, start)
                self.assertLess(f.train_end, f.valid_start)                  # 누수 없음
                self.assertEqual(f.train_end, "2015-06" if w == "1C" else f"{y - 1}-12")
        self.assertTrue(all(f.valid_end <= "2021-12" for f in get_folds("wf_1A")))   # Test 미침범

    def test_wf2017_robustness_folds(self):
        for w, (start, end) in {"1A": ("2001-01", "2016-12"), "1B": ("2015-07", "2016-12"),
                                "1C": ("2001-01", "2015-06")}.items():
            (f,) = get_folds(f"wf2017_{w}")
            self.assertEqual((f.train_start, f.train_end, f.valid_start, f.valid_end), (start, end, "2017-01", "2017-12"))

    def test_same_validation_months_across_windows(self):
        v = {w: [(f.valid_start, f.valid_end) for f in get_folds(f"wf_{w}")] for w in ("1A", "1B", "1C")}
        self.assertEqual(v["1A"], v["1B"])
        self.assertEqual(v["1A"], v["1C"])


class TestRandomnessRules(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X = pd.DataFrame(rng.uniform(-0.5, 0.5, (12000, 4)), columns=[f"f_rank_{i}" for i in range(4)])
        self.y = pd.Series(self.X.iloc[:, 0] * 0.3 + rng.normal(0, 0.3, 12000))

    def test_gbrt_no_early_stopping_and_seed_free(self):
        self.assertFalse(DEFAULT_PARAMS["gbrt"]["early_stopping"])
        p = [predict(train_model(self.X, self.y, "gbrt", "rank", params={"random_state": s}), self.X[:200])
             for s in (0, 1)]
        np.testing.assert_array_equal(p[0], p[1])
        m = train_model(self.X, self.y, "gbrt", "rank")
        self.assertEqual(m.named_steps["model"].n_iter_, DEFAULT_PARAMS["gbrt"]["max_iter"])

    def test_mlp_seed_average(self):
        from main import _fit_predict
        self.assertEqual(MLP_SEEDS, (0, 1, 2, 3, 4))
        d = {"X_train": self.X[:2000], "y_train": self.y[:2000], "X_valid": self.X[2000:2100]}
        from src.data_loader import DEFAULT_CONFIG
        pred, per = _fit_predict("mlp", "rank", d, list(self.X.columns), None, DEFAULT_CONFIG, "rank",
                                 mlp_seeds=(0, 1))
        self.assertEqual(sorted(per), [0, 1])
        np.testing.assert_allclose(pred, (per[0] + per[1]) / 2)
        self.assertFalse(np.allclose(per[0], per[1]))                     # 시드가 실제로 다름


if __name__ == "__main__":
    unittest.main()
