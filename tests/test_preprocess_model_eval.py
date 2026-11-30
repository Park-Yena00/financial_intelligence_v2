import unittest

import numpy as np
import pandas as pd

from src.data_loader import PipelineConfig
from src.evaluation import calculate_monthly_ic, compare_ic, newey_west_tstat, summarize_ic
from src.model import EXPERIMENTS, Fold, expanding_folds, get_folds
from src.model import make_model, rank_average_score, train_model
from src.features import add_representations, rank_by_month, winsorize_by_month


class TestPreprocess(unittest.TestCase):
    def test_rank_range_ties_nan_single(self):
        x = pd.Series([1, 2, 2, 3, np.nan, 7])
        d = pd.Series(["a", "a", "a", "a", "a", "b"])
        r = rank_by_month(x, d)
        self.assertEqual(r.iloc[0], -0.5)
        self.assertEqual(r.iloc[3], 0.5)
        self.assertEqual(r.iloc[1], r.iloc[2])
        self.assertEqual(r.iloc[1], 0.0)
        self.assertTrue(np.isnan(r.iloc[4]))
        self.assertEqual(r.iloc[5], 0.0)                     # 관측 1개 -> 중앙

    def test_winsorize_is_within_month(self):
        x = pd.Series(list(range(100)) + [1000.0])
        d = pd.Series(["a"] * 100 + ["b"])
        w = winsorize_by_month(x, d, 0.05, 0.95)
        self.assertAlmostEqual(w.iloc[99], np.quantile(range(100), 0.95))
        self.assertEqual(w.iloc[100], 1000.0)                 # 다른 월 영향 없음

    def test_add_representations_columns(self):
        df = pd.DataFrame({"date": ["a"] * 3, "x_F": [1.0, np.inf, 3.0]})
        out = add_representations(df, ["F"], PipelineConfig(add_missing_flags=True))
        self.assertTrue({"f_raw_F", "f_rank_F", "m_F"} <= set(out.columns))
        self.assertTrue(np.isnan(out["f_raw_F"].iloc[1]))     # inf -> 결측


class TestModel(unittest.TestCase):
    def test_rank_average_sign_alignment(self):
        X = pd.DataFrame({"f_rank_A": [0.5, -0.5], "f_rank_B": [0.5, -0.5], "f_rank_C": [np.nan, np.nan]})
        s = rank_average_score(X[["f_rank_A", "f_rank_B"]], {"A": 1, "B": -1})
        self.assertTrue(np.allclose(s, 0.0))
        s = rank_average_score(X[["f_rank_C"]], {"C": 1})
        self.assertTrue((s == 0).all())                        # 전부 결측 -> 중립
        s = rank_average_score(X[["f_rank_A", "f_rank_C"]], {"A": 1, "C": 1})
        self.assertEqual(s.tolist(), [0.25, -0.25])            # 결측은 중립 0으로 채워 평균

    def test_imputer_fitted_on_train_only(self):
        Xtr = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0]})
        m = train_model(Xtr, pd.Series([1.0, 2, 3, 4]), name="ridge", representation="raw")
        self.assertEqual(m.named_steps["impute"].statistics_[0], 2.0)
        m = train_model(Xtr, pd.Series([1.0, 2, 3, 4]), name="ridge", representation="rank")
        self.assertEqual(m.named_steps["impute"].statistics_[0], 0.0)

    def test_all_models_fit(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(300, 3)), columns=list("abc"))
        y = X["a"] + rng.normal(size=300) * 0.1
        for name in ("ridge", "gbrt", "rf", "mlp"):
            m = make_model(name, "raw", params={"max_iter": 50} if name in ("gbrt", "mlp") else
                           ({"n_estimators": 10, "min_samples_leaf": 5} if name == "rf" else None))
            m.fit(X, y)
            self.assertEqual(len(m.predict(X)), 300)


class TestFolds(unittest.TestCase):
    def test_default_matches_report(self):
        f = get_folds("3fold")
        self.assertEqual([(x.train_start, x.train_end, x.valid_start, x.valid_end) for x in f],
                         [("2001-01", "2009-12", "2010-01", "2013-12"),
                          ("2001-01", "2013-12", "2014-01", "2017-12"),
                          ("2001-01", "2017-12", "2018-01", "2021-12")])

    def test_window_experiments_share_validation(self):
        v = {k: (f[0].valid_start, f[0].valid_end) for k, f in EXPERIMENTS.items() if k.startswith("window")}
        self.assertEqual(set(v.values()), {("2018-01", "2021-12")})
        self.assertEqual(get_folds("window_1B")[0].train_start, "2015-07")

    def test_late_start_drops_empty_folds(self):
        self.assertEqual([f.name for f in expanding_folds("2015-07")], ["fold3"])

    def test_invalid_folds_raise(self):
        with self.assertRaises(ValueError):
            Fold("x", "2001-01", "2019-12", "2020-01", "2022-06")   # test 침범
        with self.assertRaises(ValueError):
            Fold("x", "2000-01", "2009-12", "2010-01", "2013-12")   # warmup 학습
        with self.assertRaises(ValueError):
            Fold("x", "2001-01", "2010-01", "2010-01", "2013-12")   # 겹침


class TestEvaluation(unittest.TestCase):
    def test_ic_and_status(self):
        df = pd.DataFrame({"date": ["m1"] * 40 + ["m2"] * 40 + ["m3"] * 5,
                           "target": list(range(40)) + list(range(40)) + list(range(5)),
                           "prediction": list(range(40)) + [1.0] * 40 + list(range(5))})
        ic = calculate_monthly_ic(df, min_assets=30).set_index("date")
        self.assertAlmostEqual(ic.loc["m1", "ic"], 1.0)
        self.assertEqual(ic.loc["m2", "status"], "constant_prediction")
        self.assertEqual(ic.loc["m3", "status"], "too_few_assets")
        s = summarize_ic(ic.reset_index())
        self.assertEqual((s["n_months"], s["n_undefined"]), (1, 2))

    def test_newey_west_zero_lag_equals_simple_t(self):
        x = np.random.default_rng(0).normal(0.1, 1, 200)
        simple = x.mean() / (x.std(ddof=0) / np.sqrt(len(x)))
        self.assertAlmostEqual(newey_west_tstat(x, 0), simple)

    def test_compare_common_months(self):
        a = pd.DataFrame({"date": ["1", "2", "3"], "ic": [0.1, 0.2, np.nan]})
        b = pd.DataFrame({"date": ["1", "2", "4"], "ic": [0.0, 0.1, 0.3]})
        r = compare_ic(a, b, lags=0)
        self.assertEqual(r["n_common_months"], 2)
        self.assertAlmostEqual(r["mean_diff"], 0.1)


if __name__ == "__main__":
    unittest.main()
