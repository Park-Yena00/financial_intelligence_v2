"""2차 검토에서 고친 항목의 회귀 테스트."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import main as entry
from src.config import PipelineConfig
from src.data_loader import load_data
from src.factors import REGISTRY, resolve
from src.factors.daily import build_beta, build_turnover_max
from src.factors.registry import ExternalData
from src.pipeline import build_feature_table, make_train_target, split_final
from src.preprocess import feature_columns
from src.schema import to_bool
from src.synthetic import write_raw_dir
from tests.helpers import make_panel, row


class TestBoolAndScale(unittest.TestCase):
    def test_to_bool_handles_nan_and_strings(self):
        s = pd.Series(["TRUE", "False", np.nan, 0, 1.0, "N"], dtype=object)
        self.assertEqual(to_bool(s, default=False).tolist(), [True, False, False, False, True, False])
        with self.assertRaises(ValueError):
            to_bool(pd.Series(["maybe"]))

    def test_percent_returns_rejected(self):
        p = make_panel({"000020": [0.0] * 3}, start="2015-05")
        days = pd.bdate_range("2015-05-01", "2015-05-31")
        d = pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "asset_id": "000020",
                          "ret": np.linspace(-5, 5, len(days)), "volume": 1.0})
        with self.assertRaises(ValueError):
            build_turnover_max(p, ExternalData(daily=d), PipelineConfig())

    def test_nan_flags_are_not_limit_hits(self):
        p = make_panel({"000020": [0.0] * 3}, start="2015-05")
        days = pd.bdate_range("2015-05-01", "2015-05-31")
        d = pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "asset_id": "000020", "ret": 0.0, "volume": 1.0,
                          "upper_hit": [np.nan] * len(days), "lower_hit": [np.nan] * len(days)})
        f = build_turnover_max(p, ExternalData(daily=d), PipelineConfig(min_trading_days=5))
        f["date"], f["asset_id"] = p["date"], p["asset_id"]
        self.assertEqual(row(f, "000020", "2015-06")["MAX"], 0.0)
        self.assertEqual(row(f, "000020", "2015-06")["UP_LHR"], 0.0)


class TestBetaExcludesHalts(unittest.TestCase):
    def test_zero_volume_days_excluded(self):
        p = make_panel({"000020": [0.0] * 15}, start="2010-01")
        days = pd.bdate_range("2010-01-01", "2011-03-31")
        x = np.random.default_rng(0).normal(0, 0.01, len(days))
        market = pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "mkt_ret": x + 2.0 / 100 / 365, "rf_annual_pct": 2.0})
        ret = 1.3 * x + 2.0 / 100 / 365
        vol = np.ones(len(days))
        ret[::3], vol[::3] = 0.0, 0.0                         # 거래정지일: 수익률 0, 거래량 0
        daily = pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "asset_id": "000020", "ret": ret, "volume": vol})
        f = build_beta(p, ExternalData(daily=daily, market_daily=market),
                       PipelineConfig(beta_window_months=12, beta_min_days=100))
        f["date"], f["asset_id"] = p["date"], p["asset_id"]
        self.assertAlmostEqual(row(f, "000020", "2011-01")["BETA"], 1.3, places=8)


class TestRegistryDefaults(unittest.TestCase):
    def test_aux_excluded_by_default_but_selectable(self):
        names, _ = resolve(None, ("daily",))
        self.assertNotIn("UP_LHR", names)
        names, _ = resolve(["UP_LHR", "DOWN_LHR"], ("daily",))
        self.assertEqual(names, ["UP_LHR", "DOWN_LHR"])
        self.assertEqual(REGISTRY["MAX"].sign, -1)


class TestTargetsAndFinal(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.dir = Path(self._t.name)

    def tearDown(self):
        self._t.cleanup()

    def test_rank_target_is_within_month(self):
        tr = pd.DataFrame({"date": ["a", "a", "a", "b", "b"], "target": [0.1, 0.3, 0.2, -5.0, 5.0]})
        y = make_train_target(tr, "rank")
        self.assertEqual(y.tolist(), [-0.5, 0.5, 0.0, -0.5, 0.5])

    def test_split_final_keeps_all_test_rows(self):
        panel = load_data(str(write_raw_dir(self.dir / "raw", n_assets=12, include_test=True)), include_test=True)
        feat, _ = build_feature_table(panel, None, verbose=False)
        d = split_final(feat, feature_columns(feat, "rank"))
        self.assertEqual(d["meta_valid"]["date"].min(), "2022-01")
        self.assertEqual(len(d["X_valid"]), (feat["period"] == "test").sum())   # 결측 종목도 예측 대상
        self.assertEqual(d["meta_train"]["date"].max(), "2021-12")

    def test_split_final_requires_test_rows(self):
        panel = load_data(str(write_raw_dir(self.dir / "raw2", n_assets=12, include_test=False)))
        feat, _ = build_feature_table(panel, None, verbose=False)
        with self.assertRaises(ValueError):
            split_final(feat, feature_columns(feat, "rank"))

    def test_final_requires_confirmation(self):
        with self.assertRaises(SystemExit):
            entry.run(entry.parse_args(["--demo", "--final", "--out", str(self.dir)]))

    def test_final_mode_runs(self):
        out = entry.run(entry.parse_args(["--demo", "--final", "--confirm-test-access", "--train-start", "2015-07",
                                          "--models", "rank_average,ridge", "--out", str(self.dir)]))
        s = pd.read_csv(out / "summary.csv")
        self.assertEqual(set(s["fold"]), {"final"})
        self.assertTrue((out / "predictions_test.csv.gz").exists())
        self.assertTrue((out / "model_vs_rank_average.csv").exists())


if __name__ == "__main__":
    unittest.main()


class TestDisclosureAndAnalysis(unittest.TestCase):
    def test_disclosure_asof_window_and_month_end(self):
        from src.factors.disclosure import disclosure_scores_to_panel
        p = make_panel({"000020": [0.0] * 30}, start="2015-01")
        s = pd.DataFrame({"asset_id": ["000020"] * 3, "score_name": "event", "value": [2.0, 4.0, 1.0],
                          "available_at": ["2015-03-10", "2015-05-31", "2016-08-01"]})
        cfg = PipelineConfig(disclosure_available_from="2015-01", disclosure_window_months=12)
        x = disclosure_scores_to_panel(p, s, "event", cfg)
        get = lambda m: x[p["date"] == m].iloc[0]
        self.assertEqual(get("2015-03"), 0.0)          # 3/10 공시 -> 4월부터
        self.assertEqual(get("2015-04"), 2.0)
        self.assertEqual(get("2015-06"), 2.0)          # 5/31(월말) 공시 -> 7월부터
        self.assertEqual(get("2015-07"), 4.0)
        self.assertEqual(get("2016-04"), 4.0)          # 2015-04 사용 공시는 12개월 창 밖, 7월분은 안
        self.assertEqual(get("2016-07"), 0.0)          # 창 밖
        self.assertEqual(get("2016-09"), 1.0)

    def test_disc_scale_low_is_risky(self):
        """데사 척도(0 = 고위험, 5 = 위험 신호 없음): 창 안 최솟값, 공시 없음 5, 전부 NaN이면 NaN."""
        from src.factors.disclosure import build_disclosure_factors, DISCLOSURE_SPECS
        from src.factors import REGISTRY
        self.assertEqual(DISCLOSURE_SPECS["DISC"], ("disc", "min", 5.0))
        self.assertEqual(REGISTRY["DISC"].sign, +1)
        self.assertNotIn("DISC_RISK_LLM", REGISTRY)
        p = make_panel({"000020": [0.0] * 30, "000030": [0.0] * 30}, start="2015-01")
        s = pd.DataFrame({"asset_id": ["000020", "000020", "000030"], "score_name": "disc",
                          "value": [4.0, 1.5, np.nan],
                          "available_at": ["2015-03-10", "2015-06-10", "2015-03-10"]})
        cfg = PipelineConfig(disclosure_available_from="2015-01", disclosure_window_months=12)
        ext = type("E", (), {"extra": {"disclosure": s}})()
        x = build_disclosure_factors(p, ext, cfg)["DISC"]
        get = lambda a, m: x[(p["asset_id"] == a) & (p["date"] == m)].iloc[0]
        self.assertEqual(get("000020", "2015-03"), 5.0)     # 공시 없음 -> 5
        self.assertEqual(get("000020", "2015-04"), 4.0)
        self.assertEqual(get("000020", "2015-08"), 1.5)     # 더 위험한(낮은) 값
        self.assertTrue(np.isnan(get("000030", "2015-05"))) # 유효 추정 불가 -> NaN (0점과 구분)
        self.assertEqual(get("000030", "2015-02"), 5.0)

    def test_fama_macbeth_recovers_slope(self):
        from src.analysis import fama_macbeth
        rng = np.random.default_rng(0)
        rows = []
        for m in pd.period_range("2010-01", periods=36, freq="M").astype(str):
            a = rng.uniform(-0.5, 0.5, 300)
            b = rng.uniform(-0.5, 0.5, 300)
            y = 0.02 * a - 0.01 * b + 0.05 * a * b + rng.normal(0, 0.001, 300)
            rows.append(pd.DataFrame({"date": m, "f_rank_A": a, "f_rank_B": b, "target": y, "period": "train"}))
        res = fama_macbeth(pd.concat(rows), ["A", "B"], [("A", "B")])
        self.assertAlmostEqual(res.loc["A", "mean_coef"], 0.02, places=3)
        self.assertAlmostEqual(res.loc["AxB", "mean_coef"], 0.05, places=2)


class TestFrozenFactors(unittest.TestCase):
    def test_frozen_16_match_stage1(self):
        from src.factors import FROZEN_FACTORS, REGISTRY
        self.assertEqual(len(FROZEN_FACTORS), 16)
        self.assertTrue(all(f in REGISTRY for f in FROZEN_FACTORS))
        self.assertFalse(any(REGISTRY[f].group == "disclosure" for f in FROZEN_FACTORS))
        self.assertNotIn("BETA", FROZEN_FACTORS)          # 직접 계산 Beta 제외(BETA_DG 사용)


class TestStage2Panel(unittest.TestCase):
    def test_disc_rank_and_model_year_filter(self):
        from src.stage2_panel import add_disclosure
        p = make_panel({"000020": [0.0] * 30, "000030": [0.0] * 30}, start="2015-01")
        s = pd.DataFrame({"asset_id": ["000020", "000030"], "score_name": "disc", "value": [1.0, 4.0],
                          "available_at": ["2015-03-10", "2015-03-10"], "model_year": [2017, 2017]})
        out = add_disclosure(p, s)
        m = out[out["date"] == "2015-08"].set_index("asset_id")["f_rank_DISC"]
        self.assertLess(m["000020"], m["000030"])        # 낮은 점수(고위험) -> 낮은 순위

    def test_rejects_test_period(self):
        import tempfile, os
        from src.stage2_panel import load_panel
        with tempfile.TemporaryDirectory() as t:
            f = os.path.join(t, "p.csv")
            pd.DataFrame({"date": ["2021-12", "2022-01"], "asset_id": ["000020"] * 2, "ret_t": [0.1, 0.2]}).to_csv(f, index=False)
            with self.assertRaises(ValueError):
                load_panel(f)


class TestInteraction(unittest.TestCase):
    def _panel(self, seed=0, strength=1.0):
        rng = np.random.default_rng(seed)
        from src.factors import FROZEN_FACTORS
        rows = []
        for m in pd.period_range("2017-01", "2018-12", freq="M").astype(str):
            n = 600
            d = {f"f_rank_{f}": rng.uniform(-0.5, 0.5, n) for f in FROZEN_FACTORS}
            # REV(가설 부호 −)가 TURNOVER 하위에서만 작동하도록 수익률 생성
            low = d["f_rank_TURNOVER"] < -1 / 6
            ret = -strength * d["f_rank_REV"] * low + rng.normal(0, 0.3, n)
            rows.append(pd.DataFrame({"date": m, "asset_id": [f"{i:06d}" for i in range(n)], "target": ret, **d}))
        return pd.concat(rows, ignore_index=True)

    def test_conditional_ic_recovers_known_interaction(self):
        from src.interaction import conditional_ic
        ci = conditional_ic(self._panel())
        d1 = ci[ci["pair"] == 1]["d"]
        self.assertGreater(d1.mean(), 0.2)                    # TURNOVER 하위에서 REV가 강함 -> d > 0
        self.assertLess(abs(ci[ci["pair"] == 5]["d"].mean()), 0.05)   # 관계 없는 쌍은 0 근처

    def test_pair_term_same_month_and_specs(self):
        from src.interaction import add_pair_terms, spec_columns, holm
        p = self._panel()
        a = add_pair_terms(p)
        b = add_pair_terms(p[p["date"] <= "2017-06"])
        m = a[a["date"] <= "2017-06"]["f_rank_I1"].to_numpy()
        self.assertTrue(np.allclose(m, b["f_rank_I1"].to_numpy()))   # 이후 달을 지워도 값 불변(미래 정보 없음)
        cols, models, _ = spec_columns("pair:3")
        self.assertEqual(len(cols), 17)
        self.assertEqual(len(spec_columns("group:trade_risk")[0]), 12)
        self.assertEqual(spec_columns("gbrt_d1")[1], ("gbrt",))
        adj = holm(pd.Series({1: 0.01, 2: 0.04, 3: 0.03}))
        self.assertAlmostEqual(adj[1], 0.03)
        self.assertAlmostEqual(adj[2], 0.06)


class TestEnsemble(unittest.TestCase):
    def test_ensemble_and_selection(self):
        from src.interaction import ensemble_ics, select_final
        rng = np.random.default_rng(0)
        rows = []
        for m in pd.period_range("2018-01", "2021-12", freq="M").astype(str):
            y = rng.normal(size=200)
            for mod, noise in (("ridge", 1.0), ("gbrt", 1.0), ("mlp", 3.0)):
                rows.append(pd.DataFrame({"date": m, "asset_id": [f"{i:06d}" for i in range(200)], "year": int(m[:4]),
                                          "target": y, "prediction": y + rng.normal(0, noise, 200), "model": mod}))
        pred = pd.concat(rows, ignore_index=True)
        ic = ensemble_ics(pred, "base")
        self.assertEqual(set(ic["model"]), {"ridge+gbrt", "ridge+mlp", "gbrt+mlp", "ridge+gbrt+mlp"})
        from src.evaluation import calculate_monthly_ic
        single = pd.concat([calculate_monthly_ic(g).assign(spec="base", model=k) for k, g in pred.groupby("model")])
        allic = pd.concat([ic, single])
        m = allic.groupby("model")["ic"].mean()
        self.assertGreater(m["ridge+gbrt"], m["ridge"])          # 독립 잡음 평균 -> 앙상블이 더 높음
        sel = select_final(allic)
        self.assertIn(sel["chosen_by_rule"].iloc[0], set(m.index))
