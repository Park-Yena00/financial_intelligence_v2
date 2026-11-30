import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
import pandas as pd

import main as entry
from src.data_loader import load_data
from src.features import PRICE_FACTORS
from src.data_loader import read_dataguide_wide, scale_unit, to_date, to_number
from src.data_loader import load_external, save_standard
from src.features import build_feature_table
from src.features import coverage_report, reconcile
from src.data_loader import normalize_asset_id
from src.data_loader import make_external, write_raw_dir


class TestIngestHelpers(unittest.TestCase):
    def test_normalize_asset_id(self):
        got = normalize_asset_id(pd.Series(["A005930", "5930", "00A0B0", " a000020 ", "5930.0"])).tolist()
        self.assertEqual(got, ["005930", "005930", "00A0B0", "000020", "005930"])

    def test_numbers_dates_units(self):
        self.assertTrue(np.allclose(to_number(pd.Series(["1,234", "N/A", "-", " 5 "])),
                                    [1234, np.nan, np.nan, 5], equal_nan=True))
        d = to_date(pd.Series(["2020-03-31", "20200331", 43921]))
        self.assertTrue((d == pd.Timestamp("2020-03-31")).all())
        self.assertEqual(scale_unit(pd.Series([2.0]), "백만원").iloc[0], 2e6)
        with self.assertRaises(ValueError):
            scale_unit(pd.Series([1.0]), "달러")

    def test_wide_sheet_parser_on_assumed_layout(self):
        rows = [["Refresh", "", ""], ["Symbol", "A005930", "A000660"], ["Symbol Name", "삼성", "SK"],
                ["Item", "S410000650", "S410000650"], ["Item Name", "종가", "종가"],
                ["Frequency", "DAILY", "DAILY"], ["2020-01-02", "55,200", "N/A"], ["2020-01-03", "55,500", "94,700"]]
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "dg.csv"
            pd.DataFrame(rows).to_csv(p, header=False, index=False, encoding="cp949")
            long = read_dataguide_wide(p)
        self.assertEqual(len(long), 4)
        self.assertEqual(set(long["asset_id"]), {"005930", "000660"})
        v = long[(long["asset_id"] == "000660") & (long["date"] == "2020-01-03")]["value"].iloc[0]
        self.assertEqual(v, 94700)


class TestStandardAndReports(unittest.TestCase):
    # 합성 데이터 전용: Test 잠금(TEST_LOCKED)을 이 테스트 안에서만 풀어 Test 관련 로직을 검사한다
    @mock.patch("src.data_loader.TEST_LOCKED", False)
    def test_load_external_cuts_test_period(self):
        with tempfile.TemporaryDirectory() as t:
            save_standard(pd.DataFrame({"date": ["2021-12", "2022-01"], "cd91": [1, 2],
                                        "usdkrw": [1, 2], "wti": [1, 2]}), "macro", t)
            e = load_external(t, verbose=False)
            self.assertEqual(e.macro["date"].tolist(), ["2021-12"])
            self.assertIsNone(e.daily)
            self.assertEqual(len(load_external(t, include_test=True, verbose=False).macro), 2)

    def test_reconcile(self):
        auto = pd.DataFrame({"k": [1, 2, 3], "v": [1.0, 2.0, np.nan]})
        ref = pd.DataFrame({"k": [1, 2, 4], "v": [1.0, 2.5, 1.0]})
        s, bad = reconcile(auto, ref, ["k"], ["v"])
        self.assertEqual(s.loc[0, "value_diff"], 1)
        self.assertEqual(sorted(bad["kind"]), ["only_auto", "only_reference", "value_diff"])


class TestEndToEnd(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.dir = Path(self._t.name)

    def tearDown(self):
        self._t.cleanup()

    def test_price_only_when_no_external(self):
        panel = load_data(str(write_raw_dir(self.dir / "raw", n_assets=10, include_test=False)))
        feat, info = build_feature_table(panel, None, verbose=False)
        self.assertEqual(info.computed, PRICE_FACTORS)
        self.assertIn("BM", info.skipped)
        cov = coverage_report(feat, info.computed)
        self.assertGreater(cov["overall"].loc["REV", "coverage"], 0.95)

    def test_main_runs_on_files(self):
        raw = write_raw_dir(self.dir / "raw", n_assets=35, include_test=False)
        panel = load_data(str(raw))
        ext = make_external(panel, daily_end="2021-12-31")
        ext_dir = self.dir / "ext"
        for name in ("fundamentals", "daily", "market_daily", "macro"):
            save_standard(getattr(ext, name), name, str(ext_dir))
        args = entry.parse_args(["--data-dir", str(raw), "--external-dir", str(ext_dir),
                                 "--experiment", "window_1B", "--out", str(self.dir / "out")])
        out = entry.run(args)
        s = pd.read_csv(out / "summary.csv")
        self.assertEqual(set(s["model"]), {"rank_average|rank", "ridge|raw|return", "ridge|rank|return"})
        self.assertTrue((out / "run_meta.json").exists())
        self.assertGreater(s.loc[s["model"] == "ridge|rank|return", "mean_ic"].iloc[0], 0)   # 심어 둔 반전 신호


if __name__ == "__main__":
    unittest.main()
