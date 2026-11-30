"""개편 버전 데이터 사용 범위(2021-12-31까지) 검사: Test 잠금, 원본 읽기 직후 2022년 이후 행 제거."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import main as entry
from src.data_loader import (DATA_END, TEST_LOCKED, cut_after_data_end, cut_month_after_data_end, load_data,
                             load_external, read_fx, read_rate, read_wti, write_raw_dir)


class TestDataEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_lock_defaults(self):
        self.assertEqual(DATA_END, "2021-12-31")
        self.assertTrue(TEST_LOCKED)

    def test_include_test_refused(self):
        raw = write_raw_dir(self.dir / "raw", n_assets=5, include_test=True)
        with self.assertRaises(PermissionError):
            load_data(str(raw), include_test=True)
        with self.assertRaises(PermissionError):
            load_external(str(self.dir), include_test=True, verbose=False)
        self.assertLessEqual(load_data(str(raw))["date"].max(), "2021-12")   # 기본 로드는 2021-12까지

    def test_final_mode_refused(self):
        with self.assertRaises(PermissionError):
            entry.run(entry.parse_args(["--demo", "--final", "--confirm-test-access", "--out", str(self.dir)]))

    def test_daily_cut(self):
        idx = pd.to_datetime(["2021-12-30", "2021-12-31", "2022-01-03", "2025-12-30"])
        out = cut_after_data_end(pd.DataFrame({"A000020": [1, 2, 3, 4]}, index=idx))
        self.assertEqual(list(out.index.strftime("%Y-%m-%d")), ["2021-12-30", "2021-12-31"])

    def test_macro_readers_cut(self):
        months = ["2021-11", "2021-12", "2022-01", "2025-12"]
        ends = ["2021-11-30", "2021-12-31", "2022-01-28", "2025-12-30"]
        rate = self.dir / "rate.csv"
        pd.DataFrame({"년월": months, "기준일": ends, "월말값": [1, 2, 3, 4], "월평균": [1, 2, 3, 4]}).to_csv(rate, index=False)
        wti = self.dir / "wti.csv"
        pd.DataFrame({"월": months, "월말기준일": ends, "WTI_말일": [70, 71, 72, 73], "WTI_월평균": [70, 71, 72, 73]}).to_csv(wti, index=False)
        fx = self.dir / "fx.csv"
        fx.write_text(",월평균,말일\n변환,원자료,원자료\n" + "".join(f'{m},"1,180","1,190"\n' for m in months), encoding="utf-8")
        for reader, path in ((read_rate, rate), (read_wti, wti), (read_fx, fx)):
            self.assertEqual(reader(path)["date"].max(), "2021-12")
        self.assertEqual(list(cut_month_after_data_end(pd.DataFrame({"date": months}))["date"]), months[:2])


if __name__ == "__main__":
    unittest.main()
