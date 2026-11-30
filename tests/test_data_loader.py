"""로더 검증. 합성 데이터 테스트는 항상 실행, 실제 데이터 테스트는 데이터가 있을 때만 실행.
실행: python -m unittest tests.test_data_loader -v   (pytest도 가능)
"""
import tempfile
import unittest
from unittest import mock
from pathlib import Path
 
import numpy as np
import pandas as pd
 
from src.data_loader import VARIABLES, load_data
 
# 다른 모듈과 같은 방식으로 컬럼명을 문자열 그대로 쓴다.
DATE, ASSET, TARGET, PERIOD = "date", "asset_id", "target", "period"
 
REAL_DIR = Path("data/raw")
HAS_REAL = (REAL_DIR / "train_2001_2021__adjusted_monthly_return.csv").exists()
 
 
def _month_no(s: pd.Series) -> pd.Series:
    return s.str[:4].astype(int) * 12 + s.str[5:7].astype(int)
 
 
def _write_synthetic(d: Path):
    """종목 3개(앞자리 0 포함), 기간별 월 일부. 값은 (월번호*10 + 종목번호)로 손검산 가능."""
    codes = ["000020", "000040", "123456"]
    spans = {"warmup_2000": ["2000-11", "2000-12"],
             "train_2001_2021": ["2001-01", "2001-02", "2001-03"],
             "test_2022_2025": ["2022-01", "2022-02"]}
    for prefix, months in spans.items():
        for var in VARIABLES:
            data = {c: [(int(m[:4]) * 12 + int(m[5:7])) * 10 + i for m in months] for i, c in enumerate(codes)}
            df = pd.DataFrame(data, index=months)
            df.index.name = "month"
            if var == "adjusted_monthly_return" and prefix == "train_2001_2021":
                df.loc["2001-02", "000040"] = np.nan          # 거래 없음 -> 빈 칸
            df.reset_index().to_csv(d / f"{prefix}__{var}.csv", index=False, encoding="utf-8")
 
 
class TestSynthetic(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        _write_synthetic(self.dir)
 
    def tearDown(self):
        self._tmp.cleanup()
 
    def test_test_files_are_not_opened_by_default(self):
        for f in self.dir.glob("test_2022_2025__*.csv"):
            f.unlink()                                          # test 파일이 없어도 기본 로드는 성공해야 함
        df = load_data(str(self.dir))
        self.assertTrue((df[DATE] < "2022-01").all())
 
    # 합성 데이터 전용: Test 잠금(TEST_LOCKED)을 이 테스트 안에서만 풀어 Test 관련 로직을 검사한다
    @mock.patch("src.data_loader.TEST_LOCKED", False)
    def test_include_test_adds_test_months(self):
        df = load_data(str(self.dir), include_test=True)
        self.assertEqual(df[DATE].max(), "2022-02")
        self.assertEqual(set(df[PERIOD]), {"warmup", "train", "test"})
 
    def test_asset_id_keeps_leading_zeros_and_strings(self):
        df = load_data(str(self.dir))
        self.assertIn("000020", set(df[ASSET]))
        self.assertTrue(df[ASSET].str.len().eq(6).all())
 
    def test_full_grid_kept_and_nan_not_filled(self):
        df = load_data(str(self.dir))
        self.assertEqual(len(df), 3 * 5)                        # 종목 3 x 월 5
        v = df[(df[ASSET] == "000040") & (df[DATE] == "2001-02")][TARGET].iloc[0]
        self.assertTrue(np.isnan(v))
 
    def test_values_match_hand_calculation(self):
        df = load_data(str(self.dir))
        v = df[(df[ASSET] == "123456") & (df[DATE] == "2001-03")][TARGET].iloc[0]
        self.assertEqual(v, (2001 * 12 + 3) * 10 + 2)
 
    def test_csv_file_path_gives_clear_error(self):
        some_file = next(self.dir.glob("train_2001_2021__*.csv"))
        with self.assertRaises(ValueError):
            load_data(str(some_file))
 
    def test_missing_dir_gives_clear_error(self):
        with self.assertRaises(FileNotFoundError):
            load_data(str(self.dir / "nope"))
 
    def test_positional_path_call_matches_readme_interface(self):
        df = load_data(str(self.dir))                      # README: df = load_data(path)
        self.assertEqual(list(df.columns[:3]), ["date", "asset_id", "target"])
 
    def test_output_has_required_columns(self):
        # 컬럼명을 상수 파일로 관리하지 않으므로, 약속한 이름이 실제로 있는지 검사한다.
        df = load_data(str(self.dir))
        for col in ["date", "asset_id", "target", "raw_price", "raw_shares", "raw_mcap", "period"]:
            self.assertIn(col, df.columns)
        self.assertEqual(df["date"].str.fullmatch(r"\d{4}-\d{2}").all(), True)
 
    def test_sorted_by_asset_then_date(self):
        df = load_data(str(self.dir))
        self.assertTrue(df.equals(df.sort_values([ASSET, DATE]).reset_index(drop=True)))
 
 
@unittest.skipUnless(HAS_REAL, "실제 데이터 없음 (data/raw에 CSV 18개 필요)")
class TestRealData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_data(str(REAL_DIR))
 
    def test_shape(self):
        self.assertEqual(self.df[ASSET].nunique(), 1086)
        self.assertEqual(self.df[DATE].nunique(), 264)          # warmup 12 + train 252
        self.assertEqual(len(self.df), 1086 * 264)
 
    def test_required_columns_on_real_data(self):
        for col in ["date", "asset_id", "target"]:
            self.assertIn(col, self.df.columns)
 
    def test_asset_id_format_allows_letters(self):
        self.assertTrue(self.df[ASSET].str.fullmatch(r"[0-9A-Z]{6}").all())
 
    def test_test_period_excluded_by_default(self):
        self.assertTrue((self.df[DATE] <= "2021-12").all())
        self.assertNotIn("test", set(self.df[PERIOD]))
 
    def test_no_calendar_gaps_so_shift1_means_previous_month(self):
        m = _month_no(self.df[DATE])
        steps = m.groupby(self.df[ASSET]).diff().dropna()
        self.assertTrue((steps == 1).all())
 
    def test_spot_check_against_raw_csv(self):
        raw = pd.read_csv(REAL_DIR / "train_2001_2021__adjusted_monthly_return.csv",
                          dtype={"month": str}).set_index("month")
        checked = 0
        for month, code in [("2001-09", "000020"), ("2010-06", "000020"), ("2021-12", "000020")]:
            expect = raw.loc[month, code]
            got = self.df[(self.df[DATE] == month) & (self.df[ASSET] == code)][TARGET].iloc[0]
            self.assertTrue((np.isnan(expect) and np.isnan(got)) or expect == got)
            checked += 1
        self.assertEqual(checked, 3)
 
    def test_mcap_equals_price_times_shares(self):
        d = self.df.dropna(subset=["raw_price", "raw_shares", "raw_mcap"])
        rel = ((d["raw_mcap"] - d["raw_price"] * d["raw_shares"]).abs() / d["raw_mcap"]).max()
        self.assertLess(rel, 1e-3)
 
 
if __name__ == "__main__":
    unittest.main()