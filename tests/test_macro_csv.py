"""팀 수집 거시 CSV 변환(src.ingest.macro_csv) 테스트."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import macro_changes
from src.data_loader import build_macro_standard as build


def _write(tmp: Path, month_end_day: int = 31):
    rate = pd.DataFrame({"년월": ["2001-01", "2001-02", "2001-03"],
                         "기준일": [f"2001-01-{month_end_day}", "2001-02-28", "2001-03-30"],
                         "월말값": [5.94, 5.68, 5.70], "월평균": [6.4, 5.7, 5.68]})
    wti = pd.DataFrame({"월": ["2001-01", "2001-02", "2001-03"],
                        "월말기준일": ["2001-01-31", "2001-02-28", "2001-03-30"],
                        "WTI_말일": [28.62, 27.35, 26.37], "WTI_월평균": [29.6, 29.6, 27.2]})
    fx = ('﻿,월평균,말일\n변환,원자료,원자료\n2001-01,"1,272.82","1,265.50"\n'
          '2001-02,"1,252.44","1,245.70"\n2001-03,"1,288.43","1,328.00"\n')
    rate.to_csv(tmp / "rate.csv", index=False, encoding="utf-8-sig")
    wti.to_csv(tmp / "wti.csv", index=False, encoding="utf-8-sig")
    (tmp / "fx.csv").write_text(fx, encoding="utf-8")
    return tmp / "rate.csv", tmp / "wti.csv", tmp / "fx.csv"


class TestMacroCsv(unittest.TestCase):
    def test_month_end_levels_and_changes(self):
        with tempfile.TemporaryDirectory() as d:
            r, w, f = _write(Path(d))
            df = build(r, w, f, level="end")
            self.assertEqual(list(df.columns), ["date", "cd91", "usdkrw", "wti"])
            self.assertAlmostEqual(df.loc[2, "usdkrw"], 1328.0)          # 천 단위 쉼표 처리, 말일 열
            ch = macro_changes(df)
            self.assertAlmostEqual(ch["cd91"].iloc[1], 5.68 - 5.94)     # %p 차분
            self.assertAlmostEqual(ch["wti"].iloc[2], np.log(26.37 / 27.35))
            self.assertTrue(np.isnan(ch["cd91"].iloc[0]))               # 첫 달 변화량 없음

    def test_rejects_non_month_end_dates(self):
        with tempfile.TemporaryDirectory() as d:
            r, w, f = _write(Path(d), month_end_day=15)
            with self.assertRaises(ValueError):
                build(r, w, f)


if __name__ == "__main__":
    unittest.main()
