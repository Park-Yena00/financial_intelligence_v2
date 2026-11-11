"""실제 DataGuide 추출본 형식을 흉내 낸 작은 자료로 파서 규칙 검증."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.factors.fundamental import prepare_fundamentals, ttm_flow
from src.ingest.dataguide_build import (_quarter_frame, adjusted_daily_return, fiscal_year_end_from_lag,
                                        fiscal_year_end_months, fundamentals_standard, limit_hits,
                                        read_dataguide_sheet)


def frame(d, idx):
    return pd.DataFrame(d, index=pd.to_datetime(idx))


class TestDaily(unittest.TestCase):
    def test_limit_hit_requires_equality(self):
        idx = ["2002-01-11", "2002-01-14", "2002-01-15"]
        close = frame({"A1": [460, 4120, 4735]}, idx)
        upper = frame({"A1": [0, 529, 4735]}, idx)          # 거래정지 0, 재상장일 갱신 안 된 상한가, 정상 상한가
        lower = frame({"A1": [0, 391, 3505]}, idx)
        up, down = limit_hits(close, upper, lower)
        self.assertEqual(up["A1"].tolist(), [False, False, True])
        self.assertFalse(down.values.any())

    def test_split_via_base_price_and_reverse_split_via_shares(self):
        idx = ["2018-05-03", "2018-05-04", "2002-01-11", "2002-01-14"]
        close = frame({"S": [2650000, 51900, np.nan, np.nan], "R": [np.nan, np.nan, 460, 4120]}, idx)
        upper = frame({"S": [3445000, 68900, np.nan, np.nan], "R": [np.nan, np.nan, 529, 529]}, idx)
        lower = frame({"S": [1855000, 37100, np.nan, np.nan], "R": [np.nan, np.nan, 391, 391]}, idx)
        shares = frame({"S": [1e8, 5e9, np.nan, np.nan], "R": [np.nan, np.nan, 10786206, 1077580]}, idx)
        r, ev = adjusted_daily_return(close, upper, lower, shares=shares)
        self.assertAlmostEqual(r.loc["2018-05-04", "S"], 51900 / 53000 - 1)
        k = 1077580 / 10786206
        self.assertAlmostEqual(r.loc["2002-01-14", "R"], 4120 * k / 460 - 1)
        self.assertTrue(ev.loc["2018-05-04", "S"] and ev.loc["2002-01-14", "R"])


class TestFundamentals(unittest.TestCase):
    def setUp(self):
        months = pd.date_range("2009-01-31", "2011-12-31", freq="ME")
        # 3월 결산 기업: 분기 = 4~6, 7~9, 10~12, 1~3월. 각 분기 값 = 분기 번호 x 10
        q_of = lambda m: ((m.month - 4) % 12) // 3          # 0..3
        fy_of = lambda m: m.year + (1 if m.month >= 4 else 0)
        self.ni = pd.DataFrame({"A1": [10.0 * (q_of(m) + 1) + fy_of(m) % 10 for m in months]}, index=months)
        q_end = lambda m: (pd.Period(m, "M") + (2 - (m.month - 4) % 3)).to_timestamp(how="end").normalize()
        self.av = pd.DataFrame({"A1": [float((q_end(m) + pd.Timedelta(days=40)).strftime("%Y%m%d")) for m in months]},
                               index=months)
        self.eq = pd.DataFrame({"A1": [1000.0 * fy_of(m) for m in months]}, index=months)

    def test_fiscal_year_end_detected(self):
        self.assertEqual(fiscal_year_end_months(self.eq), {"A1": 3})

    def test_quarters_follow_march_fiscal_year(self):
        rec, st = _quarter_frame(self.ni, self.av, "ni_parent", 1.0, annual=False, fy_end_month={"A1": 3})
        r = rec.set_index("period_end")
        self.assertEqual(r.loc["2010-03-31", "fiscal_quarter"], 4)
        self.assertEqual(r.loc["2010-03-31", "fiscal_year"], 2010)
        self.assertEqual(r.loc["2010-06-30", "fiscal_quarter"], 1)
        self.assertEqual(r.loc["2010-06-30", "fiscal_year"], 2011)
        self.assertEqual(r.loc["2010-06-30", "available_at"], "2010-08-09")
        self.assertEqual(st["irregular_period_end"], 0)

    def test_annual_equity_uses_value_runs_and_year_end_availability(self):
        rec, _ = _quarter_frame(self.eq, self.av, "equity_parent", 1.0, annual=True)
        r = rec.set_index("period_end")
        self.assertIn("2010-03-31", r.index)
        self.assertEqual(r.loc["2010-03-31", "available_at"], "2010-05-10")   # 결산월 행의 발표일
        self.assertNotIn("2009-06-30", r.index)                               # 분기 발표일로 쪼개지지 않음

    def test_ttm_from_discrete_quarters(self):
        rec, _ = _quarter_frame(self.ni, self.av, "ni_parent", 1.0, annual=False, fy_end_month={"A1": 3})
        rec["asset_id"] = "000001"
        t = ttm_flow(prepare_fundamentals(rec)).set_index("period_end")
        q = rec.set_index("period_end")["value"]
        exp = q.loc[["2009-06-30", "2009-09-30", "2009-12-31", "2010-03-31"]].sum()
        self.assertAlmostEqual(t.loc[pd.Timestamp("2010-03-31"), "value"], exp)


class TestQuarterlyEquity(unittest.TestCase):
    """EquityAll(주재무제표, 집계주기 3 = 분기 말 잔액) 처리."""

    def setUp(self):
        months = pd.date_range("2009-01-31", "2011-12-31", freq="ME")
        q_end = lambda m: pd.Period(m, "Q").end_time.normalize()
        # 12월 결산: 4분기(12월 말) 발표 90일, 나머지 45일
        lag = lambda m: 88 if q_end(m).month == 12 else 44
        self.av = pd.DataFrame({"A1": [float((q_end(m) + pd.Timedelta(days=lag(m))).strftime("%Y%m%d")) for m in months]},
                               index=months)
        self.eq = pd.DataFrame({"A1": [100.0 + pd.Period(m, "Q").ordinal for m in months]}, index=months)
        self.ni = pd.DataFrame({"A1": [1.0 + pd.Period(m, "Q").quarter for m in months]}, index=months)

    def test_fiscal_year_end_from_report_lag(self):
        self.assertEqual(fiscal_year_end_from_lag(self.eq, self.av), {"A1": 12})

    def test_quarterly_equity_records_each_quarter(self):
        f, st = fundamentals_standard(self.ni, self.av, self.eq, self.av, equity_annual=False)
        e = f[f["item"] == "equity_parent"].set_index("period_end")
        self.assertEqual(st["equity_periodicity"], "quarterly")
        self.assertEqual(len(e), 12)                                      # 3년 x 4분기
        self.assertEqual(e.loc["2010-06-30", "fiscal_quarter"], 2)
        self.assertEqual(e.loc["2010-12-31", "fiscal_quarter"], 4)
        self.assertEqual(e.loc["2010-06-30", "available_at"], "2010-08-13")
        self.assertTrue((e["basis"] == "primary").all())
        self.assertTrue((f[f["item"] == "ni_parent"]["basis"] == "primary").all())

    def test_roe_denominator_uses_quarter_four_quarters_ago(self):
        from src.factors.fundamental import stock_item
        f, _ = fundamentals_standard(self.ni, self.av, self.eq, self.av, equity_annual=False)
        f["asset_id"] = "000001"
        avg = stock_item(prepare_fundamentals(f), "equity_parent", average_with_year_ago=True).set_index("period_end")
        e = f[f["item"] == "equity_parent"].set_index("period_end")["value"]
        self.assertAlmostEqual(avg.loc[pd.Timestamp("2010-06-30"), "value"],
                               (e.loc["2010-06-30"] + e.loc["2009-06-30"]) / 2)


class TestReader(unittest.TestCase):
    def test_reads_fullest_sheet(self):
        import openpyxl
        wb = openpyxl.Workbook()
        ws1 = wb.active
        ws1.title = "Sheet1"
        ws2 = wb.create_sheet("Sheet3")
        for ws, codes in ((ws1, ["A005930"]), (ws2, ["A005930", "A000660"])):
            ws.append(["Refresh", "Last Updated"])
            ws.append(["기간", 20000101, 20251231])
            ws.append(["코드", *codes])
            ws.append(["코드명", *["x"] * len(codes)])
            ws.append(["아이템코드", *["S41000060F"] * len(codes)])
            ws.append(["아이템명", *["종가(원)"] * len(codes)])
            ws.append(["집계주기", *["일간"] * len(codes)])
            ws.append([pd.Timestamp("2000-01-04").to_pydatetime(), *[100] * len(codes)])
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "x.xlsx"
            wb.save(p)
            meta, v = read_dataguide_sheet(p)
        self.assertEqual(meta["sheet"], "Sheet3")
        self.assertEqual(list(v.columns), ["A005930", "A000660"])


if __name__ == "__main__":
    unittest.main()
