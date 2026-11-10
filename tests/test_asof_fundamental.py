import unittest

import numpy as np
import pandas as pd

from src.asof import asof_to_panel, first_usable_month, impute_available_at
from src.config import PipelineConfig
from src.factors.fundamental import build_fundamental_factors, prepare_fundamentals, ttm_flow
from src.factors.registry import ExternalData
from src.schema import month_no
from tests.helpers import make_panel, row


def mn(s):
    return int(month_no(pd.Series([s])).iloc[0])


class TestAsOf(unittest.TestCase):
    def test_first_usable_month_mid_and_month_end(self):
        d = pd.Series(pd.to_datetime(["2020-01-15", "2020-01-31"]))
        got = first_usable_month(d, PipelineConfig()).tolist()
        self.assertEqual(got, [mn("2020-02"), mn("2020-03")])     # 월말 당일은 한 달 더 미룸
        got = first_usable_month(d, PipelineConfig(month_end_shift=False)).tolist()
        self.assertEqual(got, [mn("2020-02"), mn("2020-02")])

    def test_impute_available_at(self):
        df = pd.DataFrame({"period_end": ["2020-03-31", "2020-12-31"], "fiscal_quarter": [1, 4],
                           "available_at": [None, None]})
        out = impute_available_at(df, PipelineConfig())
        self.assertEqual(out["available_at"].dt.strftime("%Y-%m-%d").tolist(), ["2020-05-15", "2021-03-31"])
        self.assertTrue(out["available_imputed"].all())

    def test_asof_boundary_and_stale_and_out_of_order(self):
        p = make_panel({"000020": [0.0] * 30}, start="2019-01")
        rec = pd.DataFrame({
            "asset_id": ["000020"] * 3,
            "period_end": pd.to_datetime(["2019-03-31", "2019-06-30", "2018-12-31"]),
            "value": [1.0, 2.0, 99.0],
            "usable_month": [mn("2019-06"), mn("2019-09"), mn("2019-10")],   # 마지막은 오래된 기간의 지연 공시
        })
        s = asof_to_panel(p, rec, config=PipelineConfig(max_fundamental_age_months=12))
        get = lambda m: s[p["date"] == m].iloc[0]
        self.assertTrue(np.isnan(get("2019-05")))
        self.assertEqual(get("2019-06"), 1.0)
        self.assertEqual(get("2019-09"), 2.0)
        self.assertEqual(get("2019-10"), 2.0)                     # 오래된 기간이 덮어쓰지 않음
        self.assertTrue(np.isnan(get("2020-07")))                 # 2019-06 기준 13개월 > 12


def fund_rows(rows):
    return pd.DataFrame(rows, columns=["asset_id", "fiscal_year", "fiscal_quarter", "period_end",
                                       "item", "value", "is_cumulative", "basis", "available_at"])


class TestFundamental(unittest.TestCase):
    def test_ttm_from_cumulative(self):
        rows = []
        for fy, cums in ((2019, [10, 25, 45, 70]), (2020, [20, 40, 60, 80])):
            for q, v in enumerate(cums, 1):
                pe = (pd.Timestamp(fy, 3 * q, 1) + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d")
                rows.append(("000020", fy, q, pe, "ni_parent", v, True, "consolidated", None))
        t = ttm_flow(prepare_fundamentals(fund_rows(rows)))
        got = dict(zip(t["period_end"].dt.strftime("%Y-%m"), t["value"]))
        self.assertEqual(got["2019-12"], 70)                       # 연간
        self.assertEqual(got["2020-03"], 20 + 70 - 10)             # 80
        self.assertEqual(got["2020-09"], 60 + 70 - 45)             # 85
        self.assertNotIn("2019-03", got)                           # 전년 자료 없음

    def test_discrete_quarters_converted_to_cumulative(self):
        rows = []
        for fy in (2019, 2020):
            for q in range(1, 5):
                pe = (pd.Timestamp(fy, 3 * q, 1) + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d")
                rows.append(("000020", fy, q, pe, "ni_parent", 10.0 * q, False, "consolidated", None))
        t = ttm_flow(prepare_fundamentals(fund_rows(rows)))
        self.assertTrue(np.allclose(t["value"], 100.0))            # 10+20+30+40

    def test_basis_preference_and_first_vintage(self):
        rows = [("000020", 2020, 4, "2020-12-31", "equity_parent", 5.0, False, "separate", "2021-03-10"),
                ("000020", 2020, 4, "2020-12-31", "equity_parent", 7.0, False, "consolidated", "2021-03-10"),
                ("000020", 2020, 4, "2020-12-31", "equity_parent", 9.0, False, "consolidated", "2021-05-10")]
        f = prepare_fundamentals(fund_rows(rows))
        self.assertEqual(f["value"].tolist(), [7.0])               # 연결 우선, 최초 공시본


class TestFundamentalNegative(unittest.TestCase):
    def test_values(self):
        rows = []
        for fy, eq in ((2019, 100.0), (2020, -10.0)):
            rows.append(("000020", fy, 4, f"{fy}-12-31", "equity_parent", eq, False, "consolidated", f"{fy + 1}-03-15"))
            rows.append(("000020", fy, 4, f"{fy}-12-31", "ni_parent", 20.0, True, "consolidated", f"{fy + 1}-03-15"))
        p = make_panel({"000020": [0.0] * 36}, start="2019-01", mcap={"000020": [1000.0] * 36})
        f = build_fundamental_factors(p, ExternalData(fundamentals=fund_rows(rows)), PipelineConfig())
        f["date"] = p["date"]
        r = lambda m: row(f.assign(asset_id="000020"), "000020", m)
        self.assertTrue(np.isnan(r("2020-03")["BM"]))              # 3/15 공시 -> 4월부터 사용
        self.assertAlmostEqual(r("2020-04")["BM"], 0.1)
        self.assertAlmostEqual(r("2020-04")["EP"], 0.02)
        self.assertTrue(np.isnan(r("2020-04")["ROE"]))             # 전년 동기 자본 없음
        self.assertTrue(np.isnan(r("2021-04")["BM"]))              # 자본 음수 -> NaN (DRAFT 정책)
        self.assertAlmostEqual(r("2021-04")["ROE"], 20.0 / 45.0)   # 평균자본 (100-10)/2


if __name__ == "__main__":
    unittest.main()


class TestFiscalYearChange(unittest.TestCase):
    def test_same_label_different_period_end_both_kept(self):
        rows = [("000020", 2013, 4, "2013-03-31", "equity_parent", 5.0, False, "consolidated", "2013-06-12"),
                ("000020", 2013, 4, "2013-12-31", "equity_parent", 6.0, False, "consolidated", "2014-03-06")]
        f = prepare_fundamentals(fund_rows(rows))
        self.assertEqual(sorted(f["value"].tolist()), [5.0, 6.0])
