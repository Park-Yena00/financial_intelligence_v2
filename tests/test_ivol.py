"""IVOL(고유변동성) 계산 규칙 검증."""
import unittest

import numpy as np
import pandas as pd

from src.factors.ivol import build_ivol
from src.factors.registry import ExternalData
from src.ingest.ivol_build import monthly_ivol


def _data(n_days=60, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-04", periods=n_days)
    mkt, smb, hml = (pd.Series(rng.normal(0, 1, n_days), idx) for _ in range(3))
    rf = pd.Series(3.0, idx)                                   # 연 3%
    eps = rng.normal(0, 2, n_days)
    rf_d = 3.0 / 100 / 252
    r = (rf_d + 0.001 + 1.2 * (mkt / 100 - rf_d) + 0.5 * smb / 100 - 0.3 * hml / 100 + eps / 100) * 100
    ret = pd.DataFrame({"A000010": r, "A000020": r * np.nan}, index=idx)
    return ret, mkt, smb, hml, rf


class TestIvol(unittest.TestCase):
    def test_matches_manual_ols_residual_sd(self):
        ret, mkt, smb, hml, rf = _data()
        out = monthly_ivol(ret, mkt, smb, hml, rf).set_index(["date", "code"])
        m = ret.index.to_period("M") == pd.Period("2010-02")
        rf_d = rf[m] / 100 / 252
        X = np.column_stack([np.ones(m.sum()), mkt[m] / 100 - rf_d, smb[m] / 100, hml[m] / 100])
        y = ret.loc[m, "A000010"] / 100 - rf_d
        e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        self.assertAlmostEqual(out.loc[("2010-02", "A000010"), "ivol"], np.std(e, ddof=1), places=12)
        self.assertNotIn(("2010-02", "A000020"), out.index)              # 관측 없음 -> 결측

    def test_min_obs_and_nontrading_days_excluded(self):
        ret, mkt, smb, hml, rf = _data()
        traded = ret.notna()
        jan = np.asarray(ret.index.to_period("M") == pd.Period("2010-01"))
        traded.loc[ret.index[jan][:3], "A000010"] = False            # 1월 거래일 3일 정지
        out = monthly_ivol(ret, mkt, smb, hml, rf, traded=traded).set_index(["date", "code"])
        self.assertEqual(out.loc[("2010-01", "A000010"), "n_obs"], jan.sum() - 3)
        self.assertNotIn(("2010-01", "A000010"), monthly_ivol(ret, mkt, smb, hml, rf, traded=traded,
                                                              min_obs=jan.sum()).set_index(["date", "code"]).index)

    def test_attached_to_next_month(self):
        panel = pd.DataFrame({"date": ["2010-02", "2010-03"], "asset_id": ["000010", "000010"]})
        ext = ExternalData(extra={"ivol_monthly": pd.DataFrame({"date": ["2010-02"], "asset_id": ["000010"],
                                                                "ivol": [0.02]})})
        f = build_ivol(panel, ext)["IVOL"]
        self.assertTrue(np.isnan(f.iloc[0]))
        self.assertAlmostEqual(f.iloc[1], 0.02)

    def test_default_rule_requires_volume(self):
        """확정 규칙(2026-11-12): 거래량 0인 날 제외가 기본이며, 거래량 자료 없이는 실행되지 않는다."""
        from src.ingest.ivol_build import build
        with self.assertRaises(ValueError):
            build("없는_폴더", volume_dir=None)

    def test_rf_must_be_cd(self):
        """확정 기준(2026-11-12): 무위험수익률은 CD 91일물. CP 등은 비교용 플래그 없이는 중단."""
        from src.ingest.ivol_build import check_rf_item
        check_rf_item("시장금리:CD유통수익률(91)(%)")
        with self.assertRaises(ValueError):
            check_rf_item("시장금리:CP(91일)(%)")
        check_rf_item("시장금리:CP(91일)(%)", allow_non_cd=True)


if __name__ == "__main__":
    unittest.main()
