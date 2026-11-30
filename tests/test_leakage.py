"""누수 검사: 등록된 '모든' 팩터에 대해, T월 이후 정보를 바꿔도 T월 이하 행의 feature가 그대로인지 확인.

새 팩터를 레지스트리에 등록하면 자동으로 검사 대상이 된다.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import impute_available_at
from src.data_loader import DEFAULT_CONFIG, PipelineConfig
from src.data_loader import load_data
from src.features import REGISTRY
from src.data_loader import ExternalData
from src.features import build_feature_table
from src.data_loader import BASE_PREFIX, DATE, RANK_PREFIX, RAW_MCAP, RAW_PREFIX, RAW_PRICE, RAW_SHARES, TARGET
from src.data_loader import make_external, write_raw_dir

T = "2003-06"


def perturb(panel: pd.DataFrame, ext: ExternalData, seed=99):
    rng = np.random.default_rng(seed)
    p = panel.copy()
    future = p[DATE] >= T
    for c in (TARGET, RAW_PRICE, RAW_SHARES, RAW_MCAP):
        p.loc[future, c] = p.loc[future, c] * rng.uniform(0.2, 3.0, future.sum())
    cut = pd.Timestamp(T + "-01")
    fund = impute_available_at(ext.fundamentals, DEFAULT_CONFIG)
    fund["available_imputed"] = False
    f_future = fund["available_at"] >= cut
    fund.loc[f_future, "value"] = fund.loc[f_future, "value"] * rng.uniform(-3, 3, f_future.sum())
    fund = fund.drop(columns="available_imputed")
    daily = ext.daily.copy()
    d_future = pd.to_datetime(daily["date"]) >= cut
    daily.loc[d_future, "ret"] = rng.normal(0, 0.2, d_future.sum())
    daily.loc[d_future, "volume"] = rng.integers(1, 10**7, d_future.sum())
    market = ext.market_daily.copy()
    m_future = pd.to_datetime(market["date"]) >= cut
    market.loc[m_future, "mkt_ret"] = rng.normal(0, 0.2, m_future.sum())
    macro = ext.macro.copy()
    mf = macro["date"] >= T
    for c in ("cd91", "usdkrw", "wti"):
        macro.loc[mf, c] = macro.loc[mf, c] * rng.uniform(0.5, 2, mf.sum())
    disc = ext.extra["disclosure"].copy()
    df_ = pd.to_datetime(disc["available_at"]) >= cut
    disc.loc[df_, "value"] = rng.integers(0, 5, df_.sum()).astype(float) + 10
    beta = ext.extra["beta_monthly"].copy()
    bf = beta["date"] >= T
    beta.loc[bf, "beta"] = rng.normal(1, 1, bf.sum())
    ivol = ext.extra["ivol_monthly"].copy()
    vf = ivol["date"] >= T
    ivol.loc[vf, "ivol"] = rng.uniform(0.001, 0.1, vf.sum())
    return p, ExternalData(fundamentals=fund, daily=daily, market_daily=market, macro=macro,
                           extra={"beta_monthly": beta, "ivol_monthly": ivol, "disclosure": disc}), \
        ExternalData(fundamentals=impute_available_at(ext.fundamentals, DEFAULT_CONFIG).drop(columns="available_imputed"),
                     daily=ext.daily, market_daily=ext.market_daily, macro=ext.macro,
                     extra=dict(ext.extra))


class TestNoLookAhead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        panel = load_data(str(write_raw_dir(Path(tmp.name), n_assets=12, include_test=False)))
        panel = panel[panel[DATE] <= "2004-12"].reset_index(drop=True)
        ext = make_external(panel, daily_end="2004-12-31")
        p2, ext2, ext1 = perturb(panel, ext)
        allf = list(REGISTRY)                          # aux 포함 등록 팩터 전부
        cfg = PipelineConfig(disclosure_available_from="2000-01")   # 합성 기간(2000~2004)에도 공시 팩터 계산
        cls.a, _ = build_feature_table(panel, ext1, factors=allf, config=cfg, verbose=False)
        cls.b, _ = build_feature_table(p2, ext2, factors=allf, config=cfg, verbose=False)

    def test_all_registered_factors_computed(self):
        for f in REGISTRY:
            self.assertIn(BASE_PREFIX + f, self.a.columns)

    def test_features_up_to_T_unchanged(self):
        upto = self.a[DATE] <= T
        for f in REGISTRY:
            for pre in (BASE_PREFIX, RAW_PREFIX, RANK_PREFIX):
                c = pre + f
                pd.testing.assert_series_equal(self.a.loc[upto, c], self.b.loc[upto, c], check_names=False,
                                               obj=f"{c} (T={T} 이하 행)")

    def test_perturbation_actually_changes_later_rows(self):
        later = self.a[DATE] > T
        changed = [f for f in REGISTRY
                   if not np.allclose(self.a.loc[later, BASE_PREFIX + f].fillna(0),
                                      self.b.loc[later, BASE_PREFIX + f].fillna(0))]
        self.assertGreaterEqual(len(changed), len(REGISTRY) - 1)   # 검사가 헛돌지 않는지 확인


if __name__ == "__main__":
    unittest.main()
