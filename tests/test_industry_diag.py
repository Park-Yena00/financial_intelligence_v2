import numpy as np
import pandas as pd

from src.industry_diag import _grp_pct, clean_label, label_panel, merge_small


def test_label_uses_previous_month_end():
    w = pd.DataFrame({"A000001": ["코스피 화학", "코스피 금융"]}, index=pd.to_datetime(["2020-11-30", "2020-12-30"]))
    L = label_panel(w)
    assert L.set_index("date").loc["2021-01", "ind"] == "금융"      # 2020-12 말 업종 → 2021-01 행
    assert L.set_index("date").loc["2020-12", "ind"] == "화학"
    assert set(L["asset_id"]) == {"000001"}


def test_clean_label():
    assert clean_label("코스닥 제약") == "제약" and clean_label("코스피 은행(단절)") == "금융" and clean_label(None) is None


def test_group_pct_and_merge():
    g = np.array(["a", "a", "a", "b"], dtype=object)
    p = _grp_pct(np.array([3.0, 1.0, 2.0, 9.0]), g)
    assert np.allclose(p, [1.0, 0.0, 0.5, 0.5])
    assert list(merge_small(g, 2)) == ["a", "a", "a", "__small__"]
