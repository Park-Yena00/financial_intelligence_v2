"""2026 추가 평가용 추가 파일 접두사 (TEAM08_EXTRA_PREFIXES) 읽기 시험 — 합성 자료."""
import pandas as pd

from src import data_loader as dl


def _write(d, prefix, months, codes, with_ret=True):
    for var in dl.VARIABLES:
        if var == "adjusted_monthly_return" and not with_ret:
            continue
        df = pd.DataFrame(1.0, index=pd.Index(months, name="month"), columns=codes)
        df.to_csv(d / f"{prefix}__{var}.csv")


def test_extra_prefix_without_returns(tmp_path, monkeypatch):
    codes = ["000001", "000002"]
    _write(tmp_path, "warmup_2000", ["2000-12"], codes)
    _write(tmp_path, "train_2001_2021", ["2021-12"], codes)
    _write(tmp_path, "test_2022_2025", ["2025-12"], codes)
    _write(tmp_path, "extra_2026", ["2026-01", "2026-02"], codes + ["000003"], with_ret=False)
    monkeypatch.setenv(dl.EXTRA_ENV, "extra_2026")
    df = dl.load_data(str(tmp_path), include_test=True)
    x = df[df["date"] >= "2026-01"]
    assert len(x) == 6 and x["target"].isna().all() and x["raw_mcap"].notna().all()
    assert set(x["period"]) == {"test"}
    df0 = dl.load_data(str(tmp_path), include_test=False)          # Test 미개방이면 추가 파일도 읽지 않음
    assert df0["date"].max() == "2021-12"
