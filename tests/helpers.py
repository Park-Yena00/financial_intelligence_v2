"""테스트용 작은 panel 생성 헬퍼."""
import numpy as np
import pandas as pd

from src.data_loader import BASE_COLUMNS


def make_panel(returns: dict, start: str = "2000-01", mcap: dict | None = None, shares: dict | None = None):
    """returns: {asset_id: [월별 수익률...]} -> load_data()와 같은 형식의 panel."""
    rows = []
    for a, rs in returns.items():
        months = pd.period_range(start, periods=len(rs), freq="M").astype(str)
        for i, (m, r) in enumerate(zip(months, rs)):
            mc = (mcap or {}).get(a, [1e9 * (i + 1)] * len(rs))[i]
            sh = (shares or {}).get(a, [1e6] * len(rs))[i]
            rows.append((m, a, r, mc / sh if sh else np.nan, sh, mc,
                         "warmup" if m < "2001-01" else ("train" if m < "2022-01" else "test")))
    df = pd.DataFrame(rows, columns=BASE_COLUMNS)
    return df.sort_values(["asset_id", "date"]).reset_index(drop=True)


def row(df, asset, date):
    return df[(df["asset_id"] == asset) & (df["date"] == date)].iloc[0]
