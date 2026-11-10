"""Point-in-time(as-of) 결합.

규칙 (중간보고서 2절)
- 회계기간 말은 공개일이 아니다. available_at(최초 공시일) 기준으로만 사용한다.
- 행 t(예측 대상 월)에는 available_at <= t-1월 말 인 정보만 붙는다.
  => '처음 사용할 수 있는 target 월' = available_at의 월 + 1
- 날짜만 있는 자료가 월말 당일 공개되면 포함 여부가 불확실하므로 한 달 더 미룬다(month_end_shift).
- available_at이 없으면 회계기간 말 + 보수적 지연(분기 45일, 연간 90일; DRAFT)으로 대체하고 플래그를 남긴다.
- 정정공시는 원래 공개일로 소급 적용하지 않는다. 이 모듈은 레코드별 available_at만 믿는다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG, PipelineConfig
from src.schema import ASSET, DATE, month_no


def impute_available_at(df: pd.DataFrame, config: PipelineConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    """available_at 결측을 보수적 지연으로 채우고 available_imputed 플래그를 추가한다."""
    out = df.copy()
    avail = pd.to_datetime(out["available_at"], errors="coerce")
    period_end = pd.to_datetime(out["period_end"])
    annual = out["fiscal_quarter"].astype(int).to_numpy() == 4
    # 연간: 결산일 + N일을 '그 달 말'로 맞춰 윤년 여부에 따라 사용 시작월이 달라지지 않게 한다
    fb_annual = (period_end + pd.to_timedelta(config.fallback_lag_days_annual, unit="D")) + pd.offsets.MonthEnd(0)
    fb_quarter = period_end + pd.to_timedelta(config.fallback_lag_days_quarter, unit="D")
    fallback = fb_annual.where(annual, fb_quarter)
    out["available_imputed"] = avail.isna()
    out["available_at"] = avail.fillna(fallback)
    out["period_end"] = period_end
    return out


def first_usable_month(available_at: pd.Series, config: PipelineConfig = DEFAULT_CONFIG) -> pd.Series:
    """available_at -> 그 정보를 처음 쓸 수 있는 target 월 번호(month_no)."""
    d = pd.to_datetime(available_at)
    m = month_no(d.dt.strftime("%Y-%m")) + 1
    if config.month_end_shift:
        m = m + d.dt.is_month_end.astype(int)
    return m


def asof_to_panel(
    panel: pd.DataFrame,
    records: pd.DataFrame,
    value_col: str = "value",
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
    max_age_months: int | None = None,
) -> pd.Series:
    """레코드(asset_id, usable_month, period_end, value)를 panel 행(asset_id, date=t)에 as-of 결합.

    - usable_month <= t 인 레코드 중 '회계기간이 가장 최근'인 값을 쓴다.
      (오래된 기간의 지연 공시가 더 최신 기간 값을 덮어쓰지 않도록, 기간이 역행하는 레코드는 버린다)
    - max_age_months: t - (회계기간 말 월) 이 이보다 크면 NaN.
    """
    if max_age_months is None:
        max_age_months = config.max_fundamental_age_months
    rec = records[[ASSET, "usable_month", "period_end", value_col]].copy()
    rec["pe_no"] = month_no(pd.to_datetime(rec["period_end"]).dt.strftime("%Y-%m"))
    rec = rec.sort_values([ASSET, "usable_month", "pe_no"])
    running_max = rec.groupby(ASSET)["pe_no"].cummax()
    rec = rec[rec["pe_no"] >= running_max]
    rec = rec.drop_duplicates([ASSET, "usable_month"], keep="last")
    rec = rec.rename(columns={value_col: "_v"}).sort_values("usable_month")
    rec["usable_month"] = rec["usable_month"].astype("int64")

    left = pd.DataFrame({ASSET: panel[ASSET].values, "t_no": month_no(panel[DATE]).values.astype("int64"),
                         "_row": np.arange(len(panel))}).sort_values("t_no")
    merged = pd.merge_asof(left, rec[[ASSET, "usable_month", "pe_no", "_v"]],
                           left_on="t_no", right_on="usable_month", by=ASSET, direction="backward")
    too_old = (merged["t_no"] - merged["pe_no"]) > max_age_months
    merged.loc[too_old, "_v"] = np.nan
    merged = merged.sort_values("_row")
    return pd.Series(merged["_v"].to_numpy(dtype="float64"), index=panel.index)
