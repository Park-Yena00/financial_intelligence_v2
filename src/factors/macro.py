"""거시 노출 팩터 (부록 A2).

X_Exp_{i,t} = ΔX_{t-1} × β^X_{i,t-1}
- ΔIR_m  = IR_m - IR_{m-1}           (CD 91일물, %p)
- ΔFX_m  = ln(FX_m / FX_{m-1})        (원/달러)
- ΔOil_m = ln(WTI_m / WTI_{m-1})
- β^X_{i,m}: 월 m까지 macro_beta_window_months 개월의 월별 조정수익률 r_i를 ΔX에 단순회귀한 기울기
  (최소 macro_beta_min_months 개월). β와 ΔX 모두 t-1월 말까지 관측 가능.

주의: ΔX_{t-1}은 같은 달 모든 종목에 공통이므로 월별 횡단면 Rank는 β의 순위(ΔX<0이면 역순)와 같다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG, PipelineConfig
from src.schema import ASSET, DATE, TARGET, month_from_no, month_no, require_columns

MACRO_FACTORS = {"IR_EXP": "cd91", "FX_EXP": "usdkrw", "OIL_EXP": "wti"}


def macro_changes(macro: pd.DataFrame) -> pd.DataFrame:
    """월말 수준 -> 월별 변화. index = month_no (월 공백은 NaN으로 남김)."""
    require_columns(macro, ["date", "cd91", "usdkrw", "wti"], "macro")
    m = macro.copy()
    m["m_no"] = month_no(m["date"].astype(str).str[:7])
    if m["m_no"].duplicated().any():
        raise ValueError("macro: 월 중복이 있습니다. 월말 값 한 행만 남기세요.")
    m = m.set_index("m_no").sort_index()
    m = m.reindex(range(m.index.min(), m.index.max() + 1))
    lvl = m[["cd91", "usdkrw", "wti"]].apply(pd.to_numeric, errors="coerce")
    return pd.DataFrame({
        "cd91": lvl["cd91"].diff(),
        "usdkrw": np.log(lvl["usdkrw"]).diff(),
        "wti": np.log(lvl["wti"]).diff(),
    })


def build_macro_factors(panel: pd.DataFrame, external, config: PipelineConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    chg = macro_changes(external.macro)
    t_no = month_no(panel[DATE])
    asset = panel[ASSET].values
    r = panel[TARGET]
    out = pd.DataFrame(index=panel.index)
    w, k = config.macro_beta_window_months, config.macro_beta_min_months
    for name, col in MACRO_FACTORS.items():
        x = pd.Series(t_no.map(chg[col]).values, index=panel.index)   # 같은 월 m의 ΔX_m
        ok = x.notna() & r.notna()
        xs, ys = x.where(ok), r.where(ok)
        parts = pd.DataFrame({"n": ok.astype(float), "sx": xs.fillna(0), "sy": ys.fillna(0),
                              "sxy": (xs * ys).fillna(0), "sxx": (xs * xs).fillna(0)})
        roll = parts.groupby(asset).rolling(w, min_periods=1).sum().droplevel(0).reindex(panel.index)
        n = roll["n"]
        beta_m = (n * roll["sxy"] - roll["sx"] * roll["sy"]) / (n * roll["sxx"] - roll["sx"] ** 2)
        beta_m = beta_m.where(n >= k).replace([np.inf, -np.inf], np.nan)
        expo_m = beta_m * x                                    # 월 m 기준 값
        out[name] = expo_m.groupby(asset).shift(1)             # -> 행 t = m + 1
    return out


__all__ = ["build_macro_factors", "macro_changes", "MACRO_FACTORS", "month_from_no"]
