"""합성 데이터 생성기 (테스트·데모용). 실제 데이터 없이 파이프라인 전체를 돌려 보기 위함.

- write_raw_dir(): 교수님 원본과 같은 형식의 CSV(<기간>__<변수>.csv) 생성
- make_external(): 표준 형식 외부자료(재무·일별·시장·거시) 생성
수익률에는 약한 단기반전 신호를 심어 두어 파이프라인이 신호를 잡는지 대략 확인할 수 있다.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.factors.registry import ExternalData

PERIODS = {"warmup_2000": ("2000-01", "2000-12"), "train_2001_2021": ("2001-01", "2021-12"),
           "test_2022_2025": ("2022-01", "2025-12")}


def _months(start: str, end: str) -> list[str]:
    return list(pd.period_range(start, end, freq="M").astype(str))


def synthetic_monthly(n_assets: int = 40, start: str = "2000-01", end: str = "2025-12", seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    months = _months(start, end)
    codes = [f"{i * 10 + 20:06d}" for i in range(n_assets - 1)] + ["00A0B0"]   # 영문 포함 코드 1개
    T, N = len(months), n_assets
    ret = np.zeros((T, N))
    eps = rng.normal(0, 0.08, (T, N))
    for t in range(T):
        ret[t] = eps[t] - (0.15 * ret[t - 1] if t else 0)          # 단기반전 신호
    shares = rng.integers(1_000_000, 50_000_000, N).astype(float) * np.ones((T, 1))
    price = 10_000 * np.exp(np.cumsum(np.log1p(ret), axis=0)) * rng.uniform(0.5, 5, N)
    listing = rng.integers(0, T // 3, N)                            # 늦게 상장한 종목
    listing[:N // 2] = 0
    for j in range(N):
        ret[:listing[j], j] = np.nan
        price[:listing[j], j] = np.nan
        shares[:listing[j], j] = np.nan
    mcap = price * shares
    f = lambda a: pd.DataFrame(a, index=pd.Index(months, name="month"), columns=codes)
    return {"adjusted_monthly_return": f(ret), "raw_month_end_price": f(price),
            "raw_month_end_shares_outstanding": f(shares), "raw_month_end_market_cap": f(mcap),
            "isin": f(np.where(np.isnan(price), np.nan, 1.0)).astype(object),
            "company_name": f(np.where(np.isnan(price), np.nan, 1.0)).astype(object)}


def write_raw_dir(path: str | Path, n_assets: int = 40, seed: int = 0, include_test: bool = True) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    data = synthetic_monthly(n_assets, seed=seed)
    for prefix, (s, e) in PERIODS.items():
        if prefix.startswith("test") and not include_test:
            continue
        for var, wide in data.items():
            wide.loc[s:e].reset_index().to_csv(path / f"{prefix}__{var}.csv", index=False, encoding="utf-8")
    return path


def make_external(panel: pd.DataFrame, seed: int = 1, daily_start: str = "2000-01-01",
                  daily_end: str = "2004-12-31") -> ExternalData:
    rng = np.random.default_rng(seed)
    codes = sorted(panel["asset_id"].unique())

    # 재무: 분기 누적 순이익, 분기말 자본. 일부 공시일 결측(대체 규칙 검사용)
    rows = []
    for c in codes:
        eq = rng.uniform(1e10, 1e12)
        for fy in range(1999, 2026):
            q_ni = rng.normal(eq * 0.02, eq * 0.02, 4)
            for q in range(1, 5):
                pe = pd.Timestamp(year=fy, month=3 * q, day=1) + pd.offsets.MonthEnd(0)
                av = pe + pd.Timedelta(days=int(rng.integers(30, 80)))
                av = None if rng.random() < 0.05 else av.strftime("%Y-%m-%d")
                eq = eq * (1 + rng.normal(0.01, 0.03))
                for item, val in (("ni_parent", q_ni[:q].sum()), ("equity_parent", eq)):
                    rows.append((c, fy, q, pe.strftime("%Y-%m-%d"), item, val, item == "ni_parent",
                                 "consolidated", av, "synthetic"))
    fund = pd.DataFrame(rows, columns=["asset_id", "fiscal_year", "fiscal_quarter", "period_end", "item",
                                       "value", "is_cumulative", "basis", "available_at", "source"])

    days = pd.bdate_range(daily_start, daily_end)
    mkt = rng.normal(0.0003, 0.012, len(days))
    market = pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "mkt_ret": mkt,
                           "rf_annual_pct": 4.0 + 0.5 * np.sin(np.arange(len(days)) / 200)})
    betas = rng.uniform(0.5, 1.5, len(codes))
    r = mkt[:, None] * betas + rng.normal(0, 0.02, (len(days), len(codes)))
    r[rng.random(r.shape) < 0.003] = 0.15                         # 상한가 근사 이벤트
    vol = rng.integers(10_000, 1_000_000, r.shape).astype(float)
    daily = pd.DataFrame({"date": np.repeat(days.strftime("%Y-%m-%d"), len(codes)),
                          "asset_id": np.tile(codes, len(days)),
                          "ret": r.ravel(), "volume": vol.ravel()})

    mon = _months("1999-01", "2025-12")
    macro = pd.DataFrame({"date": mon,
                          "cd91": 4 + np.cumsum(rng.normal(0, 0.1, len(mon))),
                          "usdkrw": 1100 * np.exp(np.cumsum(rng.normal(0, 0.02, len(mon)))),
                          "wti": 50 * np.exp(np.cumsum(rng.normal(0, 0.08, len(mon))))})
    beta = pd.DataFrame([(m, c, b) for m in mon for c, b in zip(codes, betas + rng.normal(0, 0.1, len(codes)))],
                        columns=["date", "asset_id", "beta"])
    n_disc = len(codes) * 20
    disc = pd.DataFrame({
        "asset_id": rng.choice(codes, n_disc),
        "available_at": (pd.Timestamp("2000-01-01") + pd.to_timedelta(rng.integers(0, 26 * 365, n_disc), "D"))
        .strftime("%Y-%m-%d"),
        "score_name": rng.choice(["event", "risk_dict", "risk_llm"], n_disc),
        "value": rng.integers(0, 5, n_disc).astype(float),
    })
    ivol = pd.DataFrame([(m, c, abs(v)) for m in mon for c, v in zip(codes, rng.normal(0.02, 0.01, len(codes)))],
                        columns=["date", "asset_id", "ivol"])
    return ExternalData(fundamentals=fund, daily=daily, market_daily=market, macro=macro,
                        extra={"beta_monthly": beta, "ivol_monthly": ivol, "disclosure": disc})
