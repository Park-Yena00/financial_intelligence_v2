"""H1: 정형 팩터 간 상관·기여도·상호작용 분석 (2026-11-22, 규칙은 docs/PIPELINE.md 'H1 ... 분석 규칙'에 사전 기록).

입력: 정형 팩터 패널(src.stage2_panel 과 같은 파일, 1단계 결과를 정확히 재현). 공시 팩터는 쓰지 않는다.
학습: 2015-07 ~ 예측 직전 12월, walk-forward 2017~2021 (2017은 학습 18개월, 참고).

  python -m src.interaction run --panel <패널> --out <폴더> --specs base,gbrt_d1,drop:REV,group:value,pair:1 ...
  python -m src.interaction run --panel <패널> --out <폴더> --specs all --worker 0 --n-workers 2
  python -m src.interaction modelfree --panel <패널> --out <폴더>      # R2 상관, R3 단일 IC, M1 조건부 IC
  python -m src.interaction summarize --out <폴더>

사양(spec): base(16개) / drop:<팩터> / group:<그룹> / pair:<번호>(16개 + 상호작용 항) / gbrt_d1(GBRT 깊이 1).
각 사양의 연도별 월 IC를 <out>/specs/<spec>.csv 로 저장하고, 이미 있으면 건너뛴다(중단 후 재개 가능).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG
from src.evaluation import calculate_monthly_ic, newey_west_tstat
from src.factors import FROZEN_FACTORS, signs
from src.folds import Fold
from src.model import MLP_SEEDS, predict, train_model
from src.pipeline import split_fold
from src.preprocess import rank_by_month
from src.stage2_panel import load_panel

RANK = "f_rank_"
MODELS = ("ridge", "gbrt", "mlp")
YEARS = (2017, 2018, 2019, 2020, 2021)
TRAIN_START = "2015-07"
LAGS = DEFAULT_CONFIG.newey_west_lags

# (번호, X, Z, 가설상 강한 Z 분위: low | high | two(방향 없음, d = 상위 − 하위))
PAIRS = [(1, "REV", "TURNOVER", "low"), (2, "MOM12_2", "SIZE", "low"), (3, "MOM12_2", "IVOL", "high"),
         (4, "IVOL", "MAX", "high"), (5, "BM", "ROE", "high"), (6, "BETA_DG", "SIZE", "two"),
         (7, "REV", "SIZE", "low"), (8, "IVOL", "TURNOVER", "two"), (9, "MAX", "SIZE", "low"),
         (10, "EP", "SIZE", "low")]
GROUPS = {"price_mom": ("REV", "MOM3", "MOM6", "MOM12_2", "MOM12_6"), "value_prof": ("BM", "EP", "ROE"),
          "trade_risk": ("TURNOVER", "MAX", "IVOL", "BETA_DG"), "size": ("SIZE",),
          "macro": ("IR_EXP", "FX_EXP", "OIL_EXP")}
GROUP_KO = {"price_mom": "가격·모멘텀", "value_prof": "가치·수익성", "trade_risk": "거래·위험", "size": "규모",
            "macro": "거시"}
# Validation 경우: (시작, 끝, 역할)
CASES = {"V48": ("2018-01", "2021-12", "판정"), "V36": ("2019-01", "2021-12", "강건성"),
         "V24": ("2020-01", "2021-12", "강건성"), "WF2018": ("2018-01", "2018-12", "연도"),
         "WF2019": ("2019-01", "2019-12", "연도"), "WF2020": ("2020-01", "2020-12", "연도"),
         "WF2021": ("2021-01", "2021-12", "연도"), "V60": ("2017-01", "2021-12", "참고"),
         "WF2017": ("2017-01", "2017-12", "참고")}
YEAR_CASES = ("WF2018", "WF2019", "WF2020", "WF2021")


def all_specs() -> list[str]:
    return (["base", "gbrt_d1"] + [f"pair:{k}" for k, *_ in PAIRS] + [f"group:{g}" for g in GROUPS]
            + [f"drop:{f}" for f in FROZEN_FACTORS])


def wf_fold(year: int) -> Fold:
    return Fold(f"wf{year}", TRAIN_START, f"{year - 1}-12", f"{year}-01", f"{year}-12")


PLACEBO_SEEDS = (1, 2, 3)


def add_pair_terms(df: pd.DataFrame) -> pd.DataFrame:
    """상호작용 항 I_k = 같은 달 안의 순위(X 순위 × Z 순위). 같은 달 값만 쓰므로 미래 정보 없음.
    (탐색적 대조군, 11/22 추가) 위약 항 PLACEBO<s> = 정보 없는 난수의 월별 순위: 입력을 하나 늘리는 것 자체의 효과."""
    out = df.copy()
    for s in PLACEBO_SEEDS:
        out[f"{RANK}PLACEBO{s}"] = rank_by_month(pd.Series(np.random.default_rng(s).uniform(size=len(out)), index=out.index),
                                                 out["date"], DEFAULT_CONFIG.rank_low, DEFAULT_CONFIG.rank_high)
    for k, x, z, _ in PAIRS:
        out[f"{RANK}I{k}"] = rank_by_month(out[RANK + x] * out[RANK + z], out["date"],
                                           DEFAULT_CONFIG.rank_low, DEFAULT_CONFIG.rank_high)
    return out


ALL_PAIRS = [(a, b) for i, a in enumerate(FROZEN_FACTORS) for b in FROZEN_FACTORS[i + 1:]]   # 120쌍


def add_grid_terms(df: pd.DataFrame, need: set[str]) -> pd.DataFrame:
    """(11/22 탐색적) all120: 모든 두 팩터 곱의 월별 순위 120개 / P10_s·P120_s: 난수 입력 10·120개(위약)."""
    new = {}
    lo, hi = DEFAULT_CONFIG.rank_low, DEFAULT_CONFIG.rank_high
    if "all120" in need:
        for a, b in ALL_PAIRS:
            new[f"{RANK}X_{a}__{b}"] = rank_by_month(df[RANK + a] * df[RANK + b], df["date"], lo, hi)
    for tag in need:
        if tag.startswith("P"):
            n, sd = tag[1:].split("_")
            rng = np.random.default_rng(1000 * int(n) + int(sd))
            for i in range(int(n)):
                new[f"{RANK}{tag}_{i}"] = rank_by_month(pd.Series(rng.uniform(size=len(df)), index=df.index),
                                                        df["date"], lo, hi)
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1) if new else df


def grid_needs(specs) -> set[str]:
    need = set()
    for sp in specs:
        if sp == "all120":
            need.add("all120")
        elif sp.startswith("placebo10:") or sp.startswith("placebo120:"):
            k, sd = sp.split(":")
            need.add(f"P{k[len('placebo'):]}_{sd}")
    return need


def spec_columns(spec: str) -> tuple[list[str], tuple[str, ...], dict]:
    base = [RANK + f for f in FROZEN_FACTORS]
    if spec == "base":
        return base, MODELS, {}
    if spec == "gbrt_d1":
        return base, ("gbrt",), {"gbrt": {"max_depth": 1}}
    if spec == "all10":
        return base + [f"{RANK}I{k}" for k, *_ in PAIRS], MODELS, {}
    if spec == "all120":
        return base + [f"{RANK}X_{a}__{b}" for a, b in ALL_PAIRS], MODELS, {}
    if spec.startswith("placebo10:") or spec.startswith("placebo120:"):
        k, sd = spec.split(":")
        n = int(k[len("placebo"):])
        return base + [f"{RANK}P{n}_{sd}_{i}" for i in range(n)], MODELS, {}
    kind, name = spec.split(":", 1)
    if kind == "drop":
        return [c for c in base if c != RANK + name], MODELS, {}
    if kind == "group":
        return [c for c in base if c[len(RANK):] not in GROUPS[name]], MODELS, {}
    if kind == "pair":
        return base + [f"{RANK}I{int(name)}"], MODELS, {}
    if kind == "placebo":
        return base + [f"{RANK}PLACEBO{int(name)}"], MODELS, {}
    raise ValueError(spec)


def _fit_predict(model, d, params, seeds, return_models=False):
    if model == "mlp":
        ms = [train_model(d["X_train"], d["y_train"], name="mlp", representation="rank",
                          params={**params, "random_state": s}) for s in seeds]
        pred = np.mean(np.column_stack([predict(m, d["X_valid"]) for m in ms]), axis=1)
        return (pred, ms) if return_models else pred
    m = train_model(d["X_train"], d["y_train"], name=model, representation="rank", params=params or None)
    return (predict(m, d["X_valid"]), [m]) if return_models else predict(m, d["X_valid"])


def _ic(d, pred, **kw) -> pd.DataFrame:
    res = d["meta_valid"].assign(target=d["y_valid"].values, prediction=pred)
    return calculate_monthly_ic(res, min_assets=DEFAULT_CONFIG.ic_min_assets).assign(**kw)


def permutation(d, fitted: dict, cols, seed: int = 0) -> pd.DataFrame:
    """R4-c: 평가 구간에서 한 팩터를 같은 달 안에서 섞은 뒤 IC (GBRT, MLP 시드 0). 재학습 없음."""
    rng = np.random.default_rng(seed)
    dates = d["meta_valid"]["date"].to_numpy()
    rows = []
    for model, m in fitted.items():
        base_ic = _ic(d, predict(m, d["X_valid"]), model=model, factor="(none)")
        rows.append(base_ic)
        for c in cols:
            X = d["X_valid"].copy()
            v = X[c].to_numpy().copy()
            for dt in np.unique(dates):
                idx = np.where(dates == dt)[0]
                v[idx] = v[rng.permutation(idx)]
            X[c] = v
            rows.append(_ic({**d, "X_valid": X}, predict(m, X), model=model, factor=c[len(RANK):]))
    return pd.concat(rows, ignore_index=True)


def run_spec(df: pd.DataFrame, spec: str, out: Path, years=YEARS, seeds=MLP_SEEDS, save_pred: bool = False) -> Path:
    f = out / "specs" / f"{spec.replace(':', '__')}.csv"
    fp = out / "preds" / f"{spec.replace(':', '__')}.csv.gz"
    if f.exists() and (not save_pred or fp.exists()):
        return f
    cols, models, params = spec_columns(spec)
    ics, perms, preds = [], [], []
    for y in years:
        d = split_fold(df, wf_fold(y), cols, target="rank", config=DEFAULT_CONFIG)
        fitted = {}
        for m in models:
            pred, ms = _fit_predict(m, d, params.get(m, {}), seeds, return_models=True)
            ics.append(_ic(d, pred, spec=spec, model=m, year=y))
            if save_pred:
                preds.append(d["meta_valid"].assign(target=d["y_valid"].values, prediction=pred, model=m, year=y))
            if spec == "base" and m in ("gbrt", "mlp"):
                fitted[m] = ms[0]
        if fitted:
            perms.append(permutation(d, fitted, cols).assign(year=y))
        print(f"[{spec}] {y} 완료", flush=True)
    f.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(ics, ignore_index=True).to_csv(f, index=False)
    if save_pred:
        fp.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(preds, ignore_index=True).to_csv(fp, index=False)
    if perms and not (out / "permutation.csv").exists():
        pd.concat(perms, ignore_index=True).to_csv(out / "permutation.csv", index=False)
    return f


# ---------------------------------------------------------------- 앙상블 (11/22 최종 후보 추가)

ENSEMBLES = {"ridge+gbrt": ("ridge", "gbrt"), "ridge+mlp": ("ridge", "mlp"), "gbrt+mlp": ("gbrt", "mlp"),
             "ridge+gbrt+mlp": ("ridge", "gbrt", "mlp")}
SIMPLICITY = ["ridge", "gbrt", "mlp", "ridge+gbrt", "ridge+mlp", "gbrt+mlp", "ridge+gbrt+mlp"]


def ensemble_ics(pred: pd.DataFrame, spec: str) -> pd.DataFrame:
    """같은 행에서 구성 모델 예측값을 월별 순위(−0.5~0.5)로 바꿔 단순 평균한 뒤 월별 IC."""
    p = pred.copy()
    p["r"] = rank_by_month(p["prediction"], p["date"].astype(str) + "|" + p["model"],
                           DEFAULT_CONFIG.rank_low, DEFAULT_CONFIG.rank_high)
    wide = p.pivot_table(index=["date", "asset_id", "year"], columns="model", values="r").reset_index()
    tgt = p.drop_duplicates(["date", "asset_id"]).set_index(["date", "asset_id"])["target"]
    wide["target"] = tgt.reindex(pd.MultiIndex.from_frame(wide[["date", "asset_id"]])).values
    out = []
    for name, comp in ENSEMBLES.items():
        res = wide.assign(prediction=wide[list(comp)].mean(axis=1))
        out.append(calculate_monthly_ic(res, min_assets=DEFAULT_CONFIG.ic_min_assets).assign(spec=spec, model=name))
    return pd.concat(out, ignore_index=True)


def run_ensembles(out: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((out / "preds").glob("*.csv.gz")):
        pred = pd.read_csv(f, dtype={"asset_id": str, "date": str})
        spec = f.name[:-len(".csv.gz")].replace("__", ":")
        rows.append(ensemble_ics(pred, spec))
        rows.append(pd.concat([calculate_monthly_ic(g, min_assets=DEFAULT_CONFIG.ic_min_assets).assign(spec=spec, model=m)
                               for m, g in pred.groupby("model")], ignore_index=True))
    ic = pd.concat(rows, ignore_index=True)
    ic.to_csv(out / "ensemble_grid_monthly_ic.csv", index=False)
    return ic


def select_final(ic: pd.DataFrame, spec: str = "base") -> pd.DataFrame:
    """최종 선택 규칙 적용(참고 출력): V48 IC 최댓값, 더 단순한 후보와 |t| < 1.645면 단순한 후보."""
    s, e, _ = CASES["V48"]
    g = ic[(ic["spec"] == spec) & (ic["date"] >= s) & (ic["date"] <= e)].pivot_table(index="date", columns="model", values="ic")
    means = g.mean()
    best = means[SIMPLICITY].idxmax()
    rows = []
    for m in SIMPLICITY:
        dd = (g[best] - g[m]).dropna().to_numpy()
        rows.append({"model": m, "mean_ic_v48": means[m], "diff_best_minus_m": dd.mean(),
                     "t_nw": newey_west_tstat(dd, LAGS) if m != best else np.nan})
    tab = pd.DataFrame(rows)
    chosen = best
    for m in SIMPLICITY[:SIMPLICITY.index(best)]:
        t = tab.set_index("model").loc[m, "t_nw"]
        if np.isfinite(t) and abs(t) < 1.645:
            chosen = m
            break
    return tab.assign(best_by_ic=best, chosen_by_rule=chosen)


# ---------------------------------------------------------------- 모델 없는 분석 (R2·R3·M1)

def _eval_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["date"] >= "2017-01") & (df["date"] <= "2021-12") & df["target"].notna()]


def _spearman(a: np.ndarray, b: np.ndarray, min_n: int) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < min_n:
        return np.nan
    a, b = pd.Series(a[ok]).rank().to_numpy(), pd.Series(b[ok]).rank().to_numpy()
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def single_factor_ic(df: pd.DataFrame) -> pd.DataFrame:
    """R3 단일 팩터 IC(가설 부호) + 하한선 Rank Average(부호 정렬 순위 평균, 결측 0) IC."""
    sg = signs(list(FROZEN_FACTORS))
    rows = []
    for dt, g in _eval_rows(df).groupby("date"):
        y = g["target"].to_numpy()
        ra = np.zeros(len(g))
        for f in FROZEN_FACTORS:
            v = sg[f] * g[RANK + f].to_numpy()
            rows.append((dt, f, _spearman(v, y, DEFAULT_CONFIG.ic_min_assets)))
            ra += np.nan_to_num(v, nan=0.0)
        rows.append((dt, "RANK_AVERAGE", _spearman(ra / len(FROZEN_FACTORS), y, DEFAULT_CONFIG.ic_min_assets)))
    return pd.DataFrame(rows, columns=["date", "factor", "ic"])


def conditional_ic(df: pd.DataFrame, min_n: int = 30) -> pd.DataFrame:
    """M1: 매달 Z 3분위, 각 분위에서 X의 가설 부호 IC. d = 강 − 약 (two: 상위 − 하위)."""
    sg = signs(list(FROZEN_FACTORS))
    rows = []
    for dt, g in _eval_rows(df).groupby("date"):
        for k, x, z, strong in PAIRS:
            h = g[[RANK + x, RANK + z, "target"]].dropna()
            if len(h) < 3 * min_n:
                rows.append((dt, k, np.nan, np.nan, np.nan))
                continue
            q = pd.qcut(h[RANK + z].rank(method="first"), 3, labels=False)
            ic = {t: _spearman(sg[x] * h.loc[q == t, RANK + x].to_numpy(), h.loc[q == t, "target"].to_numpy(), min_n)
                  for t in (0, 2)}
            hi_minus_lo = ic[2] - ic[0]
            dd = -hi_minus_lo if strong == "low" else hi_minus_lo
            rows.append((dt, k, ic[0], ic[2], dd))
    return pd.DataFrame(rows, columns=["date", "pair", "ic_low_z", "ic_high_z", "d"])


def factor_corr(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    cols = [RANK + f for f in FROZEN_FACTORS]
    sub = df[(df["date"] >= start) & (df["date"] <= end)]
    mats = [g[cols].corr(method="spearman", min_periods=DEFAULT_CONFIG.ic_min_assets).to_numpy()
            for _, g in sub.groupby("date")]
    m = np.nanmean(np.stack(mats), axis=0)
    return pd.DataFrame(m, index=list(FROZEN_FACTORS), columns=list(FROZEN_FACTORS))


def run_modelfree(df: pd.DataFrame, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    single_factor_ic(df).to_csv(out / "single_ic_monthly.csv", index=False)
    conditional_ic(df).to_csv(out / "conditional_ic_monthly.csv", index=False)
    rows = []
    for case, (s, e, role) in CASES.items():
        for part, (a, b) in {"train": (TRAIN_START, (pd.Period(s, "M") - 1).strftime("%Y-%m")),
                             "valid": (s, e)}.items():
            c = factor_corr(df, a, b)
            for i, fi in enumerate(FROZEN_FACTORS):
                for j, fj in enumerate(FROZEN_FACTORS):
                    if i < j:
                        rows.append((case, role, part, fi, fj, c.iloc[i, j]))
    pd.DataFrame(rows, columns=["case", "role", "part", "f1", "f2", "corr"]).to_csv(out / "corr_by_case.csv", index=False)
    print("[modelfree] 완료", flush=True)


# ---------------------------------------------------------------- 요약

def case_stat(monthly: pd.DataFrame, value: str = "ic") -> pd.DataFrame:
    """월별 값 -> 경우별 평균·NW t·양수 비율·월 수."""
    rows = []
    for case, (s, e, role) in CASES.items():
        v = monthly[(monthly["date"] >= s) & (monthly["date"] <= e)][value].dropna().to_numpy()
        rows.append({"case": case, "role": role, "mean": v.mean() if len(v) else np.nan,
                     "t_nw": newey_west_tstat(v, LAGS), "pos_ratio": (v > 0).mean() if len(v) else np.nan,
                     "n_months": len(v)})
    return pd.DataFrame(rows)


def holm(p: pd.Series) -> pd.Series:
    """Holm 조정 p값."""
    order = p.sort_values().index
    m, adj, run = len(p), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[k]))
        adj[k] = run
    return pd.Series(adj).reindex(p.index)


def _p_one(t):
    from scipy.stats import norm
    return float(1 - norm.cdf(t)) if np.isfinite(t) else np.nan


def _p_two(t):
    from scipy.stats import norm
    return float(2 * (1 - norm.cdf(abs(t)))) if np.isfinite(t) else np.nan


def stable_direction(stats: pd.DataFrame, sign: float) -> bool:
    """V24·V36·V48 모두 같은 방향 + 연도별 2018~2021 중 3개 이상 같은 방향."""
    s = stats.set_index("case")["mean"]
    main = all(np.sign(s[c]) == sign for c in ("V24", "V36", "V48"))
    yrs = sum(np.sign(s[c]) == sign for c in YEAR_CASES)
    return bool(main and yrs >= 3)


def load_spec_ics(out: Path) -> pd.DataFrame:
    fs = sorted((out / "specs").glob("*.csv"))
    return pd.concat([pd.read_csv(f, dtype={"date": str}) for f in fs], ignore_index=True)


def summarize(out: Path) -> dict:
    res = {}
    ic = load_spec_ics(out)
    sic = pd.read_csv(out / "single_ic_monthly.csv", dtype={"date": str})
    # R1 모델 성능 (base) + 하한선 Rank Average
    r1 = [case_stat(sic[sic["factor"] == "RANK_AVERAGE"]).assign(model="rank_average")]
    for m, g in ic[ic["spec"] == "base"].groupby("model"):
        r1.append(case_stat(g).assign(model=m))
    res["R1_model_by_case"] = pd.concat(r1)
    sic = sic[sic["factor"] != "RANK_AVERAGE"]

    # R3 단일 팩터
    r3 = []
    for f, g in sic.groupby("factor"):
        st = case_stat(g)
        sgn = np.sign(st.set_index("case").loc["V48", "mean"])
        r3.append(st.assign(factor=f, stable=stable_direction(st, sgn)))
    res["R3_single_ic"] = pd.concat(r3)

    # R4 기여도: ΔIC = base − 사양
    base = ic[ic["spec"] == "base"][["model", "date", "ic"]].rename(columns={"ic": "ic_base"})
    r4 = []
    for spec, g in ic[ic["spec"].str.startswith(("drop:", "group:"))].groupby("spec"):
        j = g.merge(base, on=["model", "date"])
        j["d"] = j["ic_base"] - j["ic"]
        for m, h in j.groupby("model"):
            r4.append(case_stat(h, "d").assign(spec=spec, model=m))
    res["R4_drop"] = pd.concat(r4)
    p = out / "permutation.csv"
    if p.exists():
        pm = pd.read_csv(p, dtype={"date": str})
        none = pm[pm["factor"] == "(none)"][["model", "date", "ic"]].rename(columns={"ic": "ic0"})
        j = pm[pm["factor"] != "(none)"].merge(none, on=["model", "date"])
        j["d"] = j["ic0"] - j["ic"]
        res["R4c_permutation"] = pd.concat([case_stat(h, "d").assign(factor=f, model=m)
                                            for (f, m), h in j.groupby(["factor", "model"])])

    # R5-a M3: GBRT 깊이 3 − 깊이 1
    d1 = ic[(ic["spec"] == "gbrt_d1")][["date", "ic"]].rename(columns={"ic": "ic_d1"})
    j = base[base["model"] == "gbrt"].merge(d1, on="date")
    j["d"] = j["ic_base"] - j["ic_d1"]
    res["R5a_gbrt_depth"] = case_stat(j, "d")

    # R5-b M1 조건부 IC
    ci = pd.read_csv(out / "conditional_ic_monthly.csv", dtype={"date": str})
    m1 = []
    for k, x, z, strong in PAIRS:
        st = case_stat(ci[ci["pair"] == k], "d")
        t48 = st.set_index("case").loc["V48", "t_nw"]
        m1.append(st.assign(pair=k, X=x, Z=z, strong=strong,
                            p_v48=_p_two(t48) if strong == "two" else _p_one(t48)))
    m1 = pd.concat(m1)
    res["R5b_M1"] = _judge(m1, two_sided={k for k, *_, s in PAIRS if s == "two"})

    # R5-b M2 모델 기여: ΔIC = (A+I) − A
    m2 = []
    for k, x, z, strong in PAIRS:
        g = ic[ic["spec"] == f"pair:{k}"][["model", "date", "ic"]]
        j = g.merge(base, on=["model", "date"])
        j["d"] = j["ic"] - j["ic_base"]
        for m, h in j.groupby("model"):
            st = case_stat(h, "d")
            m2.append(st.assign(pair=k, X=x, Z=z, model=m, p_v48=_p_one(st.set_index("case").loc["V48", "t_nw"])))
    m2 = pd.concat(m2)
    res["R5b_M2"] = pd.concat([_judge(g, two_sided=set()) for _, g in m2.groupby("model")])

    # R2 상관
    res["R2_corr"] = pd.read_csv(out / "corr_by_case.csv")

    for k, v in res.items():
        v.to_csv(out / f"summary_{k}.csv", index=False, encoding="utf-8-sig")
    return res


def _judge(st: pd.DataFrame, two_sided: set) -> pd.DataFrame:
    """V48 Holm(10쌍) + 견고성 + 분류."""
    v48 = st[st["case"] == "V48"].set_index("pair")
    adj = holm(v48["p_v48"])
    rows = []
    for k, g in st.groupby("pair"):
        m, t = v48.loc[k, "mean"], v48.loc[k, "t_nw"]
        sig = adj[k] < 0.05
        sign = np.sign(m) if k in two_sided else 1.0
        robust = sig and stable_direction(g, sign)
        if k not in two_sided and np.isfinite(t) and t < -1.645:
            cls = "가설과 반대 방향"
        elif robust:
            cls = "견고한 상호작용"
        elif sig:
            cls = "유의하지만 구간 의존"
        else:
            cls = "유의하지 않음"
        rows.append(g.assign(p_holm_v48=adj[k], sig_v48=sig, robust=robust, verdict=cls))
    return pd.concat(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["run", "modelfree", "summarize", "ensemble"])
    ap.add_argument("--panel")
    ap.add_argument("--out", required=True)
    ap.add_argument("--specs", default="all")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--years", default=",".join(map(str, YEARS)))
    ap.add_argument("--save-pred", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.cmd == "summarize":
        summarize(out)
        return
    if a.cmd == "ensemble":
        ic = run_ensembles(out)
        sel = select_final(ic)
        sel.to_csv(out / "final_selection_base.csv", index=False, encoding="utf-8-sig")
        print(sel.round(4).to_string(index=False))
        return
    df = add_pair_terms(load_panel(a.panel))
    if a.cmd == "modelfree":
        run_modelfree(df, out)
        return
    specs = all_specs() if a.specs == "all" else a.specs.split(",")
    specs = specs[a.worker::a.n_workers]
    df = add_grid_terms(df, grid_needs(specs))
    years = tuple(int(y) for y in a.years.split(","))
    for s in specs:
        run_spec(df, s, out, years=years, save_pred=a.save_pred)


if __name__ == "__main__":
    main()
