"""S4: 최종 Test 실행 코드 (2026-12-06, 규칙: docs/PIPELINE.md 'S4 사전 등록'). 설정 변경 금지.

  python -m src.test_runner rehearsal          # 2021 가짜 Test: walk-forward 2021 예측과 완전 일치해야 통과
  python -m src.test_runner synthetic          # 가드·대체 사다리·M0 합성 점검 (2021 자료)
  python -m src.test_runner leak               # 미래 원자료 교란 / 자료 끝 절단 점검
  (S10에서만) TEAM08_DATA_END=2026-01-01 python -m src.test_runner test --confirm-test-access

고정: 입력 F35, Ridge(alpha 100) + GBRT(기본값) 월별 순위 등가중 평균, 결측 M0(중립값), 학습 시작 2015-07,
평가 연도 Y마다 (Y−1)-12까지 학습. walk-forward와 같은 함수(split_fold, _fit_predict)를 그대로 쓴다.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG
from src.final_sets import F35, FACTORS24, TERMS11, TUNED
from src.folds import Fold
from src.ingest.dataguide_build import data_end
from src.model import MLP_SEEDS
from src.s2_inter import col

MODELS = ("ridge", "gbrt")
TRAIN_START = "2015-07"
R = "f_rank_"
GUARD = 0.90                    # 한 달 묶음 결측률 ≥ 90% → 그 묶음 뺀 모델
WARN_PP = 0.10                  # 입력별 결측률 > 학습 구간 최대 + 10%p → 경고 기록

BUNDLES = {
    "일별거래": ["REV", "MOM6", "MOM12_2", "MOM12_6", "TURNOVER", "MAX4_S", "IVOL", "vol_3m",
              "intraday_ret_1m", "overnight_ret_1m"],
    "수급": ["for_inst_flow_1m", "indiv_flow_1m"],
    "재무": ["BM", "EP", "ROE", "accruals", "cfp", "IND_cfp"],
    "배당": ["DY_Z3Y"],
    "업종": ["IND_cfp", "IND_BETA_DG"],
    "베타": ["BETA_DG", "IND_BETA_DG"],
    "거시": ["FX_EXP", "OIL_EXP"],
    "규모": ["SIZE"],
}
assert set().union(*BUNDLES.values()) == set(FACTORS24)


def term_parts(t: str) -> set:
    return set(t.split(":")[1].split("|"))


def cols_without(drop_factors: set) -> list:
    """묶음 팩터와 그 팩터를 쓰는 항을 뺀 F35 부분집합 (gpa는 항 TURNOVER|gpa의 조건 변수)."""
    keep = [R + f for f in FACTORS24 if f not in drop_factors]
    keep += [col(t) for t in TERMS11 if not (term_parts(t) & drop_factors)]
    return keep


def load(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"asset_id": str, "date": str})
    last = (data_end() - pd.Timedelta(days=1)).strftime("%Y-%m")
    if df["date"].max() > last:
        raise AssertionError("자료 끝 이후 행")
    return df.rename(columns={"ret_t": "target"}).assign(period="train")


def fold(y: int) -> Fold:
    from src.folds import TestFold
    cls = TestFold if y >= 2022 else Fold                    # 2022 이후 = Test 평가 연도 (학습은 항상 (y−1)-12까지)
    return cls(f"wf{y}", TRAIN_START, f"{y - 1}-12", f"{y}-01", f"{y}-12")


def fit_predict(df, y, cols, models=MODELS, params=None):
    from src.interaction import _fit_predict
    from src.pipeline import split_fold
    s = df.loc[df["date"] >= TRAIN_START, ["date", "asset_id", "target", "period"] + list(cols)]
    d = split_fold(s, fold(y), cols, target="rank", config=DEFAULT_CONFIG)
    return {m: d["meta_valid"].assign(target=d["y_valid"].values,
                                      prediction=_fit_predict(m, d, (TUNED if params is None else params).get(m, {}), MLP_SEEDS),
                                      fit_end=f"{y - 1}-12") for m in models}


def ensemble(P: dict) -> pd.DataFrame:
    """월별 순위 등가중 평균 (xswap.combo_ics와 같은 순위 방식)."""
    from src.xswap import _rank
    parts = [p.assign(r=_rank(p)).set_index(["date", "asset_id"]) for p in P.values()]
    j = pd.concat([p["r"] for p in parts], axis=1, join="inner")
    return pd.DataFrame({"target": parts[0]["target"].reindex(j.index), "prediction": j.mean(axis=1)}).reset_index()


def universe(df) -> pd.Series:
    """예측 대상 = 그 달에 팩터 하나라도 값이 있는 종목(상장 종목). 정답(미래 수익률)은 쓰지 않는다."""
    return df[[R + f for f in FACTORS24]].notna().any(axis=1)


def bundle_missing(df, months) -> pd.DataFrame:
    rows = []
    df = df[universe(df)]
    for t in months:
        x = df[df["date"] == t]
        if x.empty:
            rows.append({"date": t, **{b: 1.0 for b in BUNDLES}}); continue
        rows.append({"date": t, **{b: float(x[[R + f for f in fs]].isna().all(axis=1).mean()) for b, fs in BUNDLES.items()}})
    return pd.DataFrame(rows).set_index("date")


def missing_log(df, y):
    """입력별 월 결측률 (평가 연도) vs 학습 구간 최대."""
    fac = [R + f for f in FACTORS24]
    u = df[universe(df)]
    tr = u[(u["date"] >= TRAIN_START) & (u["date"] <= f"{y - 1}-12")]
    ev = u[u["date"].str[:4] == str(y)]
    trmax = tr.groupby("date")[fac].apply(lambda g: g.isna().mean()).max()
    evm = ev.groupby("date")[fac].apply(lambda g: g.isna().mean())
    warn = [(t, c, float(evm.loc[t, c]), float(trmax[c])) for t in evm.index for c in fac
            if evm.loc[t, c] > trmax[c] + WARN_PP]
    return evm, trmax, warn


def run_year(df, y) -> tuple[pd.DataFrame, dict]:
    """평가 연도 y: 기본 모델 예측 + 가드 발동 달은 묶음 뺀 모델 예측으로 교체."""
    months = sorted(df.loc[df["date"].str[:4] == str(y), "date"].unique())
    P = fit_predict(df, y, F35)
    base = ensemble(P)
    bm = bundle_missing(df, months)
    fired = {t: sorted(b for b in BUNDLES if bm.loc[t, b] >= GUARD) for t in months}
    fired = {t: b for t, b in fired.items() if b}
    out = base.copy(); out["model_cols"] = "F35"
    for key in sorted({tuple(b) for b in fired.values()}):
        drop = set().union(*(BUNDLES[b] for b in key))
        cols = cols_without(drop)
        E = ensemble(fit_predict(df, y, cols))
        ms = [t for t, b in fired.items() if tuple(b) == key]
        sel = out["date"].isin(ms)
        rep = E.set_index(["date", "asset_id"])["prediction"]
        out.loc[sel, "prediction"] = out.loc[sel].set_index(["date", "asset_id"]).index.map(rep).to_numpy()
        out.loc[sel, "model_cols"] = "F35 − " + "·".join(key) + f" ({len(cols)}개)"
    evm, trmax, warn = missing_log(df, y)
    return out, {"P": P, "fired": fired, "bundle_missing": bm, "missing_eval": evm, "missing_train_max": trmax,
                 "warn": warn}


def ic_table(e: pd.DataFrame) -> pd.Series:
    from src.xswap import ic
    return ic(e)


# ----------------------------------------------------------------- 리허설
OUTR = Path("/home/claude/work/s4/rehearsal")


def rehearsal():
    """2021 가짜 Test: 이 실행 코드 ↔ walk-forward(final_sets.preds 경로) 예측이 완전히 같아야 통과."""
    from src.final_sets import preds
    from src.s4_build import W
    OUTR.mkdir(parents=True, exist_ok=True)
    assert data_end() == pd.Timestamp("2022-01-01")
    df = load(W() / "panel_F35.csv.gz")
    out, info = run_year(df, 2021)
    out.to_csv(OUTR / "runner_2021.csv.gz", index=False)
    # (a) 같은 패널에서 walk-forward 경로
    import src.final_sets as fs
    fs.OUT = OUTR                                  # 캐시 분리
    wf = preds(df.drop(columns="period").rename(columns={"target": "target"}).assign(period="train"),
               F35, MODELS, TUNED, "wf_newpanel")
    rep = {}
    for m in MODELS:
        a = info["P"][m].merge(wf[m][wf[m]["date"].str[:4] == "2021"], on=["date", "asset_id"], suffixes=("_r", "_w"))
        rep[f"{m}_rows"] = [len(info["P"][m]), int((wf[m]["date"].str[:4] == "2021").sum()), len(a)]
        rep[f"{m}_max_abs"] = float((a["prediction_r"] - a["prediction_w"]).abs().max())
    E_wf = ensemble({m: wf[m][wf[m]["date"].str[:4] == "2021"] for m in MODELS})
    a = out.merge(E_wf, on=["date", "asset_id"], suffixes=("_r", "_w"))
    rep["ens_max_abs"] = float((a["prediction_r"] - a["prediction_w"]).abs().max())
    rep["guard_fired"] = {k: v for k, v in info["fired"].items()}
    # (b) 12/06 기록된 walk-forward 예측(이전 패널)과 비교 (보고)
    old = {m: pd.read_csv(f"/home/claude/work/final/pred_F35_{m}.csv.gz", dtype={"asset_id": str, "date": str}) for m in MODELS}
    old = {m: p[p["date"].str[:4] == "2021"] for m, p in old.items()}
    for m in MODELS:
        a = info["P"][m].merge(old[m], on=["date", "asset_id"], suffixes=("_r", "_o"))
        rep[f"{m}_vs_1206_max_abs"] = float((a["prediction_r"] - a["prediction_o"]).abs().max())
        rep[f"{m}_vs_1206_rankcorr_min"] = float(a.groupby("date").apply(
            lambda g: g["prediction_r"].corr(g["prediction_o"], method="spearman")).min())
    ic_r = ic_table(out); ic_o = ic_table(ensemble(old))
    rep["IC2021_runner"] = float(ic_r.mean()); rep["IC2021_1206"] = float(ic_o.mean())
    rep["pass"] = all(rep[f"{m}_max_abs"] <= 1e-9 for m in MODELS) and rep["ens_max_abs"] <= 1e-9
    # 경계 연속성(2020-12 / 2021-01) + 결측률
    bd = df[df["date"].isin(["2020-11", "2020-12", "2021-01", "2021-02"])]
    fac = [R + f for f in FACTORS24]
    rep["boundary_missing"] = bd.groupby("date")[fac].apply(lambda g: g.isna().mean()).round(4).to_dict(orient="index")
    rep["missing_warn"] = info["warn"]
    info["missing_eval"].round(4).to_csv(OUTR / "missing_2021.csv")
    (OUTR / "rehearsal.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k != "boundary_missing"}, ensure_ascii=False, indent=1, default=str))


def _reterm(df):
    from src.s2_inter import add_terms
    return add_terms(df.drop(columns=[col(t) for t in TERMS11]), TERMS11)


def synthetic():
    """합성 점검(2021 자료): ① 묶음 통째 결측 → 가드 발동·대체 모델, ② 신규상장 20%(이력 입력 결측) → 예측 생성(M0),
    ③ 업종 라벨 없음 → 업종 내 팩터 결측이어도 예측 생성. 원자료 아님, 패널에서 인위 조작."""
    from src.s4_build import W
    rng = np.random.default_rng(0)
    df0 = load(W() / "panel_F35.csv.gz")
    base, _ = run_year(df0, 2021)
    rep = {}
    # ① 2021-03: 수급 묶음 전부 결측 / 2021-06: 일별거래+거시 결측
    df = df0.copy()
    for t, bs in (("2021-03", ["수급"]), ("2021-06", ["일별거래", "거시"])):
        for b in bs:
            df.loc[df["date"] == t, [R + f for f in BUNDLES[b]]] = np.nan
    df = _reterm(df)
    out, info = run_year(df, 2021)
    rep["1_fired"] = info["fired"]
    rep["1_model_cols"] = out.groupby("date")["model_cols"].first().to_dict()
    other = ~out["date"].isin(["2021-03", "2021-06"])
    a = out[other].merge(base, on=["date", "asset_id"], suffixes=("", "_b"))
    rep["1_other_months_max_abs_vs_base"] = float((a["prediction"] - a["prediction_b"]).abs().max())
    E = ensemble(fit_predict(df, 2021, cols_without(set(BUNDLES["수급"]))))
    a = out[out["date"] == "2021-03"].merge(E, on=["date", "asset_id"], suffixes=("", "_e"))
    rep["1_fallback_equals_direct"] = float((a["prediction"] - a["prediction_e"]).abs().max())
    rep["1_n_cols"] = {"수급 제외": len(cols_without(set(BUNDLES["수급"]))),
                       "일별거래·거시 제외": len(cols_without(set(BUNDLES["일별거래"]) | set(BUNDLES["거시"])))}
    rep["1_pred_nan"] = int(out["prediction"].isna().sum())
    # ② 신규상장 20%: 이력이 필요한 입력 결측
    hist = ["REV", "MOM6", "MOM12_2", "MOM12_6", "TURNOVER", "MAX4_S", "IVOL", "vol_3m", "BETA_DG", "IND_BETA_DG",
            "FX_EXP", "OIL_EXP", "DY_Z3Y", "accruals", "cfp", "IND_cfp", "for_inst_flow_1m", "indiv_flow_1m"]
    ids = df0.loc[df0["date"].str[:4] == "2021", "asset_id"].unique()
    new = rng.choice(ids, int(0.2 * len(ids)), replace=False)
    df = df0.copy(); sel = (df["date"].str[:4] == "2021") & df["asset_id"].isin(new)
    df.loc[sel, [R + f for f in hist]] = np.nan
    df = _reterm(df)
    out2, info2 = run_year(df, 2021)
    from src.xswap import ic
    rep["2_fired"] = info2["fired"]; rep["2_pred_nan"] = int(out2["prediction"].isna().sum())
    rep["2_IC2021"] = [float(ic(base).mean()), float(ic(out2).mean())]
    # ③ 업종 라벨 없음 30%
    df = df0.copy(); sel = (df["date"].str[:4] == "2021") & df["asset_id"].isin(rng.choice(ids, int(0.3 * len(ids)), replace=False))
    df.loc[sel, [R + "IND_cfp", R + "IND_BETA_DG"]] = np.nan
    out3, info3 = run_year(df, 2021)
    rep["3_fired"] = info3["fired"]; rep["3_pred_nan"] = int(out3["prediction"].isna().sum())
    rep["3_IC2021"] = float(ic(out3).mean())
    # ③' 업종 라벨 전부 없음 → 업종 묶음 가드 발동
    df = df0.copy(); df.loc[df["date"] == "2021-09", [R + "IND_cfp", R + "IND_BETA_DG"]] = np.nan
    out4, info4 = run_year(df, 2021)
    rep["3b_fired"] = info4["fired"]
    rep["pass"] = (rep["1_fired"] == {"2021-03": ["수급"], "2021-06": ["거시", "일별거래"]} and rep["1_other_months_max_abs_vs_base"] <= 1e-9
                   and rep["1_fallback_equals_direct"] <= 1e-9 and rep["1_pred_nan"] == 0 and rep["2_pred_nan"] == 0
                   and rep["3_pred_nan"] == 0 and not rep["2_fired"] and not rep["3_fired"] and rep["3b_fired"] == {"2021-09": ["업종"]})
    OUTR.mkdir(parents=True, exist_ok=True)
    (OUTR / "synthetic.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=str))


# ----------------------------------------------------------------- S9 보고 항목 (사전 등록, 결과로 설정 변경 금지)
A16 = [R + x for x in ("REV", "MOM3", "MOM6", "MOM12_2", "MOM12_6", "SIZE", "BM", "EP", "ROE", "TURNOVER", "MAX4_S",
                       "BETA_DG", "IVOL", "IR_EXP", "FX_EXP", "OIL_EXP")]
SECONDARY_ENS = ("ridge+gbrt+rf", "ridge+gbrt+rf+mlp", "gbrt+mlp", "ridge+rf")   # 보고 전용 다른 앙상블 (사전 고정)
EXDIV_MONTHS = ("03", "04")                                                       # 배당락 이동 월 (보고 전용)


def _period_stats(I: pd.Series, years) -> dict:
    from src.xswap import nw
    I = I.dropna(); y0 = str(years[0])
    out = {}
    for k, start in ((f"T{12 * len(years)}", y0), (f"T{12 * (len(years) - 1)}", str(years[1])), (f"T{12 * (len(years) - 2)}", str(years[2]))):
        v = I[I.index >= start]; m, t, _ = nw(v.to_numpy()); out[k] = {"mean": float(m), "t": float(t), "months": int(len(v))}
    out["by_year"] = {k: float(v) for k, v in I.groupby(I.index.str[:4]).mean().items()}
    out["pos_month_share"] = float((I > 0).mean())
    return out


def _diff(a: pd.Series, b: pd.Series, years) -> dict:
    from src.xswap import nw
    d = (a - b).dropna(); m, t, _ = nw(d.to_numpy())
    from scipy.stats import norm
    yrs = d.groupby(d.index.str[:4]).mean()
    return {"delta": float(m), "t": float(t), "p_two_sided": float(2 * (1 - norm.cdf(abs(t)))) if np.isfinite(t) else None,
            "delta_last3y": float(d[d.index >= str(years[1])].mean()), "delta_last2y": float(d[d.index >= str(years[2])].mean()),
            "years_pos": f"{int((yrs > 0).sum())}/{len(yrs)}"}


def dividend_timing(fy_years) -> pd.DataFrame:
    """보고 전용: 결산 배당(DPS>0) 레코드의 회계분기·공시일·첫 사용 예측월 (기업별 실제 공시일 규칙 점검)."""
    from src.s4_build import _L
    from src.factors.dividend import div_records
    L = _L(["dps", "div", "ni", "equity_all", "avail_e"])
    rec, _ = div_records(L["dps"], L["div"], L["ni"], L["equity_all"], L["avail_e"])
    d = rec[(rec["item"] == "dps") & (rec["value"] > 0)].copy()
    d["period_end"] = pd.to_datetime(d["period_end"]); d["available_at"] = pd.to_datetime(d["available_at"])
    d = d[d["period_end"].dt.year.isin(fy_years)]
    d["first_use_month"] = (d["available_at"].dt.to_period("M") + 1).astype(str)
    return d[["asset_id", "fiscal_year", "fiscal_quarter", "period_end", "value", "available_at", "first_use_month"]]


def evaluate(df, years, out_dir: Path, div_years=None) -> dict:
    """주 결과 + S9 보고 항목. test()와 dry_run()이 같은 함수를 쓴다."""
    from src.final_sets import B24, TUNED_B
    from src.interaction import holm
    from src.xswap import combo_ics, ic
    out_dir.mkdir(parents=True, exist_ok=True)
    allp, P_all, log = [], {}, {}
    for y in years:
        o, info = run_year(df, y)                                         # 주 결과 (가드 포함)
        allp.append(o.assign(fit_end=f"{y - 1}-12"))
        for m, p in info["P"].items():
            p.to_csv(out_dir / f"pred_{m}_{y}.csv.gz", index=False)
        info["missing_eval"].round(4).to_csv(out_dir / f"missing_{y}.csv")
        log[y] = {"fired": info["fired"], "warn": info["warn"]}
        # 보고 전용 (가드 없이 같은 학습 기간)
        P35 = {**info["P"], **fit_predict(df, y, F35, models=("rf", "mlp"))}
        Pb = fit_predict(df, y, B24, models=("ridge", "gbrt"), params=TUNED_B)   # B24는 B″ 튜닝값
        Pa = fit_predict(df, y, A16, models=("ridge", "gbrt"), params={})        # A16은 기본값
        for tag, P in (("F35", P35), ("B24", Pb), ("A16", Pa)):
            for m, p in P.items():
                P_all.setdefault((tag, m), []).append(p)
    E = pd.concat(allp); E.to_csv(out_dir / "pred_final_ridge+gbrt.csv.gz", index=False)
    I_main = ic(E); I_main.to_csv(out_dir / "monthly_ic_main.csv")
    cat = {k: pd.concat(v) for k, v in P_all.items()}
    I35 = combo_ics({m: cat[("F35", m)] for m in ("ridge", "gbrt", "rf", "mlp")}, combos=["ridge+gbrt", *SECONDARY_ENS])
    Ib = combo_ics({m: cat[("B24", m)] for m in ("ridge", "gbrt")}, combos=["ridge+gbrt"])
    Ia = combo_ics({m: cat[("A16", m)] for m in ("ridge", "gbrt")}, combos=["ridge+gbrt"])
    rep = {"main_F35_ridge+gbrt": _period_stats(I_main, years), "guard": log,
           "note_main_vs_unguarded_max_abs_ic_diff": float((I_main - I35["ridge+gbrt"]).abs().max())}
    comps = {"F35 − B24 (상호작용 효과)": (I_main, Ib["ridge+gbrt"]), "F35 − A16 (입력 확장 전체)": (I_main, Ia["ridge+gbrt"])}
    comps.update({f"{e} − ridge+gbrt": (I35[e], I35["ridge+gbrt"]) for e in SECONDARY_ENS})
    D = {k: _diff(a, b, years) for k, (a, b) in comps.items()}
    ps = pd.Series({k: v["p_two_sided"] for k, v in D.items()}).fillna(1.0)
    for k, v in holm(ps).items():
        D[k]["p_holm"] = float(v)
    rep["secondary_report_only"] = D
    rep["levels_report_only"] = {"B24_ridge+gbrt": _period_stats(Ib["ridge+gbrt"], years),
                                 "A16_ridge+gbrt": _period_stats(Ia["ridge+gbrt"], years),
                                 **{f"F35_{e}": _period_stats(I35[e], years) for e in SECONDARY_ENS}}
    mm = I_main.index.str[5:7]
    rep["exdiv_months_report_only"] = {"months": list(EXDIV_MONTHS), "ic_exdiv_months": float(I_main[mm.isin(EXDIV_MONTHS)].mean()),
                                       "ic_other_months": float(I_main[~mm.isin(EXDIV_MONTHS)].mean()),
                                       "note": "기간 중 배당락 이동은 2023년 결산분부터(2024년 3~4월 이후). 연도별 값은 monthly_ic_main.csv"}
    pd.DataFrame({"main": I_main, **{f"F35_{c}": I35[c] for c in I35.columns}, "B24": Ib["ridge+gbrt"], "A16": Ia["ridge+gbrt"]}).to_csv(out_dir / "monthly_ic_all.csv")
    if div_years:
        dt = dividend_timing(div_years); dt.to_csv(out_dir / "dividend_timing.csv.gz", index=False)
        q4 = dt[dt["period_end"].dt.month == 12]
        rep["dividend_timing_report_only"] = {"records": int(len(dt)), "dec_fy_q4_records": int(len(q4)),
                                              "first_use_month_dist_dec_q4": q4["first_use_month"].str[5:7].value_counts().sort_index().to_dict(),
                                              "by_quarter_month": dt["period_end"].dt.month.value_counts().sort_index().to_dict()}
    rep["nlp_fusion"] = "S10-b: 2022~2025 공시 팩터 도착 후 S9 고정 규칙(149 Full, alpha 10)으로 별도 실행"
    (out_dir / "test_result.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    return rep


def test():
    """S10 전용: 최종 Test 한 번. 결과를 보고 설정을 바꾸지 않는다."""
    from src.s4_build import W
    if "--confirm-test-access" not in sys.argv or data_end() != pd.Timestamp("2026-01-01"):
        raise SystemExit("S10에서만: TEAM08_DATA_END=2026-01-01 python -m src.test_runner test --confirm-test-access")
    df = load(W() / "panel_F35.csv.gz")
    rep = evaluate(df, (2022, 2023, 2024, 2025), W().parents[1] / "s10", div_years=(2022, 2023, 2024))
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=str)[:6000])


def dry_run():
    """Test 자료 없이 실행 경로만 점검: 2021 이하 패널의 2018~2021을 +4년 옮긴 가짜 행으로 evaluate() 전체를 돌린다.
    수치는 의미 없음(복사본). 오류·형식·산출물 확인용."""
    from src.s4_build import W
    assert data_end() == pd.Timestamp("2022-01-01")
    df = load(W() / "panel_F35.csv.gz")
    fake = df[df["date"] >= "2018-01"].copy()
    fake["date"] = (pd.PeriodIndex(fake["date"], freq="M") + 48).astype(str)
    df2 = pd.concat([df, fake], ignore_index=True)
    rep = evaluate(df2, (2022, 2023, 2024, 2025), Path("/home/claude/work/s10_dryrun"), div_years=(2018, 2019, 2020))
    print(json.dumps({k: v for k, v in rep.items() if k != "guard"}, ensure_ascii=False, indent=1, default=str)[:5000])

# ----------------------------------------------------------------- 2026 상반기 추가 평가 (교수님 실행, 2026-12-07 결정)
def _fit_rows(df, y, cols, eval_mask, models=MODELS, params=None):
    """fit_predict와 같은 학습(2015-07 ~ (y−1)-12, 정답 있는 행)으로, 정답이 없는 행까지 예측한다."""
    from src.interaction import _fit_predict
    from src.pipeline import make_train_target
    usable = df[(df["period"] == "train") & df["target"].notna()]
    tr = usable[(usable["date"] >= TRAIN_START) & (usable["date"] <= f"{y - 1}-12")]
    ev = df[eval_mask]
    d = {"X_train": tr[list(cols)], "y_train": make_train_target(tr, "rank", DEFAULT_CONFIG), "X_valid": ev[list(cols)]}
    return {m: ev[["date", "asset_id", "target"]].assign(
        prediction=_fit_predict(m, d, (TUNED if params is None else params).get(m, {}), MLP_SEEDS),
        fit_end=f"{y - 1}-12") for m in models}


def predict_year(df, y, return_models=False):
    """평가 연도 y의 모든 상장 종목(팩터 하나 이상 있음)을 예측. 정답이 없어도 됨. 가드·대체 모델은 run_year와 같음."""
    months = sorted(df.loc[df["date"].str[:4] == str(y), "date"].unique())
    em = (df["date"].str[:4] == str(y)) & universe(df)
    P0 = _fit_rows(df, y, F35, em)
    base = ensemble(P0)
    bm = bundle_missing(df, months)
    fired = {t: sorted(b for b in BUNDLES if bm.loc[t, b] >= GUARD) for t in months}
    fired = {t: b for t, b in fired.items() if b}
    out = base.copy(); out["model_cols"] = "F35"
    for key in sorted({tuple(b) for b in fired.values()}):
        cols = cols_without(set().union(*(BUNDLES[b] for b in key)))
        E = ensemble(_fit_rows(df, y, cols, em)).set_index(["date", "asset_id"])["prediction"]
        ms = [t for t, b in fired.items() if tuple(b) == key]
        sel = out["date"].isin(ms)
        out.loc[sel, "prediction"] = out.loc[sel].set_index(["date", "asset_id"]).index.map(E).to_numpy()
        out.loc[sel, "model_cols"] = "F35 − " + "·".join(key) + f" ({len(cols)}개)"
    evm, trmax, warn = missing_log(df, y)
    info = {"fired": fired, "warn": warn, "missing_eval": evm, "months": months}
    return (out, info, P0) if return_models else (out, info)


def predict(year: int, out_dir: Path, df=None) -> dict:
    """예측 파일 저장 → SHA256 기록 → (정답이 있으면) 그 뒤 IC 계산."""
    import hashlib
    from src.xswap import ic
    from src.s4_build import W
    df = load(W() / "panel_F35.csv.gz") if df is None else df
    out_dir.mkdir(parents=True, exist_ok=True)
    out, info, P = predict_year(df, year, return_models=True)
    f = out_dir / f"predictions_{year}.csv"
    out[["date", "asset_id", "prediction", "model_cols"]].sort_values(["date", "prediction"], ascending=[True, False]) \
        .to_csv(f, index=False)
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    info["missing_eval"].round(4).to_csv(out_dir / f"missing_{year}.csv")
    rep = {"year": year, "months": info["months"], "n_predictions": int(len(out)), "predictions_sha256": sha,
           "guard_fired": info["fired"], "missing_warn": info["warn"]}
    for m, p in P.items():                                                # 모델별 원 예측 (교수님 재계산용)
        p[["date", "asset_id", "prediction"]].to_csv(out_dir / f"raw_{m}_{year}.csv", index=False)
    lab = out.dropna(subset=["target"])
    if len(lab):
        # Test와 같은 방법: 수익률이 있는 종목만으로 모델별 순위를 다시 매겨 1:1 평균(가드 발동 달은 대체 모델 예측 그대로)
        if info["fired"]:
            I = ic(lab)
            rep["ic_method"] = "가드 발동 → 전체 상장 종목 기준 앙상블 점수로 계산"
        else:
            I = ic(ensemble({m: p.dropna(subset=["target"]) for m, p in P.items()}))
            rep["ic_method"] = "수익률 있는 종목만으로 순위 재계산 (Test와 동일)"
        I.to_csv(out_dir / f"monthly_ic_{year}.csv")
        rep["ic"] = {"mean": float(I.mean()), "by_month": {k: float(v) for k, v in I.items()},
                     "rows_with_target": int(len(lab))}
    (out_dir / f"predict_{year}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    return rep


def predict_cli():
    """교수님 실행: TEAM08_DATA_END=2026-07-01 python -m src.test_runner predict --year 2026 --confirm-extra-access"""
    from src.s4_build import W
    y = int(sys.argv[sys.argv.index("--year") + 1]) if "--year" in sys.argv else 2026
    if "--confirm-extra-access" not in sys.argv or data_end() <= pd.Timestamp(f"{y}-01-01"):
        raise SystemExit("추가 평가 전용: TEAM08_DATA_END를 평가 기간 뒤로 두고 --confirm-extra-access 를 지정하세요.")
    rep = predict(y, W().parents[1] / f"predict_{y}")
    print(json.dumps({k: v for k, v in rep.items() if k != "missing_warn"}, ensure_ascii=False, indent=1, default=str)[:3000])


def predict_check():
    """보고 전용 점검(2021 이하 자료): ① predict 경로 = run_year 경로 (2021, 정답 있는 행) ② 정답 없는 가짜 2026 상반기 행 예측."""
    from src.s4_build import W
    assert data_end() == pd.Timestamp("2022-01-01")
    df = load(W() / "panel_F35.csv.gz")
    a, _ = run_year(df, 2021)
    b, _ = predict_year(df, 2021)
    m = a.merge(b, on=["date", "asset_id"], suffixes=("_r", "_p"))
    from src.xswap import ic
    r2 = predict(2021, Path("/home/claude/work/predict_check_2021"), df=df)
    r1 = {"rows_run_year": len(a), "rows_predict": len(b), "predict_extra_rows_without_target": int(b["target"].isna().sum()),
          "ic_run_year": float(ic(a).mean()), "ic_predict_path": r2["ic"]["mean"],
          "ic_abs_diff": abs(float(ic(a).mean()) - r2["ic"]["mean"])}
    fake = df[df["date"] >= "2018-01"].copy(); fake["date"] = (pd.PeriodIndex(fake["date"], freq="M") + 48).astype(str)
    h1 = df[(df["date"] >= "2021-01") & (df["date"] <= "2021-06")].copy()
    h1["date"] = (pd.PeriodIndex(h1["date"], freq="M") + 60).astype(str); h1["target"] = np.nan
    df2 = pd.concat([df, fake, h1], ignore_index=True)
    rep = predict(2026, Path("/home/claude/work/predict_check_2026"), df=df2)
    out = {"same_as_run_year_2021": r1, "fake_2026": {k: rep[k] for k in ("months", "n_predictions", "guard_fired")},
           "fake_2026_has_ic": "ic" in rep}
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))

if __name__ == "__main__":
    {"rehearsal": rehearsal, "synthetic": synthetic, "test": test, "dry_run": dry_run, "predict": predict_cli, "predict_check": predict_check}[sys.argv[1]]()
