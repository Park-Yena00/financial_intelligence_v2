"""S2 보완 (가) 업종 ② 축소판 S2: 업종 내 버전 2개를 B′ 위 추가 후보로 평가 (2026-12-01, PIPELINE 사전 기록).

  python -m src.ind_eval build      # IND_cfp·IND_BETA_DG 구성 → 패널 저장, 구성 누수 교란
  python -m src.ind_eval single     # I1 단일 IC
  python -m src.ind_eval add1       # I2 하나씩 추가 (+ 위약 1개, Holm 2개)
  python -m src.ind_eval bundle     # I3 2개 묶음 (+ 위약 2개)
  python -m src.ind_eval drop1      # I4 B′+2에서 하나씩 빼기
  python -m src.ind_eval stepwise   # I5 walk-forward 단계적 선택 (ε 0.00141)
  python -m src.ind_eval judge      # 판정
  python -m src.ind_eval tvn        # I6 학습 IC − 다음 해 IC (보고)
  python -m src.ind_eval leak       # I7 모델 교란
  python -m src.ind_eval cd         # 채택 시 C″·D″ 재계산 (보고)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG
from src.folds import Fold
from src.industry_diag import OUT as IND, _grp_pct, factor_signs, merge_small
from src.interaction import _fit_predict, holm, wf_fold
from src.model import MLP_SEEDS
from src.newf_eval import diff_row, judge, preds
from src.pipeline import split_fold
from src.preprocess import rank_by_month
from src.recheck import slim
from src.s2_calib import R, judge_series, _preds
from src.s2_eval import EVAL, F24, plc_cols
from src.stage2_panel import load_panel
from src.xswap import combo_ics, ic, nw

DIV_PANEL = Path("/home/claude/work/divf/factor_panel_div_2001-2021.csv.gz")
OUT = IND / "eval"
PANEL = OUT / "panel_ind_2001-2021.csv.gz"
M_SMALL = 10                                    # calib2 확정값 (변경 금지)
SRC = {"IND_cfp": "cfp", "IND_BETA_DG": "BETA_DG"}
CANDS = list(SRC)
CV = [R + x for x in CANDS]
BP = F24 + [R + "DY_Z3Y"]                       # B′
M3 = ("ridge", "gbrt", "rf")
CMB = ["ridge+gbrt", "ridge+rf"]
JC = ["ridge", "ridge+gbrt", "ridge+rf"]
EPS = 0.00141
MAX_ADOPT = 2


# ---------------------------------------------------------------- 구성

def ind_values(df: pd.DataFrame, lab: pd.DataFrame) -> pd.DataFrame:
    """같은 달·같은 업종(t−1월 말) 안 백분위 → 월별 순위. 수익률 미사용."""
    d = df[["date", "asset_id"] + [f"f_raw_{s}" for s in SRC.values()]].merge(lab, on=["date", "asset_id"], how="left")
    out = pd.DataFrame(index=df.index)
    for name, src in SRC.items():
        v = np.full(len(d), np.nan)
        x = d[f"f_raw_{src}"].to_numpy(float); g = d["ind"].to_numpy(object)
        for t, idx in d.groupby("date").indices.items():
            ok = idx[np.isfinite(x[idx]) & pd.notna(g[idx])]
            if len(ok) < 2:
                continue
            v[ok] = _grp_pct(x[ok], merge_small(g[ok].astype(str), M_SMALL))
        out[R + name] = rank_by_month(pd.Series(v, index=df.index), df["date"], DEFAULT_CONFIG.rank_low, DEFAULT_CONFIG.rank_high)
    return out


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_panel(DIV_PANEL)
    lab = pd.read_csv(IND / "labels_KRXDn.csv.gz", dtype={"asset_id": str})
    lab = lab[lab["date"] < "2022-01"]            # 2021-12월 말 업종은 2022-01 행용 → 쓰지 않음
    V = ind_values(df, lab)
    p = pd.concat([df, V], axis=1)
    assert p["date"].max() < "2022-01"
    p.rename(columns={"target": "ret_t"}).drop(columns="period").to_csv(PANEL, index=False)
    s = p[(p["date"] >= "2015-07") & p["target"].notna()]
    rep = {"missing_pct_2015_07": {c: round(100 * s[R + c].isna().mean(), 2) for c in CANDS},
           "missing_pct_src": {c: round(100 * s[f"f_raw_{v}"].isna().mean(), 2) for c, v in SRC.items()},
           "rank_corr_with_src": {c: float(s.groupby("date")[[R + c, R + v]].corr(method="spearman").xs(R + c, level=1)[R + v].mean())
                                  for c, v in SRC.items()}}
    # 구성 누수 교란: 2021-01 이후 행의 원값·업종을 바꿔도 이전 행 불변
    rng = np.random.default_rng(83)
    d2 = df.copy(); fut = (d2["date"] >= "2021-01").to_numpy()
    for v in SRC.values():
        d2.loc[fut, f"f_raw_{v}"] = rng.uniform(-5, 5, fut.sum())
    lab2 = lab.copy(); lf = lab2["date"] >= "2021-01"
    lab2.loc[lf, "ind"] = rng.permutation(lab2.loc[lf, "ind"].to_numpy())
    V2 = ind_values(d2, lab2)
    rep["leak_rows_lt_2021_unchanged"] = {c: bool(np.allclose(V.loc[~fut, R + c].fillna(-9), V2.loc[~fut, R + c].fillna(-9)))
                                          for c in CANDS}
    (OUT / "build_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1)); print(rep)


# ---------------------------------------------------------------- 공통

def J(df, cols, tag):
    return judge(combo_ics(preds(df, cols, M3, tag, EVAL), combos=CMB), JC)


def J0(df):
    return J(df, BP, "dv_Bprime")


def table(df, base_J, specs):
    rows = []
    for name, cols in specs.items():
        r = diff_row(J(df, cols, f"ix_{name}"), base_J, name); rows.append(r)
        print(name, round(r["V48"], 5), flush=True)
    return pd.DataFrame(rows)


def single(df):
    sg = factor_signs(); rows = []
    for c, src in SRC.items():
        for name, col in ((c, R + c), (src, R + src)):
            s = df[df["target"].notna()]
            v = ic(s[["date", "asset_id", "target"]].assign(prediction=sg[src] * s[col]).dropna())
            r = {"factor": name, "sign": sg[src]}
            for k, (a, b) in {"V48": ("2018-01", "2021-12"), "V36": ("2019-01", "2021-12"), "V24": ("2020-01", "2021-12"),
                              "E": ("2001-01", "2014-12")}.items():
                m, t, _ = nw(v[(v.index >= a) & (v.index <= b)].to_numpy()); r[k] = m; r[f"t_{k}"] = t
            for y in (2018, 2019, 2020, 2021):
                r[f"y{y}"] = v[v.index.str[:4] == str(y)].mean()
            rows.append(r)
    T = pd.DataFrame(rows); T.to_csv(OUT / "I1_single.csv", index=False); print(T.round(4).to_string(index=False))


def add1(df):
    d, plc = plc_cols(df, 2)
    specs = {f"ADD_{x}": BP + [R + x] for x in CANDS}
    specs["ADD_PLC1"] = BP + plc[:1]
    T = table(d, J0(d), specs)
    m = ~T["spec"].str.contains("PLC")
    T["p_holm_2"] = np.nan
    T.loc[m, "p_holm_2"] = holm(T.loc[m, "p_one_V48"]).values
    T.to_csv(OUT / "I2_add1.csv", index=False); print(T.round(4).to_string(index=False))


def bundle(df):
    d, plc = plc_cols(df, 2)
    T = table(d, J0(d), {"BND_both": BP + CV, "BND_PLC2": BP + plc[:2]})
    T["placebo_same_n_V48"] = [T.set_index("spec").loc["BND_PLC2", "V48"] if s == "BND_both" else np.nan for s in T["spec"]]
    T.to_csv(OUT / "I3_bundle.csv", index=False); print(T.round(4).to_string(index=False))


def drop1(df):
    full = J(df, BP + CV, "ix_BND_both")
    rows = []
    for x in CANDS:
        r = diff_row(full, J(df, BP + [c for c in CV if c != R + x], f"ix_DROP_{x}"), f"DROP_{x}"); rows.append(r)
    T = pd.DataFrame(rows); T.to_csv(OUT / "I4_drop1.csv", index=False); print(T.round(4).to_string(index=False))


def _inner(df, cols, Y, cache):
    key = json.dumps([Y, sorted(cols)])
    if key not in cache:
        fold = Fold(f"in{Y}", "2015-07", f"{Y - 2}-12", f"{Y - 1}-01", f"{Y - 1}-12")
        d = split_fold(slim(df, cols), fold, cols, target="rank", config=DEFAULT_CONFIG)
        cache[key] = float(judge_series(_preds(d, cols, M3)).mean())
    return cache[key]


def stepwise(df):
    cf = OUT / "I5_inner_cache.json"
    cache = json.loads(cf.read_text()) if cf.exists() else {}
    save = lambda: cf.write_text(json.dumps(cache))
    out = []
    for Y in (2019, 2020, 2021):
        sel = []; cur = _inner(df, BP, Y, cache); save()
        while True:
            best, bg = None, -np.inf
            for c in CV:
                if c in sel:
                    continue
                g = _inner(df, BP + sel + [c], Y, cache) - cur; save()
                if g > bg:
                    best, bg = c, g
            if best is None or bg < EPS:
                break
            sel.append(best); cur += bg
        out.append({"year": Y, "method": "forward", "selected": [c[len(R):] for c in sel]})
        keep = list(CV); cur = _inner(df, BP + keep, Y, cache); save()
        while keep:
            best, bl = None, np.inf
            for c in keep:
                loss = cur - _inner(df, BP + [x for x in keep if x != c], Y, cache); save()
                if loss < bl:
                    best, bl = c, loss
            if bl >= EPS:
                break
            keep.remove(best); cur -= bl
        out.append({"year": Y, "method": "backward", "selected": [c[len(R):] for c in keep]})
        print(out[-2:], flush=True)
    base = J0(df)
    for o in out:
        if o["selected"]:
            name = "+".join(sorted(o["selected"]))
            Jy = J(df, BP + [R + x for x in o["selected"]], f"ix_SW_{name}")
            g = (Jy - base).dropna(); o["gain_Y"] = float(g[g.index.str[:4] == str(o["year"])].mean())
        else:
            o["gain_Y"] = 0.0
    T = pd.DataFrame(out); T["selected"] = T["selected"].apply(lambda s: ",".join(s))
    T.to_csv(OUT / "I5_stepwise.csv", index=False); print(T.to_string(index=False))


def decide():
    A1 = pd.read_csv(OUT / "I2_add1.csv").set_index("spec")
    B = pd.read_csv(OUT / "I3_bundle.csv").set_index("spec")
    D = pd.read_csv(OUT / "I4_drop1.csv").set_index("spec")
    SW = pd.read_csv(OUT / "I5_stepwise.csv").fillna({"selected": ""})
    plc1 = A1.loc["ADD_PLC1", "V48"]; b = B.loc["BND_both"]
    bundle_ok = bool(b["V48"] > 0 and b["pass"] and b["V48"] > b["placebo_same_n_V48"])
    rows = []
    for x in CANDS:
        a = A1.loc[f"ADD_{x}"]
        single_ok = bool(a["V48"] > 0 and a["pass"] and a["V48"] > plc1)
        holm_adopt = bool(a["p_holm_2"] < 0.05 and single_ok)
        dr = D.loc[f"DROP_{x}"]; drop_ok = bool(dr["V48"] > 0 and dr["pass"])
        sel = {m: int(sum(x in s.split(",") for s in SW[SW["method"] == m]["selected"])) for m in ("forward", "backward")}
        step_ok = max(sel.values()) >= 2
        w = SW[SW["selected"].apply(lambda s: x in s.split(","))]
        wf_ok = len(w) > 0 and w["gain_Y"].mean() > 0
        combo = bundle_ok or drop_ok or step_ok
        verdict = "채택(단독)" if holm_adopt else ("채택(조합)" if combo and wf_ok and (single_ok or bundle_ok) else
                                                ("후보" if combo or single_ok else "제외"))
        rows.append({"factor": x, "add_V48": a["V48"], "add_t": a["t_V48"], "add_pass": bool(a["pass"]), "p_holm_2": a["p_holm_2"],
                     "single_ok": single_ok, "bundle_ok": bundle_ok, "drop_V48": dr["V48"], "drop_ok": drop_ok,
                     "stepwise_sel": f"{sel['forward']}/{sel['backward']}", "step_ok": step_ok, "wf_n": len(w),
                     "wf_gain": w["gain_Y"].mean() if len(w) else np.nan, "verdict": verdict,
                     "n_selected": sel["forward"] + sel["backward"]})
    F = pd.DataFrame(rows)
    adopted = F[F["verdict"].str.startswith("채택")].sort_values(["n_selected", "add_V48"], ascending=False)
    keep = adopted["factor"].tolist()[:MAX_ADOPT]
    F["in_B2"] = F["factor"].isin(keep); F.to_csv(OUT / "judge_ind.csv", index=False)
    rep = {"adopted": adopted["factor"].tolist(), "B2_added": keep, "dropped": [x for x in CANDS if x not in keep]}
    (OUT / "judge_ind.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(F.round(5).to_string(index=False)); print(rep)


def _sets():
    s = {"B'": BP, "B'+2": BP + CV}
    p = OUT / "judge_ind.json"
    if p.exists():
        k = json.loads(p.read_text())["B2_added"]
        if k and len(k) < 2:
            s["B''"] = BP + [R + x for x in k]
    return s


def tvn(df):
    rows = []
    for name, cols in _sets().items():
        s = slim(df, cols)
        for y in (2018, 2019, 2020, 2021):
            dd = split_fold(s, wf_fold(y), cols, target="rank", config=DEFAULT_CONFIG)
            mt = dd["meta_train"].assign(target=s.loc[dd["X_train"].index, "target"].values)
            for m in ("ridge", "gbrt", "rf", "mlp"):
                pv, ms = _fit_predict(m, dd, {}, MLP_SEEDS, return_models=True)
                ptr = np.mean([mm.predict(dd["X_train"]) for mm in ms], axis=0)
                rows.append({"set": name, "year": y, "model": m, "ic_train": ic(mt.assign(prediction=ptr)).mean(),
                             "ic_next": ic(dd["meta_valid"].assign(target=dd["y_valid"].values, prediction=pv)).mean()})
            print(name, y, flush=True)
    T = pd.DataFrame(rows); T["gap"] = T["ic_train"] - T["ic_next"]
    T.to_csv(OUT / "I6_tvn.csv", index=False)
    print(T.groupby(["set", "model"])["gap"].mean().unstack().round(3).to_string())


def leak(df):
    cols = BP + CV
    rng = np.random.default_rng(39)

    def run(dd, years):
        P = {}; s = slim(dd, cols)
        for y in years:
            sp = split_fold(s, wf_fold(y), cols, target="rank", config=DEFAULT_CONFIG)
            for m in M3:
                P.setdefault(m, []).append(pd.Series(_fit_predict(m, sp, {}, MLP_SEEDS), index=sp["X_valid"].index))
        return {m: pd.concat(v) for m, v in P.items()}
    base = run(df, (2018, 2019, 2020))
    p = df.copy(); fut = p["date"] > "2020-12"
    fcols = [c for c in p.columns if c.startswith("f_raw_") or c.startswith("f_rank_")] + ["target"]
    p.loc[fut, fcols] = p.loc[fut, fcols].to_numpy() * rng.uniform(0.3, 3.0, (fut.sum(), len(fcols)))
    new = run(p, (2018, 2019, 2020))
    rows = [{"check": "2020-12 이후 교란 → 2018~2020 예측", "model": m, "max_abs_diff": float((base[m] - new[m]).abs().max())}
            for m in base]
    for y in (2018, 2019, 2020, 2021):
        q = df.copy(); yy = q["date"].str[:4] == str(y)
        q.loc[yy, "target"] = q.loc[yy, "target"].to_numpy() * rng.uniform(-3, 3, yy.sum())
        b = run(df, (y,)); n = run(q, (y,))
        rows += [{"check": f"{y}년 정답 교란 → {y} 예측", "model": m, "max_abs_diff": float((b[m] - n[m]).abs().max())} for m in b]
    T = pd.DataFrame(rows); T["pass_1e-12"] = T["max_abs_diff"] <= 1e-12
    T.to_csv(OUT / "I7_leak.csv", index=False); print(T.to_string(index=False))


def cd(df):
    from src.s2_inter import NINE, add_terms, col
    rep = json.loads((OUT / "judge_ind.json").read_text())
    B2 = BP + [R + x for x in rep["B2_added"]]
    terms11 = [t for t in json.loads(Path("/home/claude/work/s2/S2_judge.json").read_text())["terms_candidate"] if t not in NINE]
    d = add_terms(df, list(dict.fromkeys(NINE + terms11)))
    b0 = J(d, BP, "dv_Bprime"); b2 = J(d, B2, "ix_B2")
    specs = {"B''-B'": (B2, b0, "ix_B2"),
             "C''(B''+9)": (B2 + [col(t) for t in NINE], b2, "ix_C_B2"),
             "D''(B''+11)": (B2 + [col(t) for t in terms11], b2, "ix_D_B2")}
    rows = []
    for name, (cols, base, tag) in specs.items():
        r = diff_row(J(d, cols, tag), base, name); rows.append(r); print(name, round(r["V48"], 5), flush=True)
    T = pd.DataFrame(rows); T.to_csv(OUT / "CD_recompute.csv", index=False); print(T.round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build", "single", "add1", "bundle", "drop1", "stepwise", "judge", "tvn", "leak", "cd"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.step == "build":
        build()
    elif a.step == "judge":
        decide()
    else:
        df = load_panel(PANEL)
        {"single": single, "add1": add1, "bundle": bundle, "drop1": drop1, "stepwise": stepwise, "tvn": tvn,
         "leak": leak, "cd": cd}[a.step](df)
