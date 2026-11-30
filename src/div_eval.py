"""S2 보완 (나) 배당 팩터 축소판 S2 평가 (2026-12-01, 계획서 4절).

  python -m src.div_eval single      # D1 단일 IC·달별 IC, D2 VIF
  python -m src.div_eval add1        # D3 하나씩 추가 (+ 위약 1개)
  python -m src.div_eval bundle      # D4 소묶음·전부 (+ 같은 개수 위약)
  python -m src.div_eval drop1       # D5 B+9에서 하나씩 빼기
  python -m src.div_eval stepwise    # D6 walk-forward 단계적 선택 (ε 0.00141)
  python -m src.div_eval judge       # 판정 (채택만 B′)
  python -m src.div_eval tvn         # D8 학습 IC − 다음 해 IC (보고)
  python -m src.div_eval leak        # D9 누수 교란
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG
from src.factors.dividend import DIV_COLS, DIV_SIGN
from src.folds import Fold
from src.interaction import _fit_predict, holm, wf_fold
from src.model import MLP_SEEDS
from src.newf_eval import diff_row, judge, preds
from src.pipeline import split_fold
from src.recheck import slim
from src.s2_calib import R, judge_series, _preds
from src.s2_eval import EVAL, F24, plc_cols
from src.stage2_panel import load_panel
from src.xswap import combo_ics, ic, nw

PANEL = Path("/home/claude/work/divf/factor_panel_div_2001-2021.csv.gz")
OUT = Path("/home/claude/work/divf/eval")
M3 = ("ridge", "gbrt", "rf")
CMB = ["ridge+gbrt", "ridge+rf"]
JC = ["ridge", "ridge+gbrt", "ridge+rf"]
EPS = 0.00141
DV = [R + x for x in DIV_COLS]
BUNDLES = {"수익률형": ["DY", "DY_Z3Y", "SUST_DIV"], "정책형": ["DPS_G", "PAYOUT_D3Y"],
           "안정형": ["DIV_STREAK", "DIV_PAYER"], "성향형": ["PAYOUT", "DIV_EQ"], "전부9": DIV_COLS}
MAX_ADOPT = 3


def J(df, cols, tag):
    return judge(combo_ics(preds(df, cols, M3, tag, EVAL), combos=CMB), JC)


def J0(df):
    return J(df, F24, "s2_F24")


def table(df, base_J, specs):
    rows = []
    for name, cols in specs.items():
        r = diff_row(J(df, cols, f"dv_{name}"), base_J, name); rows.append(r)
        print(name, round(r["V48"], 5), flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- D1·D2

def single(df):
    rows = []
    for x in DIV_COLS:
        s = df[df["target"].notna()]
        P = s[["date", "asset_id", "target"]].assign(prediction=DIV_SIGN[x] * s[R + x]).dropna()
        v = ic(P)
        r = {"factor": x, "sign": DIV_SIGN[x]}
        for c, (a, b) in {"V48": ("2018-01", "2021-12"), "V36": ("2019-01", "2021-12"), "V24": ("2020-01", "2021-12"),
                          "E": ("2001-01", "2014-12")}.items():
            m, t, _ = nw(v[(v.index >= a) & (v.index <= b)].to_numpy()); r[c] = m; r[f"t_{c}"] = t
        w = v[(v.index >= "2018-01") & (v.index <= "2021-12")]
        for y in (2018, 2019, 2020, 2021):
            r[f"y{y}"] = w[w.index.str[:4] == str(y)].mean()
        r["years_pos"] = int(sum(r[f"y{y}"] > 0 for y in (2018, 2019, 2020, 2021)))
        mo = v[(v.index >= "2015-07")]
        r["IC_DecJan_2015_21"] = mo[mo.index.str[5:].isin(["12", "01"])].mean()
        r["IC_other_2015_21"] = mo[~mo.index.str[5:].isin(["12", "01"])].mean()
        rows.append(r)
    T = pd.DataFrame(rows); T.to_csv(OUT / "D1_single.csv", index=False); print(T.round(4).to_string(index=False))
    s = df[(df["date"] >= "2015-07") & df["target"].notna()]
    cols = F24 + DV
    X = s[cols].fillna(0.0).to_numpy(); vif = {}
    for j, c in enumerate(cols):
        y = X[:, j]; Z = np.column_stack([np.ones(len(X)), np.delete(X, j, axis=1)])
        b, *_ = np.linalg.lstsq(Z, y, rcond=None); r2 = 1 - ((y - Z @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        vif[c[len(R):]] = 1 / (1 - r2) if r2 < 1 else np.inf
    pd.Series(vif, name="VIF").round(2).to_csv(OUT / "D2_vif.csv"); print(pd.Series(vif).sort_values().tail(10).round(2))


# ---------------------------------------------------------------- D3·D4·D5

def add1(df):
    d, plc = plc_cols(df, 9)
    specs = {f"ADD_{x}": F24 + [R + x] for x in DIV_COLS}
    specs["ADD_PLC1"] = F24 + plc[:1]
    T = table(d, J0(d), specs)
    T["p_holm_9"] = np.nan
    m = T["spec"].str.startswith("ADD_") & ~T["spec"].str.contains("PLC")
    T.loc[m, "p_holm_9"] = holm(T.loc[m, "p_one_V48"]).values
    T.to_csv(OUT / "D3_add1.csv", index=False); print(T.round(4).to_string(index=False))


def bundle(df):
    d, plc = plc_cols(df, 9)
    specs = {f"BND_{k}": F24 + [R + x for x in v] for k, v in BUNDLES.items()}
    specs.update({f"BND_PLC{n}": F24 + plc[:n] for n in sorted({len(v) for v in BUNDLES.values()})})
    T = table(d, J0(d), specs)
    pl = T[T["spec"].str.startswith("BND_PLC")].set_index("spec")["V48"]
    T["placebo_same_n_V48"] = [pl.get(f"BND_PLC{len(BUNDLES[s[4:]])}", np.nan) if s[4:] in BUNDLES else np.nan
                               for s in T["spec"]]
    T.to_csv(OUT / "D4_bundles.csv", index=False); print(T.round(4).to_string(index=False))


def drop1(df):
    full = J(df, F24 + DV, "dv_BND_전부9")
    rows = []
    for x in DIV_COLS:
        b = J(df, F24 + [c for c in DV if c != R + x], f"dv_DROP_{x}")
        r = diff_row(full, b, f"DROP_{x}"); rows.append(r); print(x, round(r["V48"], 5), flush=True)
    T = pd.DataFrame(rows); T.to_csv(OUT / "D5_drop1.csv", index=False); print(T.round(4).to_string(index=False))


# ---------------------------------------------------------------- D6 단계적 선택

def _inner(df, cols, Y, cache):
    key = json.dumps([Y, sorted(cols)])
    if key not in cache:
        fold = Fold(f"in{Y}", "2015-07", f"{Y - 2}-12", f"{Y - 1}-01", f"{Y - 1}-12")
        d = split_fold(slim(df, cols), fold, cols, target="rank", config=DEFAULT_CONFIG)
        cache[key] = float(judge_series(_preds(d, cols, M3)).mean())
    return cache[key]


def stepwise(df):
    cf = OUT / "D6_inner_cache.json"
    cache = json.loads(cf.read_text()) if cf.exists() else {}
    save = lambda: cf.write_text(json.dumps(cache))
    out = []
    for Y in (2019, 2020, 2021):
        sel = []; cur = _inner(df, F24, Y, cache); save()
        while True:
            best, bg = None, -np.inf
            for c in DV:
                if c in sel:
                    continue
                g = _inner(df, F24 + sel + [c], Y, cache) - cur; save()
                if g > bg:
                    best, bg = c, g
            if best is None or bg < EPS:
                break
            sel.append(best); cur += bg
        out.append({"year": Y, "method": "forward", "selected": [c[len(R):] for c in sel]})
        keep = list(DV); cur = _inner(df, F24 + keep, Y, cache); save()
        while keep:
            best, bl = None, np.inf
            for c in keep:
                loss = cur - _inner(df, F24 + [x for x in keep if x != c], Y, cache); save()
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
            Jy = J(df, F24 + [R + x for x in o["selected"]], f"dv_SW_{name}")
            g = (Jy - base).dropna(); o["gain_Y"] = float(g[g.index.str[:4] == str(o["year"])].mean())
        else:
            o["gain_Y"] = 0.0
    T = pd.DataFrame(out); T["selected"] = T["selected"].apply(lambda s: ",".join(s))
    T.to_csv(OUT / "D6_stepwise.csv", index=False); print(T.to_string(index=False))


# ---------------------------------------------------------------- 판정

def decide():
    A1 = pd.read_csv(OUT / "D3_add1.csv").set_index("spec")
    B = pd.read_csv(OUT / "D4_bundles.csv").set_index("spec")
    D = pd.read_csv(OUT / "D5_drop1.csv").set_index("spec")
    SW = pd.read_csv(OUT / "D6_stepwise.csv").fillna({"selected": ""})
    plc1 = A1.loc["ADD_PLC1", "V48"]
    rows = []
    for x in DIV_COLS:
        a = A1.loc[f"ADD_{x}"]
        single_ok = bool(a["V48"] > 0 and a["pass"] and a["V48"] > plc1)
        holm_adopt = bool(a["p_holm_9"] < 0.05 and single_ok)
        bnd = [k for k, v in BUNDLES.items() if x in v and k != "전부9"]
        bundle_ok = any(B.loc[f"BND_{k}", "V48"] > 0 and bool(B.loc[f"BND_{k}", "pass"])
                        and B.loc[f"BND_{k}", "V48"] > B.loc[f"BND_{k}", "placebo_same_n_V48"] for k in bnd)
        dr = D.loc[f"DROP_{x}"]; drop_ok = bool(dr["V48"] > 0 and dr["pass"])
        sel = {m: int(sum(x in s.split(",") for s in SW[SW["method"] == m]["selected"])) for m in ("forward", "backward")}
        step_ok = max(sel.values()) >= 2
        w = SW[SW["selected"].apply(lambda s: x in s.split(","))]
        wf_ok = len(w) > 0 and w["gain_Y"].mean() > 0
        placebo_ok = single_ok or bundle_ok
        combo = bundle_ok or drop_ok or step_ok
        verdict = "채택(단독)" if holm_adopt else ("채택(조합)" if combo and wf_ok and placebo_ok else
                                                ("후보" if combo or single_ok else "제외"))
        rows.append({"factor": x, "add_V48": a["V48"], "add_t": a["t_V48"], "p_holm_9": a["p_holm_9"], "single_ok": single_ok,
                     "bundle_ok": bundle_ok, "drop_V48": dr["V48"], "drop_ok": drop_ok,
                     "stepwise_sel": f"{sel['forward']}/{sel['backward']}", "step_ok": step_ok,
                     "wf_n": len(w), "wf_gain": w["gain_Y"].mean() if len(w) else np.nan, "verdict": verdict,
                     "n_selected": sel["forward"] + sel["backward"]})
    F = pd.DataFrame(rows)
    adopted = F[F["verdict"].str.startswith("채택")].sort_values(["n_selected", "add_V48"], ascending=False)
    keep = adopted["factor"].tolist()[:MAX_ADOPT]
    F["in_B_prime"] = F["factor"].isin(keep)
    F.to_csv(OUT / "judge_div.csv", index=False)
    rep = {"adopted": adopted["factor"].tolist(), "B_prime_added": keep, "dropped": [x for x in DIV_COLS if x not in keep]}
    (OUT / "judge_div.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(F.round(5).to_string(index=False)); print(rep)


# ---------------------------------------------------------------- D8·D9

def _sets():
    rep = json.loads((OUT / "judge_div.json").read_text())
    s = {"B": F24, "B+9": F24 + DV}
    if rep["B_prime_added"]:
        s["B'"] = F24 + [R + x for x in rep["B_prime_added"]]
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
    T.to_csv(OUT / "D8_tvn.csv", index=False)
    print(T.groupby(["set", "model"])["gap"].mean().unstack().round(3).to_string())


def leak(df):
    sets = _sets(); cols = sets.get("B'", sets["B+9"])
    rng = np.random.default_rng(37)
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
    T.to_csv(OUT / "D9_leak.csv", index=False); print(T.to_string(index=False))


# ---------------------------------------------------------------- 4-2 C′·D′ 재계산 (보고, 항 목록 불변)

def cd(df):
    from src.s2_inter import NINE, add_terms, col
    rep = json.loads((OUT / "judge_div.json").read_text())
    Bp = F24 + [R + x for x in rep["B_prime_added"]]
    terms11 = [t for t in json.loads(Path("/home/claude/work/s2/S2_judge.json").read_text())["terms_candidate"] if t not in NINE]
    d = add_terms(df, list(dict.fromkeys(NINE + terms11)))
    base_B = J(d, F24, "s2_F24"); base_Bp = J(d, Bp, "dv_Bprime")
    specs = {"C(B+9)": (F24 + [col(t) for t in NINE], base_B, "dv_C_B"),
             "D(B+11)": (F24 + [col(t) for t in terms11], base_B, "dv_D_B"),
             "B'-B": (Bp, base_B, "dv_Bprime"),
             "C'(B'+9)": (Bp + [col(t) for t in NINE], base_Bp, "dv_C_Bp"),
             "D'(B'+11)": (Bp + [col(t) for t in terms11], base_Bp, "dv_D_Bp")}
    rows = []
    for name, (cols, base, tag) in specs.items():
        r = diff_row(J(d, cols, tag), base, name); rows.append(r); print(name, round(r["V48"], 5), flush=True)
    T = pd.DataFrame(rows); T.to_csv(OUT / "CD_recompute.csv", index=False); print(T.round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["single", "add1", "bundle", "drop1", "stepwise", "judge", "tvn", "leak", "cd"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.step == "judge":
        decide()
    else:
        df = load_panel(PANEL)
        {"single": single, "add1": add1, "bundle": bundle, "drop1": drop1, "stepwise": stepwise, "tvn": tvn,
         "leak": leak, "cd": cd}[a.step](df)
