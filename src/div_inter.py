"""배당 팩터끼리만의 상호작용 (2026-12-01, 사용자 요청: S2-6·S2-7 방식 그대로, 대상만 배당 9개).

후보: 곱 36 (9C2) + 분위형 72 (X | Z, 순서 구분) + 국면 27 (9 × S1·S2·S3) = 135개.
선별 통계·발견/확인 구간·BH 20%·확인 기준은 S2-6과 같다. 곱 항 통계 ③(Ridge 모델 기여)의 기준 입력은 B′(24 + DY_Z3Y).
모델 확인 기준 입력도 B′. 항의 구성 팩터가 B′에 없더라도 S2처럼 항 하나만 더한다.

  python -m src.div_inter screen | shuffle | modelcheck | wf | random
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.explore import market_states
from src.factors.dividend import DIV_COLS
from src.interaction import holm, wf_fold
from src.newf_eval import diff_row, judge, preds
from src.s2_calib import R
from src.s2_calib_c3 import ALPHA, CONF, DISC, LAG, MIN_N, STATES, _nw_t, _p2, _rankstd, _std, bh_pass
from src.s2_eval import EVAL, F24, plc_cols
from src.s2_inter import add_terms, col
from src.stage2_panel import load_panel
from src.xswap import combo_ics

PANEL = Path("/home/claude/work/divf/factor_panel_div_2001-2021.csv.gz")
OUT = Path("/home/claude/work/divf/inter")
BASE = F24 + [R + "DY_Z3Y"]                     # B′
C = DIV_COLS; K = len(C)
PAIRS = list(itertools.combinations(range(K), 2))
ORDERED = [(x, z) for z in range(K) for x in range(K) if x != z]
REGIME = [(x, s) for s in range(3) for x in range(K)]
NAMES = ([f"PROD:{C[a]}×{C[b]}" for a, b in PAIRS] + [f"TERC:{C[x]}|{C[z]}" for x, z in ORDERED]
         + [f"REG:{C[x]}×{STATES[s]}" for x, s in REGIME])
NP, NT = len(PAIRS), len(ORDERED)
M3 = ("ridge", "gbrt", "rf"); CMB = ["ridge+gbrt", "ridge+rf"]; JC = ["ridge", "ridge+gbrt", "ridge+rf"]


class Data:
    def __init__(self, df):
        st = market_states(df)
        s = df[(df["date"] >= DISC[0]) & (df["date"] <= CONF[1]) & df["target"].notna()]
        self.months = sorted(s["date"].unique())
        self.state = np.array([[st.loc[m, k] for k in STATES] for m in self.months])
        self.M = []
        for m in self.months:
            g = s[s["date"] == m]
            Xb = g[BASE].to_numpy(float)
            X = g[[R + f for f in C]].to_numpy(float)
            n = len(g)
            prod = np.full((n, NP), np.nan)
            for j, (a, b) in enumerate(PAIRS):
                v = X[:, a] * X[:, b]; ok = np.isfinite(v)
                if ok.sum() > 2:
                    prod[ok, j] = stats.rankdata(v[ok])
            P1 = np.column_stack([_std(prod[:, j]) for j in range(NP)])
            terc = np.zeros((n, K))
            for z in range(K):
                ok = np.isfinite(X[:, z])
                if ok.sum() >= 3 * MIN_N:
                    rk = stats.rankdata(X[ok, z], method="ordinal")
                    q = np.floor(3 * (rk - 1) / ok.sum()).astype(int)
                    t = np.zeros(ok.sum()); t[q == 2] = 1; t[q == 0] = -1
                    terc[ok, z] = t
            Xs = np.column_stack([_std(X[:, k]) for k in range(K)])
            self.M.append({"n": n, "Xb": np.nan_to_num(Xb, nan=0.0), "Xraw": X, "Xs": Xs, "P1": P1, "terc": terc,
                           "ret": g["target"].to_numpy(float)})
        self.idx = {k: [i for i, m in enumerate(self.months) if lo <= m <= hi] for k, (lo, hi) in
                    {"disc": DISC, "conf": CONF}.items()}


def monthly_stats(D, Y):
    Mn = len(D.M)
    dterc = np.full((Mn, NT), np.nan); icx = np.full((Mn, K), np.nan)
    for i, mm in enumerate(D.M):
        ys = _rankstd(Y[i]); icx[i] = mm["Xs"].T @ ys / mm["n"]
        hi_lo = {}
        for z in range(K):
            res = []
            for side in (1, -1):
                sel = mm["terc"][:, z] == side
                if sel.sum() < MIN_N:
                    res.append(None); continue
                yy = _rankstd(Y[i][sel])
                XX = np.column_stack([_rankstd(mm["Xraw"][sel, k]) for k in range(K)])
                res.append(XX.T @ yy / sel.sum())
            hi_lo[z] = res
        for j, (x, z) in enumerate(ORDERED):
            h, l = hi_lo[z]
            if h is not None and l is not None:
                dterc[i, j] = h[x] - l[x]
    return dterc, icx


def regime_t(D, icx, idx):
    S = D.state[idx]; out = np.full(len(REGIME), np.nan); dfs = out.copy()
    for j, (x, s) in enumerate(REGIME):
        a = icx[idx, x][S[:, s] > 0]; b = icx[idx, x][S[:, s] < 0]
        a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
        if len(a) < 3 or len(b) < 3:
            continue
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        out[j] = (a.mean() - b.mean()) / np.sqrt(va + vb)
        dfs[j] = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return out, dfs


def ridge_delta(D, Y, years):
    """③ Ridge(B′ + 곱 항 1개) − Ridge(B′) 월별 IC 차이. 학습 2015-07~(Y−1)-12, α 1 (S2-6과 같은 계산)."""
    out = {}; P = len(BASE)
    for yv in years:
        tr = [i for i, m in enumerate(D.months) if "2015-07" <= m <= f"{yv - 1}-12"]
        va = [i for i, m in enumerate(D.months) if m[:4] == str(yv)]
        Xtr = np.vstack([D.M[i]["Xb"] for i in tr]); Ttr = np.vstack([D.M[i]["P1"] for i in tr])
        ytr = np.concatenate([(stats.rankdata(Y[i]) - 1) / (len(Y[i]) - 1) - 0.5 for i in tr])
        mx, mt, my = Xtr.mean(0), Ttr.mean(0), ytr.mean()
        Xc, Tc, yc = Xtr - mx, Ttr - mt, ytr - my
        Gi = np.linalg.inv(Xc.T @ Xc + ALPHA * np.eye(P))
        c = Xc.T @ yc; g = Xc.T @ Tc
        s = (Tc * Tc).sum(0) + ALPHA; q = Tc.T @ yc
        u = Gi @ g
        bt = (q - g.T @ (Gi @ c)) / (s - (g * u).sum(0))
        b0 = Gi @ c; bx = b0[:, None] - u * bt[None, :]
        for i in va:
            Xv = D.M[i]["Xb"] - mx; Tv = D.M[i]["P1"] - mt
            ys = _rankstd(Y[i]); n = len(ys)
            r0 = _rankstd(Xv @ b0) @ ys / n
            pt = Xv @ bx + Tv * bt[None, :]
            out[D.months[i]] = np.column_stack([_rankstd(pt[:, j]) for j in range(NP)]).T @ ys / n - r0
    return pd.DataFrame(out).T.sort_index()


def stats_for(D, Y, disc_idx, conf_idx, pd_years, pc_years, real_conf=None):
    dterc, icx = monthly_stats(D, Y)
    td = np.array([_nw_t(dterc[disc_idx, j]) for j in range(NT)])
    tr_d, df_d = regime_t(D, icx, disc_idx)
    rd = ridge_delta(D, Y, pd_years); tp_d = np.array([_nw_t(rd.iloc[:, j]) for j in range(NP)])
    disc_t = np.concatenate([tp_d, td, tr_d])
    p = np.concatenate([[_p2(t) for t in tp_d], [_p2(t) for t in td],
                        [_p2(t, d) if np.isfinite(t) else np.nan for t, d in zip(tr_d, df_d)]])
    if real_conf is None:
        tc = np.array([_nw_t(dterc[conf_idx, j]) for j in range(NT)])
        tr_c, _ = regime_t(D, icx, conf_idx)
        rc = ridge_delta(D, Y, pc_years); tp_c = np.array([_nw_t(rc.iloc[:, j]) for j in range(NP)])
        conf_t = np.concatenate([tp_c, tc, tr_c])
    else:
        conf_t = real_conf
    disc = bh_pass(p, 0.20)
    conf = disc & (np.sign(conf_t) == np.sign(disc_t)) & (np.abs(conf_t) > 1.96)
    return pd.DataFrame({"term": NAMES, "t_disc": disc_t, "p_disc": p, "disc_bh20": disc, "t_conf": conf_t,
                         "conf": conf, "raw_p05": p < 0.05})


def screen(df):
    D = Data(df)
    S = stats_for(D, [m["ret"] for m in D.M], D.idx["disc"], D.idx["conf"], (2017, 2018), (2019, 2020, 2021))
    S.to_csv(OUT / "I6_screen.csv", index=False)
    S["type"] = S["term"].str.split(":").str[0]
    print(S.groupby("type")[["disc_bh20", "conf", "raw_p05"]].sum())
    print(S[S["disc_bh20"]].round(4).to_string(index=False))


def shuffle(df, n=500):
    D = Data(df); S = pd.read_csv(OUT / "I6_screen.csv"); real_conf = S["t_conf"].to_numpy()
    f = OUT / "I7_3_shuffle.csv"; rows = pd.read_csv(f).to_dict("records") if f.exists() else []
    disc = set(D.idx["disc"])
    for s in range(len(rows), n):
        rng = np.random.default_rng(56_000 + s)
        Y = [rng.permutation(m["ret"]) if i in disc else m["ret"] for i, m in enumerate(D.M)]
        R_ = stats_for(D, Y, D.idx["disc"], D.idx["conf"], (2017, 2018), (2019, 2020, 2021), real_conf=real_conf)
        rows.append({"seed": s, "disc": int(R_["disc_bh20"].sum()), "conf": int(R_["conf"].sum())})
        if s % 50 == 49:
            pd.DataFrame(rows).to_csv(f, index=False); print(s, flush=True)
    T = pd.DataFrame(rows); T.to_csv(f, index=False)
    rep = {"actual_conf": int(S["conf"].sum()), "shuffle_conf_mean": float(T["conf"].mean()),
           "shuffle_conf_p95": float(T["conf"].quantile(0.95)), "share_ge_actual": float((T["conf"] >= S["conf"].sum()).mean())}
    (OUT / "I7_3_shuffle.json").write_text(json.dumps(rep, indent=1)); print(rep)


def passed():
    S = pd.read_csv(OUT / "I6_screen.csv"); return S[S["conf"]]["term"].tolist()


def J(d, cols, tag):
    return judge(combo_ics(preds(d, cols, M3, tag, EVAL), combos=CMB), JC)


def modelcheck(df):
    terms = passed()
    if not terms:
        print("확인 통과 항 없음 → 모델 확인 생략"); return
    d = add_terms(df, terms); d, plc = plc_cols(d, 3)
    J0 = J(d, BASE, "dv_Bprime")
    specs = {t: BASE + [col(t)] for t in terms}
    specs["ALL_PASSED"] = BASE + [col(t) for t in terms]
    specs.update({f"PLC{k}": BASE + plc[:k] for k in (1, 2, 3)})
    rows = []
    for name, cols in specs.items():
        tag = "di_" + (col(name)[len(R):] if ":" in name else name)
        r = diff_row(J(d, cols, tag), J0, name); rows.append(r); print(name, round(r["V48"], 5), flush=True)
    T = pd.DataFrame(rows)
    m = T["spec"].str.contains(":")
    T["p_holm"] = np.nan
    if m.any():
        T.loc[m, "p_holm"] = holm(T.loc[m, "p_one_V48"]).values
    plc_max = T[T["spec"].str.startswith("PLC")]["V48"].max()
    T["candidate"] = m & (T["V48"] > 0) & T["pass"] & (T["V48"] > plc_max)
    T.to_csv(OUT / "I6_modelcheck.csv", index=False); print(T.round(4).to_string(index=False))


def wf(df):
    """7-1: 해마다 이전 자료를 앞 60%·뒤 40%로 나눠 발견·확인 → 선택 항을 다음 해에 평가 (S2와 동일)."""
    D = Data(df); Y = [m["ret"] for m in D.M]
    J0 = J(df, BASE, "dv_Bprime"); fixed = passed(); rows = []
    for Yr in (2019, 2020, 2021):
        prior = [i for i, m in enumerate(D.months) if m <= f"{Yr - 1}-12"]
        k = round(0.6 * len(prior)); di, ci = prior[:k], prior[k:]
        L = list(range(2017, Yr)); kk = min(math.ceil(0.6 * len(L)), len(L) - 1)
        S = stats_for(D, Y, di, ci, tuple(L[:kk]), tuple(L[kk:]))
        sel = S[S["conf"]]["term"].tolist(); g = 0.0
        if sel:
            d = add_terms(df, sel)
            P = preds(d, BASE + [col(t) for t in sel], M3, f"di_wf_{Yr}", EVAL, folds=[wf_fold(Yr)])
            Jy = judge(combo_ics(P, combos=CMB), JC); g = float((Jy - J0.reindex(Jy.index)).dropna().mean())
        gf = np.nan
        if fixed:
            d = add_terms(df, fixed)
            Jf = J(d, BASE + [col(t) for t in fixed], "di_ALL_PASSED")
            dd = (Jf - J0).dropna(); gf = float(dd[dd.index.str[:4] == str(Yr)].mean())
        rows.append({"year": Yr, "n_selected": len(sel), "selected": ";".join(sel), "wf_gain": g, "fixed_gain": gf})
        print(rows[-1], flush=True)
    T = pd.DataFrame(rows); T.to_csv(OUT / "I7_1_wf.csv", index=False)
    print(T.to_string(index=False), "\n평균 wf_gain:", T["wf_gain"].mean(), "평균 fixed_gain:", T["fixed_gain"].mean())


def random_baseline(df, n=100):
    terms = passed(); M = pd.read_csv(OUT / "I6_modelcheck.csv")
    actual = float(M[M["spec"] == "ALL_PASSED"]["V48"].iloc[0])
    forms = [t.split(":")[0] for t in terms]
    pools = {"PROD": NAMES[:NP], "TERC": NAMES[NP:NP + NT], "REG": NAMES[NP + NT:]}
    f = OUT / "I7_2_random.csv"; rows = pd.read_csv(f).to_dict("records") if f.exists() else []
    J0 = J(df, BASE, "dv_Bprime")
    for s in range(len(rows), n):
        rng = np.random.default_rng(92_000 + s)
        pick = [pools[fm][i] for fm in set(forms) for i in rng.choice(len(pools[fm]), forms.count(fm), replace=False)]
        d = add_terms(df, pick)
        Jr = J(d, BASE + [col(t) for t in pick], f"di_rand_{s}")
        rows.append({"seed": s, "gain_V48": float((Jr - J0).loc["2018-01":"2021-12"].mean())})
        pd.DataFrame(rows).to_csv(f, index=False)
        for p in (EVAL / "preds").glob(f"di_rand_{s}_*.csv.gz"):
            p.unlink()
    g = np.array([r["gain_V48"] for r in rows])
    rep = {"actual": actual, "n": len(rows), "p_empirical": (1 + (g >= actual).sum()) / (1 + len(g)),
           "pct95": float(np.quantile(g, 0.95)), "mean": float(g.mean())}
    (OUT / "I7_2_random.json").write_text(json.dumps(rep, indent=1)); print(rep)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["screen", "shuffle", "modelcheck", "wf", "random"])
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    df = load_panel(PANEL)
    {"screen": screen, "shuffle": shuffle, "modelcheck": modelcheck, "wf": wf, "random": random_baseline}[a.step](df)
