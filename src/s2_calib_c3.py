"""S2-0 C3: 상호작용 선별 통계 합성 자료 시뮬레이션 (2026-11-29, 규칙: docs/PIPELINE.md 'S2-0').

실제 팩터 값(24개 순위)과 시장 국면은 그대로 두고, 2015-07~2021-12 수익률을 같은 달 안에서 섞어 원래 관계를 없앤 뒤
크기를 아는 가짜 효과를 심는다. S2-6과 같은 발견(2015-07~2018-12, BH 20%, 900개 한 묶음) → 확인(2019~2021,
같은 방향 + |t| > 1.96)을 돌려, 곱 항 통계 ①(곱 항 IC) ②(X·Z 회귀 잔차 IC) ③(Ridge 모델 기여)의 검정력과 가짜 비율을 잰다.
분위형(조건부 IC 차이)·국면(Welch t) 통계는 점검만 한다.

근사(시뮬레이션 전용, 세 통계에 똑같이 적용): Spearman IC는 해당 항이 관측된 종목의 항 순위와 그 달 전체 종목의 정답 순위로 계산.

  python -m src.s2_calib_c3 --reps 100
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.evaluation import newey_west_tstat
from src.explore import market_states
from src.s2_calib import BASE16, PANEL, R
from src.stage2_panel import load_panel

OUT = Path("/home/claude/work/s2_calib/c3")
NEW8 = ["for_inst_flow_1m", "indiv_flow_1m", "intraday_ret_1m", "overnight_ret_1m", "vol_3m", "gpa", "accruals", "cfp"]
F24 = BASE16 + NEW8
PAIRS = list(itertools.combinations(range(24), 2))                     # 276
ORDERED = [(x, z) for z in range(24) for x in range(24) if x != z]     # 552 (X | Z)
STATES = ("S1", "S2", "S3")
REGIME = [(x, s) for s in range(3) for x in range(24)]                 # 72
DISC = ("2015-07", "2018-12"); CONF = ("2019-01", "2021-12")
SIZES = (0.01, 0.02, 0.03)
N_PLANT = {"prod": 2, "terc": 2, "reg": 1}   # (11/29 수정, 아래 run_rep 주석)
Q = 0.20
LAG = 3
MIN_N = 30
ALPHA = 1.0


def _std(v):
    """관측값 표준화(평균 0, 분산 1), 결측 0."""
    out = np.zeros_like(v, dtype=float)
    ok = np.isfinite(v)
    if ok.sum() > 2:
        x = v[ok]; s = x.std()
        out[ok] = (x - x.mean()) / s if s > 0 else 0.0
    return out


def _rankstd(v):
    out = np.full(v.shape, np.nan)
    ok = np.isfinite(v)
    if ok.sum() > 2:
        out[ok] = stats.rankdata(v[ok])
    return _std(out)


class Data:
    """월별로 고정되는 값(실제 팩터 순위, 곱 항, 잔차, 분위, 국면)을 한 번만 계산."""

    def __init__(self, df: pd.DataFrame):
        st = market_states(df)
        s = df[(df["date"] >= DISC[0]) & (df["date"] <= CONF[1]) & df["target"].notna()]
        self.months = sorted(s["date"].unique())
        self.state = np.array([[st.loc[m, k] for k in STATES] for m in self.months])     # (M, 3)
        self.M = []
        for m in self.months:
            g = s[s["date"] == m]
            X = g[[R + f for f in F24]].to_numpy(float)                                    # 순위 (−0.5~0.5), 결측 NaN
            n = len(g)
            prod = np.full((n, len(PAIRS)), np.nan)
            for j, (a, b) in enumerate(PAIRS):
                v = X[:, a] * X[:, b]
                ok = np.isfinite(v)
                if ok.sum() > 2:
                    prod[ok, j] = stats.rankdata(v[ok])
            P1 = np.column_stack([_std(prod[:, j]) for j in range(len(PAIRS))])            # ① 곱 항 순위
            P2 = np.zeros_like(P1)                                                          # ② 잔차 순위
            for j, (a, b) in enumerate(PAIRS):
                ok = np.isfinite(prod[:, j])
                if ok.sum() > 10:
                    Z = np.column_stack([np.ones(ok.sum()), X[ok, a], X[ok, b]])
                    coef, *_ = np.linalg.lstsq(Z, prod[ok, j], rcond=None)
                    r = np.full(n, np.nan); r[ok] = prod[ok, j] - Z @ coef
                    P2[:, j] = _rankstd(r)
            # 분위: Z 상위·하위 1/3 (관측된 Z 기준, 동률은 등장 순서)
            terc = np.zeros((n, 24))
            for z in range(24):
                ok = np.isfinite(X[:, z])
                if ok.sum() >= 3 * MIN_N:
                    rk = stats.rankdata(X[ok, z], method="ordinal")
                    q = np.floor(3 * (rk - 1) / ok.sum()).astype(int)
                    t = np.zeros(ok.sum()); t[q == 2] = 1; t[q == 0] = -1
                    terc[ok, z] = t
            Xs = np.column_stack([_std(X[:, k]) for k in range(24)])                       # 팩터 순위 표준화(결측 0)
            self.M.append({"date": m, "n": n, "X": np.nan_to_num(X, nan=0.0), "Xraw": X, "Xs": Xs,
                           "P1": P1, "P2": P2, "terc": terc, "ret": g["target"].to_numpy(float)})
        self.idx = {k: [i for i, m in enumerate(self.months) if lo <= m <= hi] for k, (lo, hi) in
                    {"disc": DISC, "conf": CONF}.items()}
        self.year = np.array([int(m[:4]) for m in self.months])


def synth_y(D: Data, rng, plants):
    """같은 달 안에서 섞은 실제 수익률의 정규점수 + Σ β·(심은 항, 그 달 표준화)."""
    Y = []
    for i, mm in enumerate(D.M):
        r = rng.permutation(mm["ret"])
        z = stats.norm.ppf((stats.rankdata(r) - 0.5) / len(r))
        add = np.zeros(len(r))
        for form, j, ic in plants:
            beta = ic / np.sqrt(1 - ic ** 2)
            if form == "prod":
                v = mm["P1"][:, j]
            elif form == "terc":
                x, zz = ORDERED[j]; v = _std(mm["X"][:, x] * mm["terc"][:, zz])
            else:
                x, s = REGIME[j]; v = mm["Xs"][:, x] * D.state[i, s]
            add += beta * v
        Y.append(z + add)
    return Y


def _nw_t(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return newey_west_tstat(v, LAG) if len(v) > 4 else np.nan


def _p2(t, df=None):
    return 2 * stats.t.sf(abs(t), df) if df else 2 * stats.norm.sf(abs(t))


def monthly_stats(D: Data, Y):
    """월별: 곱 항 ①·② IC(276), 분위 IC 차이(552), 팩터 IC(24)."""
    M = len(D.M)
    ic1 = np.full((M, len(PAIRS)), np.nan); ic2 = ic1.copy()
    dterc = np.full((M, len(ORDERED)), np.nan); icx = np.full((M, 24), np.nan)
    for i, mm in enumerate(D.M):
        ys = _rankstd(Y[i]); n = mm["n"]
        ic1[i] = mm["P1"].T @ ys / n
        ic2[i] = mm["P2"].T @ ys / n
        icx[i] = mm["Xs"].T @ ys / n
        hi_lo = {}
        for z in range(24):
            res = []
            for side in (1, -1):
                sel = mm["terc"][:, z] == side
                if sel.sum() < MIN_N:
                    res.append(None); continue
                yy = _rankstd(Y[i][sel])
                XX = np.column_stack([_rankstd(mm["Xraw"][sel, k]) for k in range(24)])
                res.append(XX.T @ yy / sel.sum())
            hi_lo[z] = res
        for j, (x, z) in enumerate(ORDERED):
            h, l = hi_lo[z]
            if h is not None and l is not None:
                dterc[i, j] = h[x] - l[x]
    return ic1, ic2, dterc, icx


def regime_t(D: Data, icx, which):
    idx = D.idx[which]; S = D.state[idx]; out = np.full(len(REGIME), np.nan); sign = out.copy(); dfs = out.copy()
    for j, (x, s) in enumerate(REGIME):
        a = icx[idx, x][S[:, s] > 0]; b = icx[idx, x][S[:, s] < 0]
        a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
        if len(a) < 3 or len(b) < 3:
            continue
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        t = (a.mean() - b.mean()) / np.sqrt(va + vb)
        dfw = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
        out[j], dfs[j] = t, dfw
    return out, dfs


def ridge_delta(D: Data, Y, years):
    """③ Ridge(24개 + 곱 항 1개) − Ridge(24개)의 월별 IC 차이. 학습 2015-07~(Y−1)-12, Rank Target, 결측 0, α 1."""
    out = {}
    for yv in years:
        tr = [i for i, m in enumerate(D.months) if "2015-07" <= m <= f"{yv - 1}-12"]
        va = [i for i, m in enumerate(D.months) if m[:4] == str(yv)]
        Xtr = np.vstack([D.M[i]["X"] for i in tr]); Ttr = np.vstack([D.M[i]["P1"] for i in tr])
        ytr = np.concatenate([(stats.rankdata(Y[i]) - 1) / (len(Y[i]) - 1) - 0.5 for i in tr])
        mx, mt, my = Xtr.mean(0), Ttr.mean(0), ytr.mean()
        Xc, Tc, yc = Xtr - mx, Ttr - mt, ytr - my
        G = Xc.T @ Xc + ALPHA * np.eye(24); Gi = np.linalg.inv(G)
        c = Xc.T @ yc; g = Xc.T @ Tc                      # (24, 276)
        s = (Tc * Tc).sum(0) + ALPHA; q = Tc.T @ yc
        u = Gi @ g                                         # (24, 276)
        bt = (q - g.T @ (Gi @ c)) / (s - (g * u).sum(0))   # (276,)
        b0 = Gi @ c
        bx = b0[:, None] - u * bt[None, :]                 # (24, 276)
        for i in va:
            Xv = D.M[i]["X"] - mx; Tv = D.M[i]["P1"] - mt
            p0 = Xv @ b0
            pt = Xv @ bx + Tv * bt[None, :]
            ys = _rankstd(Y[i]); n = len(ys)
            r0 = _rankstd(p0) @ ys / n
            rt = np.column_stack([_rankstd(pt[:, j]) for j in range(pt.shape[1])]).T @ ys / n
            out[D.months[i]] = rt - r0
    return pd.DataFrame(out).T.sort_index()                # 월 × 276


def bh_pass(p, q=Q):
    p = np.asarray(p, float); ok = np.isfinite(p); m = ok.sum()
    res = np.zeros(len(p), bool)
    if m == 0:
        return res
    order = np.argsort(np.where(ok, p, np.inf))
    thr = q * np.arange(1, len(p) + 1) / m
    below = np.where(np.where(ok, p, np.inf)[order] <= thr)[0]
    if len(below):
        res[order[: below.max() + 1]] = True
    return res & ok


def run_rep(D: Data, rep: int, null: bool = False):
    # (11/29 수정, 결정값을 보기 전) 사전 기록은 곱 10·분위 10·국면 5개였으나, 시험 1회에서 심은 25개가 24개 팩터 중
    # 22개를 건드려 거의 모든 후보가 심은 항과 팩터를 공유했다("가짜"의 정의가 무너짐). 심는 항을 곱 2·분위 2·국면 1개로
    # 줄이고, 심은 항끼리 팩터가 겹치지 않게 뽑는다. 효과 크기는 반복마다 돌아가며 배정. null=True면 아무것도 심지 않음.
    rng = np.random.default_rng(424242 + rep)
    plants, used = [], set()
    if not null:
        k = rep
        for form, n in N_PLANT.items():
            cand = {"prod": PAIRS, "terc": ORDERED, "reg": REGIME}[form]
            got = 0
            for j in rng.permutation(len(cand)):
                f = set(cand[j][:2]) if form != "reg" else {cand[j][0]}
                if f & used:
                    continue
                used |= f; plants.append((form, int(j), SIZES[k % 3])); k += 1; got += 1
                if got == n:
                    break
    Y = synth_y(D, rng, plants)
    ic1, ic2, dterc, icx = monthly_stats(D, Y)
    dI, cI = D.idx["disc"], D.idx["conf"]
    # 분위·국면 (모든 변형에 공통)
    tt_d = np.array([_nw_t(dterc[dI, j]) for j in range(len(ORDERED))])
    tt_c = np.array([_nw_t(dterc[cI, j]) for j in range(len(ORDERED))])
    tr_d, df_d = regime_t(D, icx, "disc"); tr_c, df_c = regime_t(D, icx, "conf")
    p_terc = np.array([_p2(t) for t in tt_d]); p_reg = np.array([_p2(t, d) if np.isfinite(t) else np.nan for t, d in zip(tr_d, df_d)])
    # 곱 항 변형별 통계
    prod_stats = {}
    for name, icm in (("①", ic1), ("②", ic2)):
        prod_stats[name] = (np.array([_nw_t(icm[dI, j]) for j in range(len(PAIRS))]),
                            np.array([_nw_t(icm[cI, j]) for j in range(len(PAIRS))]))
    rd_d = ridge_delta(D, Y, (2017, 2018)); rd_c = ridge_delta(D, Y, (2019, 2020, 2021))
    prod_stats["③"] = (np.array([_nw_t(rd_d.iloc[:, j]) for j in range(len(PAIRS))]),
                       np.array([_nw_t(rd_c.iloc[:, j]) for j in range(len(PAIRS))]))
    planted = {f: {j: ic for ff, j, ic in plants if ff == f} for f in N_PLANT}
    rows = []
    for name, (td, tc) in prod_stats.items():
        p_prod = np.array([_p2(t) for t in td])
        disc = bh_pass(np.concatenate([p_prod, p_terc, p_reg]))
        dp, dt, dr = disc[:len(PAIRS)], disc[len(PAIRS):len(PAIRS) + len(ORDERED)], disc[len(PAIRS) + len(ORDERED):]
        conf_p = dp & (np.sign(tc) == np.sign(td)) & (np.abs(tc) > 1.96)
        conf_t = dt & (np.sign(tt_c) == np.sign(tt_d)) & (np.abs(tt_c) > 1.96)
        conf_r = dr & (np.sign(tr_c) == np.sign(tr_d)) & (np.abs(tr_c) > 1.96)
        for form, cf, dsc in (("prod", conf_p, dp), ("terc", conf_t, dt), ("reg", conf_r, dr)):
            pl = planted[form]
            for j in range(len(cf)):
                if cf[j] or dsc[j] or j in pl:
                    rows.append({"rep": rep, "variant": name, "form": form, "j": j, "planted_ic": pl.get(j, 0.0),
                                 "disc": bool(dsc[j]), "conf": bool(cf[j])})
        rows.append({"rep": rep, "variant": name, "form": "_count", "j": -1, "planted_ic": 0.0,
                     "disc": int(disc.sum()), "conf": int(conf_p.sum() + conf_t.sum() + conf_r.sum())})
    return pd.DataFrame(rows)


def _facs(form, j):
    j = int(j)
    if form == "prod":
        return set(PAIRS[j])
    if form == "terc":
        return set(ORDERED[j])
    return {REGIME[j][0]}


def summarize(out: Path):
    T = pd.concat([pd.read_csv(f) for f in sorted(out.glob("rep_*.csv"))], ignore_index=True)
    T = T[T["form"] != "_count"].copy()
    T["conf"] = T["conf"].astype(str) == "True"; T["disc"] = T["disc"].astype(str) == "True"
    T["rep"] = T["rep"].rank(method="dense").astype(int) - 1
    reps = T["rep"].nunique()
    rows = []
    for (v, form), g in T.groupby(["variant", "form"]):
        r = {"variant": v, "form": form, "reps": reps}
        for s in SIZES:
            pl = g[g["planted_ic"] == s]
            r[f"power_{s}"] = pl["conf"].mean() if len(pl) else np.nan
        N = {"prod": len(PAIRS), "terc": len(ORDERED), "reg": len(REGIME)}[form]
        n_pl = N_PLANT[form]
        fp = g[(g["planted_ic"] == 0) & g["conf"]].groupby("rep").size().reindex(range(reps), fill_value=0)
        tp = g[(g["planted_ic"] > 0) & g["conf"]].groupby("rep").size().reindex(range(reps), fill_value=0)
        r["false_pass_rate"] = fp.mean() / (N - n_pl)
        tot = fp + tp
        r["fdr_mean"] = float((fp[tot > 0] / tot[tot > 0]).mean()) if (tot > 0).any() else np.nan
        # 보고: 심은 항과 팩터를 공유하지 않는 가짜(무관 가짜)만 센 비율
        pl_f = {}
        for rp, gg in g[g["planted_ic"] > 0].groupby("rep"):
            fs = set()
            for _, x in gg.iterrows():
                fs |= _facs(x["form"], x["j"])
            pl_f[rp] = fs
        allp = T[(T["planted_ic"] > 0)]
        for rp, gg in allp.groupby("rep"):
            for _, x in gg.iterrows():
                pl_f.setdefault(rp, set()).update(_facs(x["form"], x["j"]))
        fpc = g[(g["planted_ic"] == 0) & g["conf"]]
        fpc = fpc[[not (_facs(form, j) & pl_f.get(rp, set())) for rp, j in zip(fpc["rep"], fpc["j"])]]
        fpc = fpc.groupby("rep").size().reindex(range(reps), fill_value=0)
        r["clean_false_mean"] = float(fpc.mean())
        r["fdr_pooled"] = float(fp.sum() / tot.sum()) if tot.sum() else np.nan
        r["mean_passed"] = float(tot.mean())
        rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(out / "C3_summary.csv", index=False)
    P = S[S["form"] == "prod"].set_index("variant")
    ok = P[P["fdr_mean"].fillna(0) <= 0.20]
    if len(ok):
        best = ok["power_0.02"].idxmax()
        order = ["①", "②", "③"]
        top = ok["power_0.02"].max()
        for v in order:                       # 차이 < 2%p면 단순한 쪽
            if v in ok.index and top - ok.loc[v, "power_0.02"] < 0.02:
                best = v; break
    else:
        best = "③"
    (out / "C3_choice.txt").write_text(best)
    print(S.round(4).to_string(index=False)); print("chosen:", best)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--null", type=int, default=0, help="아무것도 심지 않은 반복 수(보고 전용)")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.summary:
        return summarize(OUT)
    D = Data(load_panel(PANEL))
    for rep in range(a.reps):
        f = OUT / f"rep_{rep:03d}.csv"
        if f.exists():
            continue
        run_rep(D, rep).to_csv(f, index=False)
        print(f"[C3] rep {rep} 완료", flush=True)
    for rep in range(a.null):
        f = OUT / f"null_{rep:03d}.csv"
        if not f.exists():
            run_rep(D, 10_000 + rep, null=True).to_csv(f, index=False)
            print(f"[C3] null {rep} 완료", flush=True)
    summarize(OUT)
    if a.null:
        N = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("null_*.csv"))], ignore_index=True)
        N = N[N["form"] == "_count"].astype({"disc": int, "conf": int})
        N.groupby("variant")[["disc", "conf"]].describe().to_csv(OUT / "C3_null_counts.csv")
        print(N.groupby("variant")[["disc", "conf"]].mean())


if __name__ == "__main__":
    main()
