"""S2 보완 (가) 업종 진단 ① — 계획서 2절 (2026-12-01).

  python -m src.industry_diag build      # 업종 라벨 패널 (2022-01-01에서 읽기 중단, t−1월 말 업종)
  python -m src.industry_diag calib      # I-1 무작위 업종 기준선, I-2 탐지력, I-3 최소 업종 크기
  python -m src.industry_diag run        # 실제 업종 진단 + ② 진행 대상 판정
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src.newf_eval import NEW_SIGN
from src.s2_calib import PANEL
from src.stage2_panel import load_panel

SRC = Path("/mnt/user-data/uploads/공유용7/sector.xlsx")
OUT = Path("/home/claude/work/ind")
CUT = dt.datetime.fromisoformat(__import__("os").environ.get("TEAM08_DATA_END", "2022-01-01"))   # 자료 끝 (S10에서만 2026-01-01)
BASE16 = ["REV", "MOM3", "MOM6", "MOM12_2", "MOM12_6", "SIZE", "BM", "EP", "ROE", "TURNOVER", "MAX4_S", "BETA_DG", "IVOL",
          "IR_EXP", "FX_EXP", "OIL_EXP"]
NEW8 = ["for_inst_flow_1m", "indiv_flow_1m", "intraday_ret_1m", "overnight_ret_1m", "vol_3m", "gpa", "accruals", "cfp"]
FACT = BASE16 + NEW8
V48 = ("2018-01", "2021-12")
MS = (3, 5, 10)


def factor_signs():
    from src.factors.registry import signs
    s = {k: v for k, v in signs([f for f in BASE16 if f != "MAX4_S"]).items()}
    s["MAX4_S"] = -1
    s.update({k: NEW_SIGN[k] for k in NEW8})
    return s


def read_text_sheet(path, sheet):
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        ws = wb[sheet]; meta, idx, body = {}, [], []
        for r in ws.iter_rows(values_only=True):
            d = r[0]
            if isinstance(d, str):
                if not body:
                    meta[d] = r[1:]
                continue
            if not isinstance(d, dt.datetime):
                continue
            if d >= CUT:                                   # Test 구간: 여기서 멈춤
                break
            idx.append(d); body.append(r[1:])
    finally:
        wb.close()
    codes = [str(c) for c in meta["코드"]]
    df = pd.DataFrame(body, index=pd.to_datetime(idx), columns=codes)
    return df.loc[:, [c for c in codes if c.startswith("A")]]


def clean_label(s):
    if not isinstance(s, str) or not s.strip():
        return None
    s = s.strip()
    for p in ("코스피 ", "코스닥 "):
        if s.startswith(p):
            s = s[len(p):]
    return "금융" if s.startswith("은행") else s


def label_panel(wide: pd.DataFrame) -> pd.DataFrame:
    """월말 업종(wide) → 예측월 t 행에 t−1월 말 업종을 붙인 long (date=YYYY-MM, asset_id 6자리)."""
    w = wide.map(clean_label)
    w.index = (w.index.to_period("M") + 1).strftime("%Y-%m")       # t−1월 말 값 → t월 행
    long = w.stack().rename("ind").reset_index()
    long.columns = ["date", "asset_id", "ind"]
    long["asset_id"] = long["asset_id"].str[1:]
    return long


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    for sh in ("KRXDn", "KRXn"):
        w = read_text_sheet(SRC, sh)
        assert w.index.max() < pd.Timestamp(CUT)
        label_panel(w).to_csv(OUT / f"labels_{sh}.csv.gz", index=False)
        print(sh, w.shape, w.index.max().date())


# ---------------------------------------------------------------- 계산 핵심

def _rank(a):
    return rankdata(a)                                   # 동률 평균 순위


def _grp_pct(x, g):
    """그룹 안 백분위 순위 (0~1, 그룹 크기 1이면 0.5)."""
    out = np.empty(len(x))
    for k in np.unique(g):
        m = g == k; n = m.sum()
        out[m] = 0.5 if n == 1 else (_rank(x[m]) - 1) / (n - 1)
    return out


def _corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return (a * b).sum() / d if d > 0 else np.nan


def merge_small(g, m):
    vals, cnt = np.unique(g, return_counts=True)
    small = set(vals[cnt < m])
    return np.array(["__small__" if x in small else x for x in g], dtype=object)


def month_stats(x, y, g, m, extra=False):
    """x 팩터(부호 적용), y 수익률, g 업종 → (IC_전체, IC_업종내순위, [IC_업종내, IC_업종간])."""
    g = merge_small(g, m)
    ry = _rank(y)
    ic_tot = _corr(_rank(x), ry)
    ic_ind = _corr(_rank(_grp_pct(x, g)), ry)
    if not extra:
        return ic_tot, ic_ind
    ic_within = _corr(_grp_pct(x, g), _grp_pct(y, g))
    gs = np.unique(g)
    if len(gs) >= 5:
        mx = np.array([x[g == k].mean() for k in gs]); my = np.array([y[g == k].mean() for k in gs])
        ic_between = _corr(_rank(mx), _rank(my))
    else:
        ic_between = np.nan
    return ic_tot, ic_ind, ic_within, ic_between


def load_data(sheet="KRXDn", start="2015-07", end="2021-12"):
    df = load_panel(PANEL)
    lab = pd.read_csv(OUT / f"labels_{sheet}.csv.gz", dtype={"asset_id": str})
    d = df[(df["date"] >= start) & (df["date"] <= end)].merge(lab, on=["date", "asset_id"], how="left")
    sg = factor_signs()
    months = {}
    for t, dd in d.groupby("date"):
        dd = dd[dd["target"].notna() & dd["ind"].notna()]
        months[t] = {"y": dd["target"].to_numpy(float), "g": dd["ind"].to_numpy(object),
                     "X": {f: sg[f] * dd[f"f_raw_{f}"].to_numpy(float) for f in FACT}}
    return months


def _valid(x, y):
    return np.isfinite(x) & np.isfinite(y)


def summarize(rows):
    """rows: [{date, factor, delta}] → 팩터별 V48·V36·V24·연도별·판정 요소."""
    d = pd.DataFrame(rows)
    d = d[(d["date"] >= V48[0]) & (d["date"] <= V48[1])]
    out = {}
    for f, x in d.groupby("factor"):
        x = x.set_index("date")["delta"]
        yrs = {y: x[x.index.str[:4] == str(y)].mean() for y in (2018, 2019, 2020, 2021)}
        out[f] = {"V48": x.mean(), "V36": x[x.index >= "2019-01"].mean(), "V24": x[x.index >= "2020-01"].mean(),
                  "years_pos": int(sum(v > 0 for v in yrs.values())), **{f"y{y}": v for y, v in yrs.items()}}
    return pd.DataFrame(out).T


def deltas(months, m, labels=None, plant=None):
    rows = []
    for t, M in months.items():
        if not (V48[0] <= t <= V48[1]):
            continue
        g = M["g"] if labels is None else labels[t]
        for f, x in M["X"].items():
            if plant is not None and f == plant[0]:
                x = x + plant[1][t]
            ok = _valid(x, M["y"])
            if ok.sum() < 30:
                continue
            a, b = month_stats(x[ok], M["y"][ok], g[ok], m)
            rows.append({"date": t, "factor": f, "delta": b - a})
    return rows


def calib(n_null=200, n_plant=50, ms=MS):
    months = load_data()
    rep = {}
    sd = {f: np.nanmean([np.nanstd(M["X"][f]) for M in months.values()]) for f in FACT}
    for m in ms:
        null_max = []
        for s in range(n_null):
            rng = np.random.default_rng(31_000 + s)
            lab = {t: rng.permutation(M["g"]) for t, M in months.items()}
            S = summarize(deltas(months, m, lab))
            null_max.append(float(S["V48"].max()))
        thr = float(np.quantile(null_max, 0.95))
        # I-1 거짓 통과율(전체 조건): 시드별로 24개 중 하나라도 통과하면 거짓 통과
        # I-2 탐지력: 가짜 업종에 업종 상수 잡음을 심은 팩터가 기준을 통과하는 비율
        power = {}
        for share in (0.10, 0.25, 0.50):
            hit = 0
            for s in range(n_plant):
                rng = np.random.default_rng(41_000 + s)
                lab = {t: rng.permutation(M["g"]) for t, M in months.items()}
                f = FACT[s % len(FACT)]
                k = np.sqrt(share / (1 - share)) * sd[f]
                noise = {}
                for t, M in months.items():
                    u = {gname: rng.normal(0, k) for gname in np.unique(lab[t])}
                    noise[t] = np.array([u[x] for x in lab[t]])
                S = summarize(deltas(months, m, lab, plant=(f, noise)))
                r = S.loc[f]
                hit += int(r["V48"] > thr and r["V36"] > 0 and r["V24"] > 0 and r["years_pos"] >= 3)
            power[share] = hit / n_plant
        # 거짓 통과율: 기준선 시드와 겹치지 않는 시드 100개로 확인
        fp = 0
        for s in range(100):
            rng = np.random.default_rng(51_000 + s)
            lab = {t: rng.permutation(M["g"]) for t, M in months.items()}
            S = summarize(deltas(months, m, lab))
            fp += int(((S["V48"] > thr) & (S["V36"] > 0) & (S["V24"] > 0) & (S["years_pos"] >= 3)).any())
        rep[m] = {"threshold": thr, "null_max_mean": float(np.mean(null_max)), "fp_rate": fp / 100, "power": power}
        print(m, rep[m], flush=True)
        (OUT / f"calib_m{m}.json").write_text(json.dumps(rep[m], indent=1))


def choose():
    rep = {m: json.loads((OUT / f"calib_m{m}.json").read_text()) for m in MS}
    ok = [m for m in MS if rep[m]["fp_rate"] <= 0.05]
    pick = max(ok, key=lambda m: (np.mean(list(rep[m]["power"].values())), m)) if ok else max(MS)
    rep["chosen_m"] = pick
    (OUT / "calib.json").write_text(json.dumps(rep, indent=1)); print("chosen m", pick)


def run():
    ch = json.loads((OUT / "calib2.json").read_text())["chosen"]        # 2차 보정 결과(1차는 조건 미충족)
    m, thr = ch["m"], ch["threshold"]
    res = {}
    for sheet in ("KRXDn", "KRXn"):
        months = load_data(sheet, "2001-01", "2021-12")
        rows = []
        for t, M in months.items():
            for f, x in M["X"].items():
                ok = _valid(x, M["y"])
                if ok.sum() < 30:
                    continue
                a, b, w, bt = month_stats(x[ok], M["y"][ok], M["g"][ok], m, extra=True)
                rows.append({"date": t, "factor": f, "ic_total": a, "ic_indrank": b, "delta": b - a, "ic_within": w, "ic_between": bt})
        R = pd.DataFrame(rows); R.to_csv(OUT / f"monthly_{sheet}.csv.gz", index=False)
        S = summarize(R[["date", "factor", "delta"]].to_dict("records"))
        v = R[(R["date"] >= V48[0]) & (R["date"] <= V48[1])].groupby("factor")[["ic_total", "ic_indrank", "ic_within", "ic_between"]].mean()
        early = R[R["date"] <= "2014-12"].groupby("factor")["delta"].mean().rename("delta_2001_2014")
        T = S.join(v).join(early)
        T["target"] = (T["V48"] > thr) & (T["V36"] > 0) & (T["V24"] > 0) & (T["years_pos"] >= 3)
        T = T.sort_values("V48", ascending=False)
        T.to_csv(OUT / f"diag_{sheet}.csv")
        res[sheet] = {"m": m, "threshold": thr, "targets": T.index[T["target"]].tolist()}
        print(sheet, res[sheet]); print(T.round(4).to_string())
    (OUT / "diag.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------- 보정 2차 (2026-12-01, 1차에서 거짓 통과 > 5%)
# 1차: 기준선 200 시드의 95백분위 문턱으로 별도 100 시드 거짓 통과율이 m=3·5 0.10, m=10 0.06 → 조건 미충족.
# 탐지력도 신호 없는 팩터에 심으면 Δ가 생길 수 없어 과소 추정. → (a) 시드를 늘려 시드별 24개 요약을 저장하고,
# 문턱 분위 q ∈ {0.95, 0.975, 0.99} 중 별도 시드 거짓 통과율 ≤ 5%인 가장 작은 q를 고른다.
# (b) 탐지력은 S1·S2에서 이미 알려진 단일 IC 상위 팩터(IVOL, vol_3m, TURNOVER, BM, MAX4_S, EP)에만 심는다.

POWER_F = ["IVOL", "vol_3m", "TURNOVER", "BM", "MAX4_S", "EP"]


def null_runs(m, seeds, tag):
    months = load_data()
    f = OUT / f"null_{tag}_m{m}.csv"
    done = set(pd.read_csv(f)["seed"]) if f.exists() else set()
    for s in seeds:
        if s in done:
            continue
        rng = np.random.default_rng(61_000 + s)
        lab = {t: rng.permutation(M["g"]) for t, M in months.items()}
        S = summarize(deltas(months, m, lab)).reset_index().rename(columns={"index": "factor"})
        S["seed"] = s
        S.to_csv(f, mode="a", header=not f.exists(), index=False)


def power_runs(m, n=40):
    months = load_data()
    sd = {f: np.nanmean([np.nanstd(M["X"][f]) for M in months.values()]) for f in FACT}
    rows = []
    for share in (0.10, 0.25, 0.50):
        for s in range(n):
            rng = np.random.default_rng(71_000 + s)
            lab = {t: rng.permutation(M["g"]) for t, M in months.items()}
            f = POWER_F[s % len(POWER_F)]
            k = np.sqrt(share / (1 - share)) * sd[f]
            noise = {t: (lambda u: np.array([u[x] for x in lab[t]]))({g: rng.normal(0, k) for g in np.unique(lab[t])})
                     for t in months}
            r = summarize(deltas(months, m, lab, plant=(f, noise))).loc[f]
            rows.append({"share": share, "seed": s, "factor": f, **r.to_dict()})
    pd.DataFrame(rows).to_csv(OUT / f"power2_m{m}.csv", index=False)


def choose2():
    rep = {}
    for m in (5, 10):
        N = pd.read_csv(OUT / f"null_cal_m{m}.csv"); V = pd.read_csv(OUT / f"null_val_m{m}.csv")
        P = pd.read_csv(OUT / f"power2_m{m}.csv")
        mx = N.groupby("seed")["V48"].max()
        rep[m] = {}
        for q in (0.95, 0.975, 0.99):
            thr = float(mx.quantile(q))
            ok = (V["V48"] > thr) & (V["V36"] > 0) & (V["V24"] > 0) & (V["years_pos"] >= 3)
            fp = float(ok.groupby(V["seed"]).any().mean())
            pw = P.assign(hit=(P["V48"] > thr) & (P["V36"] > 0) & (P["V24"] > 0) & (P["years_pos"] >= 3)) \
                .groupby("share")["hit"].mean().to_dict()
            rep[m][q] = {"threshold": thr, "fp_rate": fp, "power": pw, "n_cal": int(mx.size), "n_val": int(V["seed"].nunique())}
    cand = [(m, q) for m in rep for q in rep[m] if rep[m][q]["fp_rate"] <= 0.05]
    # 거짓 통과 ≤ 5% 중 탐지력(3단계 평균) 최대, 같으면 큰 m·작은 q
    best = max(cand, key=lambda mq: (np.mean(list(rep[mq[0]][mq[1]]["power"].values())), mq[0], -mq[1])) if cand else None
    out = {"detail": {str(m): {str(q): v for q, v in d.items()} for m, d in rep.items()},
           "chosen": {"m": best[0], "q": best[1], "threshold": rep[best[0]][best[1]]["threshold"]} if best else None}
    (OUT / "calib2.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["build", "calib", "choose", "run", "null", "power", "choose2"])
    ap.add_argument("--tag", default="cal"); ap.add_argument("--s0", type=int, default=0); ap.add_argument("--s1", type=int, default=400)
    ap.add_argument("--m", type=int, default=None)
    ap.add_argument("--n_null", type=int, default=200); ap.add_argument("--n_plant", type=int, default=50)
    a = ap.parse_args()
    {"build": build, "calib": lambda: calib(a.n_null, a.n_plant, (a.m,) if a.m else MS), "choose": choose,
     "run": run, "null": lambda: null_runs(a.m, range(a.s0, a.s1), a.tag), "power": lambda: power_runs(a.m),
     "choose2": choose2}[a.step]()
