"""2단계 간이 실행: 정형 팩터 패널(CSV) + 공시 점수 파일로 모델 A vs A+DISC 비교.

원본 자료(교수님 CSV·DataGuide) 없이, 정량 팀이 전달한 팩터 패널만으로 1단계와 같은 조건을 재현한다.
  - 학습 2015-07 ~ 예측 직전 12월, walk-forward 2018~2021 (매년 재학습, 48개월)
  - Rank 입력, Rank Target, Ridge(α 1) · GBRT(트리 200) · MLP(32,16, 시드 0~4 예측 평균)
  - 공시 점수 -> 종목-월: src.factors.disclosure (DISC: 최근 12개월 최솟값, 공시 없음 5, 전부 NaN이면 NaN)
  - 점수 파일에 model_year 열이 있으면, 예측 연도 Y의 fold에는 model_year == Y-1 점수만 쓴다
    (Y-1년 말까지의 라벨로 학습한 분류기의 점수 -> 미래 정보 차단, 협의안 A-9). 없으면 전체 점수를 쓰고 경고한다.

사용:
  python -m src.stage2_panel --panel factor_panel_2001-2021.csv.gz                       # 모델 A만 (재현 확인)
  python -m src.stage2_panel --panel factor_panel_2001-2021.csv.gz --scores disclosure_scores.csv --out out_stage2

출력: summary.csv(모델별 A·A+X IC, 차이, NW t), by_year.csv, monthly_ic.csv
2단계 판정 규칙(단측 검정·다중검정 보정·결론 규칙)은 데사 팀과 협의 중이므로, 이 도구의 t값은 참고용이다.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG
from src.evaluation import calculate_monthly_ic, compare_ic, summarize_ic
from src.factors import FROZEN_FACTORS, signs
from src.factors.disclosure import DISCLOSURE_SPECS, disclosure_scores_to_panel
from src.folds import walk_forward_folds
from src.model import MLP_SEEDS, predict, train_model
from src.pipeline import split_fold
from src.preprocess import rank_by_month

RANK = "f_rank_"
MODELS = ("ridge", "gbrt", "mlp")


def load_panel(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"asset_id": str})
    if df["date"].max() >= "2022-01":
        raise ValueError("패널에 Test 구간(2022~)이 들어 있습니다. 사용할 수 없습니다.")
    return df.rename(columns={"ret_t": "target"}).assign(period="train")


def add_disclosure(df: pd.DataFrame, scores: pd.DataFrame, factor: str = "DISC") -> pd.DataFrame:
    name, agg, empty = DISCLOSURE_SPECS[factor]
    x = disclosure_scores_to_panel(df, scores, name, DEFAULT_CONFIG, agg=agg, empty=empty)
    out = df.copy()
    out[RANK + factor] = rank_by_month(x, out["date"], DEFAULT_CONFIG.rank_low, DEFAULT_CONFIG.rank_high)
    return out


def _fit(model, d, seeds):
    if model == "mlp":
        ps = [predict(train_model(d["X_train"], d["y_train"], name="mlp", representation="rank",
                                  params={"random_state": s}), d["X_valid"]) for s in seeds]
        return np.mean(np.column_stack(ps), axis=1)
    return predict(train_model(d["X_train"], d["y_train"], name=model, representation="rank"), d["X_valid"])


def run_walk_forward(df, factors, models=MODELS, seeds=MLP_SEEDS, label="A",
                     scores: pd.DataFrame | None = None, disc_factor: str | None = None) -> pd.DataFrame:
    cols = [RANK + f for f in factors]
    out = []
    for fold in walk_forward_folds("1B"):
        dfy = df
        if scores is not None:
            y = int(fold.valid_start[:4])
            sc = scores[scores["model_year"] == y - 1] if "model_year" in scores.columns else scores
            if sc.empty:
                raise ValueError(f"{fold.name}: model_year == {y - 1} 인 점수가 없습니다.")
            dfy = add_disclosure(df, sc, disc_factor)
        d = split_fold(dfy, fold, cols, target="rank", config=DEFAULT_CONFIG)
        for m in models:
            res = d["meta_valid"].assign(target=d["y_valid"].values, prediction=_fit(m, d, seeds))
            ic = calculate_monthly_ic(res, min_assets=DEFAULT_CONFIG.ic_min_assets)
            out.append(ic.assign(model=m, spec=label, fold=fold.name))
            print(f"[{label}] {fold.name} {m:5s} IC {ic['ic'].mean():+.4f}")
    return pd.concat(out, ignore_index=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--panel", required=True)
    ap.add_argument("--scores", default=None, help="disclosure_scores.csv (없으면 모델 A만 실행)")
    ap.add_argument("--factor", default="DISC", choices=list(DISCLOSURE_SPECS))
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--out", default="outputs/stage2_panel")
    a = ap.parse_args(argv)
    models = tuple(a.models.split(","))
    df = load_panel(a.panel)
    base = list(FROZEN_FACTORS)
    ics = [run_walk_forward(df, base, models, label="A")]
    if a.scores:
        scores = pd.read_csv(a.scores, dtype={"asset_id": str})
        if "model_year" not in scores.columns:
            print("[경고] model_year 열이 없어 모든 fold에 같은 점수를 씁니다. "
                  "점수 모델을 전체 기간 라벨로 학습했다면 미래 정보가 섞입니다(협의안 A-9).")
        ics.append(run_walk_forward(df, base + [a.factor], models, label=f"A+{a.factor}",
                                    scores=scores, disc_factor=a.factor))
    ic = pd.concat(ics, ignore_index=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ic.to_csv(out / "monthly_ic.csv", index=False)
    rows = []
    for m in models:
        A = ic[(ic.model == m) & (ic.spec == "A")]
        row = {"model": m, **{f"A_{k}": v for k, v in summarize_ic(A).items() if k in ("mean_ic", "t_nw", "n_months")}}
        if a.scores:
            X = ic[(ic.model == m) & (ic.spec != "A")]
            c = compare_ic(X[["date", "ic"]], A[["date", "ic"]], lags=DEFAULT_CONFIG.newey_west_lags)
            row.update({"AX_mean_ic": X["ic"].mean(), "diff_AX_minus_A": c.get("mean_diff"),
                        "t_nw(참고)": c.get("t_nw"), "n_common_months": c.get("n_common_months")})
        rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "summary.csv", index=False)
    ic["year"] = ic["date"].str[:4]
    ic.pivot_table(index=["model", "spec"], columns="year", values="ic", aggfunc="mean").round(4).to_csv(out / "by_year.csv")
    print(summ.round(4).to_string(index=False))
    return out


if __name__ == "__main__":
    main()
