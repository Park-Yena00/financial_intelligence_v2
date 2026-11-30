"""팩터 데이터 처리 -> 모델 학습 -> 월별 Spearman IC 평가 실행 진입점 (개편 버전).

첨부 저장소 구조: main.py -> src/data_loader.py -> src/features.py -> src/model.py -> src/evaluation.py
개편 버전은 2021-12-31까지의 자료만 쓴다(src/data_loader.py DATA_END, TEST_LOCKED).

예시
  python main.py --build-data --shared1 <공유용1> --shared2 <공유용2> --ivol-dir <ivol> --macro-dir <월별거시변수csv>
                                                          # 원본(읽기만) -> data/external/standard/ 표준 파일
  python main.py --demo                                   # 합성 데이터로 전체 흐름 확인
  python main.py                                          # data/raw (+ data/external/standard 있으면 사용)
  python main.py --experiment wf_1B --models ridge,gbrt,mlp --representations rank --target rank   # 1단계 walk-forward
  python main.py --factors REV,MOM3,MOM6,MOM12_2,MOM12_6,SIZE
  python main.py --target rank                            # Rank Target 학습 (평가는 동일하게 실제 수익률 IC)
  python main.py --final --confirm-test-access --train-start 2001-01   # 개편 버전에서는 Test 잠금으로 거부됨

결과: outputs/<실험>_<시각>/ 에 run_meta.json(설정·입력 해시·팩터 목록), coverage_*.csv,
      single_factor_ic.csv, monthly_ic.csv, summary.csv, predictions.csv.gz
test(2022~2025)는 --final --confirm-test-access 를 함께 준 경우에만 로드한다(개편 버전은 TEST_LOCKED 로 거부).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from src.data_loader import (ASSET, DATA_END, DATE, DEFAULT_CONFIG, DEFAULT_EXTERNAL_DIR, RANK_PREFIX, TARGET,
                             ExternalData, build_dataguide_standard, build_ivol_standard, build_macro_standard,
                             load_data, load_external)
from src.evaluation import calculate_monthly_ic, compare_ic, summarize_ic
from src.features import (FROZEN_FACTORS, build_feature_table, coverage_report, feature_columns, mapping_report,
                          registry_table, signs)
from src.model import (DEFAULT_PARAMS, MLP_SEEDS, get_folds, predict, rank_average_score, split_final, split_fold,
                       train_model)


def _hashes(folder: Path, pattern: str, include_test: bool = False) -> dict:
    if not folder.exists():
        return {}
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.glob(pattern)) if include_test or not p.name.startswith("test_")}


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def _fit_predict(model, rep, d, cols, sgn, config, target, mlp_seeds=MLP_SEEDS):
    """(예측, {시드: 예측}). MLP는 시드별로 학습해 예측을 평균한다(2026-11-12 확정). 다른 모델은 시드별 결과 없음."""
    if model == "rank_average":
        center = (config.rank_low + config.rank_high) / 2
        return rank_average_score(d["X_valid"][[c for c in cols if c.startswith(RANK_PREFIX)]], sgn,
                                  neutral=center).values, {}
    if model == "mlp":
        per = {s: predict(train_model(d["X_train"], d["y_train"], name=model, representation=rep, config=config,
                                      params={"random_state": s}), d["X_valid"]) for s in mlp_seeds}
        return np.mean(np.column_stack(list(per.values())), axis=1), per
    m = train_model(d["X_train"], d["y_train"], name=model, representation=rep, config=config)
    return predict(m, d["X_valid"]), {}


def _load(args):
    """(panel, external). final 모드에서만 test를 연다."""
    include_test = bool(args.final)
    if args.demo:
        from src.data_loader import make_external, write_raw_dir
        tmp = Path(tempfile.mkdtemp(prefix="fdi_demo_"))
        data_dir = write_raw_dir(tmp / "raw", include_test=include_test)
        panel = load_data(str(data_dir), include_test=include_test)
        external = make_external(panel, daily_end="2025-12-31" if include_test else "2021-12-31")
        return panel, external
    panel = load_data(str(Path(args.data_dir)), include_test=include_test)
    ext_dir = Path(args.external_dir)
    external = load_external(str(ext_dir), include_test=include_test) if ext_dir.exists() else ExternalData()
    return panel, external


def run(args) -> Path:
    config = DEFAULT_CONFIG
    if args.final and not args.confirm_test_access:
        raise SystemExit("--final 은 Test(2022~2025)를 엽니다. 최종평가가 공식 허용된 경우에만 "
                         "--confirm-test-access 를 함께 지정하세요.")
    panel, external = _load(args)

    # 기본 = 확정 16개(모델 A). --add-factors 로 공시 팩터 등을 더함(모델 A+X)
    factors = args.factors.split(",") if args.factors else list(FROZEN_FACTORS)
    if args.add_factors:
        factors += [f for f in args.add_factors.split(",") if f and f not in factors]
    feat, info = build_feature_table(panel, external, factors, config)
    computed = info.computed
    sgn = signs(computed)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = "FINAL_TEST" if args.final else args.experiment
    out = Path(args.out) / f"{tag}_{stamp}{'_demo' if args.demo else ''}"
    out.mkdir(parents=True, exist_ok=True)

    # 데이터 점검: 커버리지(학습 구간 기준), 외부자료 종목 매핑
    cov = coverage_report(feat, computed, periods=("train", "test") if args.final else ("train",))
    cov["overall"].to_csv(out / "coverage_overall.csv")
    cov["by_year"].to_csv(out / "coverage_by_year.csv")
    cov["by_month"].to_csv(out / "coverage_by_month.csv")
    missing = [mapping_report(panel, getattr(external, k)["asset_id"], k)
               for k in ("fundamentals", "daily") if getattr(external, k) is not None]
    if missing:
        pd.concat(missing).to_csv(out / "mapping_missing.csv", index=False)

    models = args.models.split(",")
    reps = args.representations.split(",")
    seeds = tuple(int(s) for s in args.mlp_seeds.split(","))
    if args.final:
        train_start = args.train_start or "2001-01"
        units = [("final", lambda cols: split_final(feat, cols, train_start, "2021-12", args.target, config))]
        print(f"[final] 학습 {train_start}~2021-12 -> Test 2022-01~2025-12 예측 (설정 변경 없이 1회)")
    else:
        folds = get_folds(args.experiment)
        units = [(f.name, (lambda f: lambda cols: split_fold(feat, f, cols, target=args.target, config=config))(f))
                 for f in folds]

    preds, ics, rows, single = [], [], [], []
    for unit, make in units:
        # 단일 Factor 기준선: 가설 방향 정렬한 rank factor 그대로를 점수로 사용 (학습 없음)
        sf = make(feature_columns(feat, "rank", computed))
        for f in computed:
            res = sf["meta_valid"].assign(target=sf["y_valid"].values,
                                          prediction=sf["X_valid"][RANK_PREFIX + f].values * sgn[f])
            s = summarize_ic(calculate_monthly_ic(res, min_assets=config.ic_min_assets))
            single.append({"fold": unit, "factor": f, "sign": sgn[f], **s})

        for model in models:
            for rep in (["rank"] if model == "rank_average" else reps):
                cols = feature_columns(feat, rep, computed, with_missing_flags=config.add_missing_flags)
                d = make(cols)
                pred, per_seed = _fit_predict(model, rep, d, cols, sgn, config, args.target, seeds)
                key = f"{model}|{rep}" + ("" if model == "rank_average" else f"|{args.target}")
                # MLP 시드별 결과는 참고용 키 'mlp#s<시드>|...' 로 함께 저장한다(판정은 시드 평균 'mlp|...').
                for k, p_ in [(key, pred)] + [(f"mlp#s{s}|{rep}|{args.target}", v) for s, v in per_seed.items()]:
                    res = d["meta_valid"].assign(target=d["y_valid"].values, prediction=p_, fold=unit, model=k)
                    ic = calculate_monthly_ic(res, min_assets=config.ic_min_assets).assign(fold=unit, model=k)
                    if k == key:
                        preds.append(res)
                    ics.append(ic)
                    rows.append({"fold": unit, "model": k, "n_train": len(d["X_train"]),
                                 "n_eval_rows": len(d["X_valid"]),
                                 "n_eval_with_target": int(d["y_valid"].notna().sum()), **summarize_ic(ic)})
                    print(f"[{unit}] {k:26s} mean IC {rows[-1]['mean_ic']:+.4f} "
                          f"(t_NW {rows[-1]['t_nw']:+.2f}, {rows[-1]['n_months']}개월)")

    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(single).to_csv(out / "single_factor_ic.csv", index=False)
    all_ic = pd.concat(ics)
    all_ic.to_csv(out / "monthly_ic.csv", index=False)
    # 같은 월 집합에서 각 모델 vs Rank Average 의 월별 IC 차이 (Newey-West)
    base = all_ic[all_ic["model"] == "rank_average|rank"]
    if not base.empty:
        cmp_rows = [{"model": k, "vs": "rank_average|rank",
                     **compare_ic(g[[DATE, "ic"]], base[[DATE, "ic"]], lags=config.newey_west_lags)}
                    for k, g in all_ic.groupby("model") if k != "rank_average|rank"]
        pd.DataFrame(cmp_rows).to_csv(out / "model_vs_rank_average.csv", index=False)
    pd.concat(preds)[[DATE, ASSET, "fold", "model", TARGET, "prediction"]] \
        .to_csv(out / ("predictions_test.csv.gz" if args.final else "predictions.csv.gz"), index=False)
    registry_table().to_csv(out / "factor_registry.csv", index=False)
    meta = {
        "mode": "final_test" if args.final else "validation", "experiment": args.experiment,
        "train_start": args.train_start, "target": args.target, "demo": args.demo, "created": stamp,
        "units": [u for u, _ in units], "models": models, "representations": reps,
        "mlp_seeds": list(seeds), "model_params": DEFAULT_PARAMS,
        "factors_computed": computed, "factors_skipped": info.skipped, "notes": info.notes,
        "config": info.config, "git_commit": _git_commit(),
        "input_hashes": {} if args.demo else {**_hashes(Path(args.data_dir), "*.csv", args.final),
                                               **_hashes(Path(args.external_dir), "*.csv", args.final)},
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                     "numpy": np.__version__, "sklearn": sklearn.__version__},
        "argv": sys.argv,
    }
    br = Path(args.external_dir) / "build_report.json"
    if br.exists() and not args.demo:
        meta["external_source_sha256"] = json.loads(br.read_text()).get("source_sha256", {})
    if not args.final:
        meta["folds"] = [f.to_dict() for f in get_folds(args.experiment)]
    (out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str))
    print(f"결과 저장: {out}")
    return out


def build_data(args) -> Path:
    """원본(DataGuide·IVOL·거시 CSV, 읽기만) -> 표준 형식 파일. 옛 `python -m src.ingest.*` 세 명령을 한 번에 한다.

    원본은 읽은 직후 메모리에서 DATA_END(2021-12-31) 이후 행을 버린다(src/data_loader.py).
    """
    std = Path(args.external_dir)
    root = std.parent.parent if std.name == "standard" and std.parent.name == "external" else Path("data")
    if not (args.shared1 and args.shared2 and args.ivol_dir and args.macro_dir):
        raise SystemExit("--build-data 에는 --shared1 --shared2 --ivol-dir --macro-dir 가 모두 필요합니다.")
    build_dataguide_standard([args.shared1, args.shared2], root, root / "external" / "cache", verbose=False)
    build_ivol_standard(args.ivol_dir, args.shared1, std, verbose=False)
    macro = Path(args.macro_dir)
    find = lambda key: next(iter(sorted(macro.glob(f"{key}_*.csv"))), None)
    rate, wti, fx = find("금리"), find("유가"), find("환율")
    if not (rate and wti and fx):
        raise SystemExit(f"{macro} 에서 금리_*.csv · 유가_*.csv · 환율_*.csv 를 찾지 못했습니다.")
    m = build_macro_standard(rate, wti, fx)
    m.to_csv(std / "macro_monthly.csv", index=False)
    meta = {"source": "팀 수집 CSV (ECOS CD91·원/달러 매매기준율, FRED WTI)", "level": "end", "rule": "월별 마지막 영업일 값",
            "first_month": m["date"].min(), "last_month": m["date"].max(), "data_end": DATA_END,
            "source_sha256": {k: hashlib.sha256(Path(v).read_bytes()).hexdigest() for k, v in
                              {"rate": rate, "wti": wti, "fx": fx}.items()}}
    (std / "macro_monthly.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"표준 파일 저장: {std} (자료 끝 {DATA_END})")
    return std


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="팩터 처리 -> 모델 -> 월별 IC")
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--external-dir", default=DEFAULT_EXTERNAL_DIR)
    ap.add_argument("--experiment", default="3fold",
                    help="3fold | wf_1A | wf_1B | wf_1C (1단계 walk-forward) | window_1A/1B/1C (단일 Fold, 판정 제외)")
    ap.add_argument("--factors", default=None, help="콤마 구분. 기본: 1단계 확정 16개(src.factors.FROZEN_FACTORS)")
    ap.add_argument("--add-factors", default=None, help="기본 16개에 더할 팩터(콤마). 예: DISC -> 2단계 모델 A+X")
    ap.add_argument("--models", default="rank_average,ridge", help="rank_average,ridge,gbrt,rf,mlp")
    ap.add_argument("--representations", default="raw,rank")
    ap.add_argument("--target", default="return", choices=["return", "rank"], help="학습 Target")
    ap.add_argument("--final", action="store_true", help="최종평가: train 전체 학습 후 Test 예측·평가")
    ap.add_argument("--confirm-test-access", action="store_true", help="--final 과 함께 필수")
    ap.add_argument("--train-start", default=None, help="--final 학습 시작월 (예: 1단계 결과가 1B면 2015-07)")
    ap.add_argument("--mlp-seeds", default=",".join(map(str, MLP_SEEDS)),
                    help="MLP 시드(콤마). 확정 규칙: 0,1,2,3,4 의 예측 평균")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--demo", action="store_true", help="합성 데이터로 실행")
    ap.add_argument("--build-data", action="store_true", help="원본 -> 표준 파일만 만들고 끝낸다")
    ap.add_argument("--shared1", default=None, help="--build-data: 공유용1 폴더 (일별 종가·상하한가·거래량 등)")
    ap.add_argument("--shared2", default=None, help="--build-data: 공유용2 폴더 (재무·발표일)")
    ap.add_argument("--ivol-dir", default=None, help="--build-data: ivol 폴더 (DailyReturn·KospiReturn·smb·hml·cd)")
    ap.add_argument("--macro-dir", default=None, help="--build-data: 월별거시변수csv 폴더 (금리·유가·환율)")
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = parse_args()
    build_data(a) if a.build_data else run(a)
