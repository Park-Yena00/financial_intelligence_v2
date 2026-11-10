"""팩터 데이터 처리 -> 모델 입력까지의 파이프라인.

    panel = load_data("data/raw")
    external = load_external("data/external/standard")      # 없는 자료는 자동으로 건너뜀
    feat, info = build_feature_table(panel, external)
    for fold in get_folds("3fold"):
        data = split_fold(feat, fold, feature_columns(feat, "rank"))
        ...
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.config import DEFAULT_CONFIG, PipelineConfig
from src.factors import BUILDERS, REGISTRY, ExternalData, resolve
from src.folds import Fold
from src.preprocess import add_representations, rank_by_month
from src.schema import ASSET, BASE_COLUMNS, BASE_PREFIX, DATE, PERIOD, TARGET


@dataclass
class FeatureInfo:
    computed: list[str]
    skipped: dict[str, str]
    config: dict
    notes: list[str] = field(default_factory=list)


def compute_base_factors(panel: pd.DataFrame, external: ExternalData | None = None, factors=None,
                         config: PipelineConfig = DEFAULT_CONFIG) -> tuple[pd.DataFrame, FeatureInfo]:
    external = external or ExternalData()
    names, skipped = resolve(factors, external.available())
    builders = list(dict.fromkeys(REGISTRY[n].builder for n in names))
    parts = []
    for b in builders:
        res = BUILDERS[b](panel, external, config)
        if not res.index.equals(panel.index):
            raise ValueError(f"builder '{b}'가 panel과 다른 index를 반환했습니다.")
        parts.append(res[[c for c in res.columns if c in names]])
    base = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=panel.index)
    base = base[names].add_prefix(BASE_PREFIX)
    notes = []
    if "TURNOVER" in names and external.daily is not None and "shares" not in external.daily:
        notes.append("TURNOVER: 일별 상장주식수가 없어 월말 raw_shares로 근사")
    if "MAX" in names and external.daily is not None and not {"upper_hit", "lower_hit"} <= set(external.daily):
        notes.append("MAX: 상하한가 플래그가 없어 수익률·가격제한폭으로 근사 판정")
    return base, FeatureInfo(names, skipped, config.to_dict(), notes)


def build_feature_table(panel: pd.DataFrame, external: ExternalData | None = None, factors=None,
                        config: PipelineConfig = DEFAULT_CONFIG, verbose: bool = True
                        ) -> tuple[pd.DataFrame, FeatureInfo]:
    """panel(load_data 출력) -> 기본 컬럼 + x_<factor> + f_raw_<factor> + f_rank_<factor>."""
    base, info = compute_base_factors(panel, external, factors, config)
    df = pd.concat([panel[BASE_COLUMNS], base], axis=1)
    df = add_representations(df, info.computed, config)
    if verbose:
        print(f"[features] 계산: {info.computed}")
        for k, v in info.skipped.items():
            print(f"[features] 건너뜀 {k}: {v}")
        for n in info.notes:
            print(f"[features] 주의 {n}")
    return df, info


TARGETS = ("return", "rank")


def make_train_target(tr: pd.DataFrame, target: str = "return", config: PipelineConfig = DEFAULT_CONFIG) -> pd.Series:
    """학습 Target. return = 실제 수정 월수익률, rank = 같은 월 학습 표본 내 평균순위(Rank 범위로 정규화).

    Rank Target은 같은 월의 정답끼리만 순위화하므로 다른 기간 정보가 섞이지 않는다.
    어느 Target으로 학습하든 평가는 실제 수익률과의 Spearman IC로 한다.
    """
    if target == "return":
        return tr[TARGET]
    if target == "rank":
        return rank_by_month(tr[TARGET], tr[DATE], config.rank_low, config.rank_high)
    raise ValueError(f"target은 {TARGETS} 중 하나")


def split_fold(df: pd.DataFrame, fold: Fold, feature_cols, period: str = "train", target: str = "return",
               config: PipelineConfig = DEFAULT_CONFIG) -> dict:
    """fold 기간으로 학습·검증 행렬을 만든다. target 결측 행은 제외(학습·평가 불가).

    y_train은 target 설정(return|rank)을 따르고, y_valid는 항상 실제 수익률이다.
    """
    usable = df[(df[PERIOD] == period) & df[TARGET].notna()]
    tr = usable[(usable[DATE] >= fold.train_start) & (usable[DATE] <= fold.train_end)]
    va = usable[(usable[DATE] >= fold.valid_start) & (usable[DATE] <= fold.valid_end)]
    if tr.empty or va.empty:
        raise ValueError(f"{fold.name}: 학습 또는 검증 표본이 비었습니다.")
    cols = list(feature_cols)
    return {"X_train": tr[cols], "y_train": make_train_target(tr, target, config),
            "X_valid": va[cols], "y_valid": va[TARGET],
            "meta_train": tr[[DATE, ASSET]], "meta_valid": va[[DATE, ASSET]]}


def split_final(df: pd.DataFrame, feature_cols, train_start: str = "2001-01", train_end: str = "2021-12",
                target: str = "return", config: PipelineConfig = DEFAULT_CONFIG) -> dict:
    """최종 학습(train 전체) / Test 예측 행렬.

    Test는 target 유무로 행을 거르지 않는다: 특성 결측 종목도 (중립값 대체로) 예측을 만든다.
    평가 단계에서 실제 수익률이 있는 행만 IC에 들어간다.
    """
    if not (df[PERIOD] == "test").any():
        raise ValueError("test 행이 없습니다. load_data(include_test=True)로 만든 feature table이 필요합니다.")
    usable = df[(df[PERIOD] == "train") & df[TARGET].notna()]
    tr = usable[(usable[DATE] >= train_start) & (usable[DATE] <= train_end)]
    te = df[df[PERIOD] == "test"]
    cols = list(feature_cols)
    return {"X_train": tr[cols], "y_train": make_train_target(tr, target, config),
            "X_valid": te[cols], "y_valid": te[TARGET],
            "meta_train": tr[[DATE, ASSET]], "meta_valid": te[[DATE, ASSET]]}
