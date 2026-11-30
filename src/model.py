"""시간순 분할과 모델 (개편 버전: 첨부 저장소 구조의 src/model.py).

README 인터페이스 ``rank_average_score(X_rank)``, ``train_model(X_train, y_train)``, ``predict(model, X)`` 를 유지한다.
- 시간순 검증 분할: 3-Fold, 1단계 walk-forward(wf_1A/1B/1C)(옛 src/folds.py)
- 학습 Target(return|rank)과 학습·검증 행렬 분할(옛 src/pipeline.py 일부)
- Rank Average / Ridge / GBRT / RF / MLP(옛 src/model.py)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import ASSET, DATE, DEFAULT_CONFIG, PERIOD, PipelineConfig, RANK_PREFIX, TARGET, TEST_START
from src.features import rank_by_month


# ===========================================================================
# 옛 src/folds.py
# ===========================================================================
# 시간순 검증 분할.
#
# - 기본: 중간보고서의 3-Fold Expanding Window (학습 시작 2001-01)
# - 1단계(학습기간 적합성): 공통 Validation 2018-01~2021-12 에서 학습창만 바꿔 비교
#     1A 2001-01~2017-12 (전체), 1B 2015-07~2017-12 (가격제한폭 확대 이후),
#     1C 2001-01~2015-06 (확대 이전만; '최근성' vs '표본 크기' 분리용 통제)
# - 1단계 본 판정(2026-11-12 재설계): Expanding walk-forward. 2018·2019·2020·2021년을 매년 다시 학습해 예측
#     wf_1A: 2001-01 ~ (Y−1)-12 / wf_1B: 2015-07 ~ (Y−1)-12 / wf_1C: 2001-01 ~ 2015-06 (고정 통제)
#     네 해의 월별 IC(48개월)를 이어 붙여 비열등성을 판정한다(src.noninferiority).
#   window_1A/1B/1C(단일 Fold, 1회 학습)는 11/12 결정으로 판정에서 제외했다(walk-forward 2018년과 같은 학습창).
# - 어떤 fold도 warmup(2000)을 학습에 쓰거나 test(2022~)를 건드리지 않는다.
TRAIN_FIRST = "2001-01"


@dataclass(frozen=True)
class Fold:
    name: str
    train_start: str
    train_end: str
    valid_start: str
    valid_end: str

    def __post_init__(self):
        for v in (self.train_start, self.train_end, self.valid_start, self.valid_end):
            if len(v) != 7 or v[4] != "-":
                raise ValueError(f"{self.name}: 월은 'YYYY-MM' 형식이어야 합니다: {v}")
        if not (TRAIN_FIRST <= self.train_start <= self.train_end < self.valid_start <= self.valid_end):
            raise ValueError(f"{self.name}: 기간 순서가 잘못되었습니다 {asdict(self)}")
        if self.valid_end >= TEST_START:
            raise ValueError(f"{self.name}: Validation이 test 구간({TEST_START}~)을 침범합니다.")

    def to_dict(self):
        return asdict(self)


_BASE = [("fold1", "2009-12", "2010-01", "2013-12"),
         ("fold2", "2013-12", "2014-01", "2017-12"),
         ("fold3", "2017-12", "2018-01", "2021-12")]


def expanding_folds(train_start: str = TRAIN_FIRST) -> list[Fold]:
    """3-Fold Expanding. train_start를 늦추면 학습 기간이 없는 fold는 제외한다."""
    return [Fold(n, train_start, te, vs, ve) for n, te, vs, ve in _BASE if train_start <= te]


EXPERIMENTS: dict[str, list[Fold]] = {
    "3fold": expanding_folds(),
    "window_1A": [Fold("1A", "2001-01", "2017-12", "2018-01", "2021-12")],
    "window_1B": [Fold("1B", "2015-07", "2017-12", "2018-01", "2021-12")],
    "window_1C": [Fold("1C", "2001-01", "2015-06", "2018-01", "2021-12")],
    "3fold_from_2015_07": expanding_folds("2015-07"),
}


WF_YEARS = (2018, 2019, 2020, 2021)
WF_START = {"1A": "2001-01", "1B": "2015-07", "1C": "2001-01"}


def walk_forward_folds(window: str, years=WF_YEARS) -> list[Fold]:
    """1단계 walk-forward. 1A·1B는 예측 연도 직전 12월까지 확장, 1C는 2015-06에서 고정."""
    if window not in WF_START:
        raise KeyError(f"알 수 없는 학습창: {window}")
    out = []
    for y in years:
        end = "2015-06" if window == "1C" else f"{y - 1}-12"
        out.append(Fold(f"wf{y}", WF_START[window], end, f"{y}-01", f"{y}-12"))
    return out


EXPERIMENTS.update({f"wf_{w}": walk_forward_folds(w) for w in WF_START})
# 2026-11-15: Validation 길이별 강건성(V60)용 2017년 walk-forward (본 판정에는 쓰지 않음)
EXPERIMENTS.update({f"wf2017_{w}": walk_forward_folds(w, years=(2017,)) for w in WF_START})


def get_folds(experiment: str) -> list[Fold]:
    if experiment not in EXPERIMENTS:
        raise KeyError(f"알 수 없는 실험: {experiment}. 선택지: {list(EXPERIMENTS)}")
    return EXPERIMENTS[experiment]


# ===========================================================================
# 옛 src/pipeline.py (TARGETS, make_train_target, split_final, split_fold)
# ===========================================================================
# 팩터 데이터 처리 -> 모델 입력까지의 파이프라인.
#
# panel = load_data("data/raw")
# external = load_external("data/external/standard")      # 없는 자료는 자동으로 건너뜀
# feat, info = build_feature_table(panel, external)
# for fold in get_folds("3fold"):
#     data = split_fold(feat, fold, feature_columns(feat, "rank"))
#     ...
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


# ===========================================================================
# 옛 src/model.py
# ===========================================================================
# 모델 학습 인터페이스.
#
# 모든 학습 기반 전처리(결측 대체, 표준화)는 sklearn Pipeline 안에서 fold의 Train으로만 적합된다.
# - Rank 입력: 결측 -> 범위 중앙(중립값). 학습 통계를 쓰지 않는다.
# - Raw 입력 : 결측 -> fold Train 중앙값(확정 11/12), 선형·MLP는 fold Train 기준 표준화.
# 하이퍼파라미터 기본값은 탐색 전 초안이며 탐색 규칙은 Validation 확인 전에 확정한다.
#
# 난수 관련 확정 규칙 (2026-11-12, 1단계 재설계 결정 2·5, docs/PIPELINE.md 사전 확정 기록)
# - MLP: 시드 MLP_SEEDS(0~4) 5개로 각각 학습하고 예측을 평균한 값을 MLP 예측으로 쓴다(main._fit_predict).
#        모든 학습창·Fold·연도에 같은 시드를 쓴다. 시드별 예측·IC는 참고로 함께 저장한다.
# - GBRT: 조기 종료(early_stopping)를 끄고 트리 200개로 고정한다. sklearn 기본('auto')은 학습 자료가 1만 행을
#         넘으면 학습 자료의 10%를 무작위로 떼어 조기 종료하므로, 시드에 따라 트리 수가 달라지고(1B 33~102개)
#         중간보고서의 "무작위 검증이나 Early Stopping으로 시간순 검증 원칙을 위반하지 않는다"에 어긋난다.
#         조기 종료를 끄면 난수를 쓰지 않아 결과가 시드와 무관하다(random_state=0 기록).
# - RF(참고): random_state=0 고정.
DEFAULT_PARAMS = {   # 확정(2026-11-12): 탐색 없이 이 값 사용 (한계로 기록)
    "ridge": {"alpha": 1.0},
    "gbrt": {"max_iter": 200, "learning_rate": 0.05, "max_depth": 3, "early_stopping": False, "random_state": 0},
    "rf": {"n_estimators": 300, "max_depth": 6, "min_samples_leaf": 200, "n_jobs": -1, "random_state": 0},
    "mlp": {"hidden_layer_sizes": (32, 16), "alpha": 1e-3, "max_iter": 200, "random_state": 0},
}
MODEL_NAMES = ["rank_average", *DEFAULT_PARAMS]
MLP_SEEDS = (0, 1, 2, 3, 4)   # 확정(2026-11-12): MLP는 이 시드들의 예측 평균


def rank_average_score(X_rank: pd.DataFrame, signs: dict[str, int] | None = None,
                       neutral: float = 0.0) -> pd.Series:
    """가설 방향을 정렬한 rank factor 동일가중 평균.

    signs: {factor 이름 또는 컬럼명: +1/-1}. 음(-) 가설 팩터는 부호를 뒤집어 '높을수록 좋음'으로 맞춘다.
    결측은 중간보고서 원칙대로 중립값(Rank 범위 중앙, 기본 0)으로 채운 뒤 평균한다.
    (결측을 빼고 평균하면 관측 팩터가 1~2개뿐인 종목이 극단 점수를 받는다.) 학습이 필요 없다.
    """
    X = X_rank.copy().fillna(neutral)
    if signs is not None:
        for c in X.columns:
            name = c[len(RANK_PREFIX):] if c.startswith(RANK_PREFIX) else c
            s = signs.get(c, signs.get(name))
            if s is None:
                raise KeyError(f"{c}: 가설 부호가 없습니다.")
            X[c] = X[c] * s
    return X.mean(axis=1)


def make_model(name: str = "ridge", representation: str = "raw",
               config: PipelineConfig = DEFAULT_CONFIG, params: dict | None = None) -> Pipeline:
    if name not in DEFAULT_PARAMS:
        raise KeyError(f"알 수 없는 모델: {name}. 선택지: {list(DEFAULT_PARAMS)}")
    p = {**DEFAULT_PARAMS[name], **(params or {})}
    if representation == "rank":
        center = (config.rank_low + config.rank_high) / 2
        steps = [("impute", SimpleImputer(strategy="constant", fill_value=center, keep_empty_features=True))]
    elif representation == "raw":
        steps = [("impute", SimpleImputer(strategy=config.raw_impute_strategy, keep_empty_features=True))]
        if name in ("ridge", "mlp"):
            steps.append(("scale", StandardScaler()))
    else:
        raise ValueError("representation은 'raw' 또는 'rank'")
    est = {"ridge": Ridge, "gbrt": HistGradientBoostingRegressor,
           "rf": RandomForestRegressor, "mlp": MLPRegressor}[name](**p)
    return Pipeline(steps + [("model", est)])


def train_model(X_train: pd.DataFrame, y_train: pd.Series, name: str = "ridge",
                representation: str = "raw", config: PipelineConfig = DEFAULT_CONFIG,
                params: dict | None = None) -> RegressorMixin:
    """공통 학습 인터페이스 (기존 train_model(X, y) 호출과 호환: 기본 Raw + Ridge)."""
    model = make_model(name, representation, config, params)
    model.fit(X_train, y_train)
    return model


def predict(model: RegressorMixin, X: pd.DataFrame) -> np.ndarray:
    """학습된 모델로 종목별 예측 점수를 반환한다."""
    return model.predict(X)
