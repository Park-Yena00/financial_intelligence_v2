"""모델 학습 인터페이스.

모든 학습 기반 전처리(결측 대체, 표준화)는 sklearn Pipeline 안에서 fold의 Train으로만 적합된다.
- Rank 입력: 결측 -> 범위 중앙(중립값). 학습 통계를 쓰지 않는다.
- Raw 입력 : 결측 -> fold Train 중앙값(DRAFT), 선형·MLP는 fold Train 기준 표준화.
하이퍼파라미터 기본값은 탐색 전 초안이며 탐색 규칙은 Validation 확인 전에 확정한다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import DEFAULT_CONFIG, PipelineConfig
from src.schema import RANK_PREFIX

DEFAULT_PARAMS = {   # DRAFT: 탐색 전 기본값
    "ridge": {"alpha": 1.0},
    "gbrt": {"max_iter": 200, "learning_rate": 0.05, "max_depth": 3, "random_state": 0},
    "rf": {"n_estimators": 300, "max_depth": 6, "min_samples_leaf": 200, "n_jobs": -1, "random_state": 0},
    "mlp": {"hidden_layer_sizes": (32, 16), "alpha": 1e-3, "max_iter": 200, "random_state": 0},
}
MODEL_NAMES = ["rank_average", *DEFAULT_PARAMS]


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
