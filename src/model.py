"""모델 학습 인터페이스.

모든 학습 기반 전처리(결측 대체, 표준화)는 sklearn Pipeline 안에서 fold의 Train으로만 적합된다.
- Rank 입력: 결측 -> 범위 중앙(중립값). 학습 통계를 쓰지 않는다.
- Raw 입력 : 결측 -> fold Train 중앙값(확정 11/12), 선형·MLP는 fold Train 기준 표준화.
하이퍼파라미터 기본값은 탐색 전 초안이며 탐색 규칙은 Validation 확인 전에 확정한다.

난수 관련 확정 규칙 (2026-11-12, 1단계 재설계 결정 2·5, docs/PIPELINE.md 사전 확정 기록)
- MLP: 시드 MLP_SEEDS(0~4) 5개로 각각 학습하고 예측을 평균한 값을 MLP 예측으로 쓴다(main._fit_predict).
       모든 학습창·Fold·연도에 같은 시드를 쓴다. 시드별 예측·IC는 참고로 함께 저장한다.
- GBRT: 조기 종료(early_stopping)를 끄고 트리 200개로 고정한다. sklearn 기본('auto')은 학습 자료가 1만 행을
        넘으면 학습 자료의 10%를 무작위로 떼어 조기 종료하므로, 시드에 따라 트리 수가 달라지고(1B 33~102개)
        중간보고서의 "무작위 검증이나 Early Stopping으로 시간순 검증 원칙을 위반하지 않는다"에 어긋난다.
        조기 종료를 끄면 난수를 쓰지 않아 결과가 시드와 무관하다(random_state=0 기록).
- RF(참고): random_state=0 고정.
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

DEFAULT_PARAMS = {   # 확정(2026-11-12): 탐색 없이 이 값 사용 (한계로 기록)
    "ridge": {"alpha": 1.0},
    "gbrt": {"max_iter": 200, "learning_rate": 0.05, "max_depth": 3, "early_stopping": False, "random_state": 0},
    "rf": {"n_estimators": 300, "max_depth": 6, "min_samples_leaf": 200, "n_jobs": -1, "random_state": 0},
    "mlp": {"hidden_layer_sizes": (32, 16), "alpha": 1e-3, "max_iter": 200, "random_state": 0},
    # 2026-11-25 X-SWAP: XGB-A(판정용, GBRT와 같은 트리 수·깊이·학습률, 나머지는 xgboost 기본값), XGB-B(참고, 라이브러리 기본값)
    "xgb": {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.05, "tree_method": "hist",
            "random_state": 0, "n_jobs": 1},
    "xgb_lib": {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.3, "tree_method": "hist",
                "random_state": 0, "n_jobs": 1},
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
    if name in ("xgb", "xgb_lib"):
        from xgboost import XGBRegressor   # xgboost-cpu 3.4.1 (오프라인 설치, requirements 참조)
        est = XGBRegressor(**p)
    else:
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
