from __future__ import annotations

import pandas as pd

from src.config import DEFAULT_CONFIG, PipelineConfig
from src.factors import ExternalData
from src.pipeline import build_feature_table


def make_features(df: pd.DataFrame, external: ExternalData | None = None, factors=None,
                  config: PipelineConfig = DEFAULT_CONFIG, verbose: bool = False) -> pd.DataFrame:
    """README 인터페이스 ``feature_df = make_features(df)`` 유지.

    - 입력: load_data() 출력 (월 x 종목 전체 격자, asset_id·date 정렬)
    - 출력: 기본 컬럼 + x_<factor>(변환 전) + f_raw_<factor> + f_rank_<factor>
    - 행 t의 feature는 t-1월 말까지 관측 가능한 정보만 사용한다 (tests/test_leakage.py로 검사)
    - external이 없으면 교수님 자료만으로 계산 가능한 가격 팩터만 만든다.
    자세한 결과(건너뛴 팩터 등)가 필요하면 src.pipeline.build_feature_table을 쓴다.
    """
    feat, _ = build_feature_table(df, external, factors, config, verbose=verbose)
    return feat
