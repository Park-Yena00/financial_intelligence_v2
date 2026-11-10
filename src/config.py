"""파이프라인 정책 설정.

여기 있는 값 중 ``DRAFT`` 표시가 붙은 것은 **초안**이다. Validation 결과를 보기 전에
팀이 확정하고 docs/PIPELINE.md의 '사전 확정 기록'에 남긴 뒤 바꾸지 않는다.
실험마다 실제로 쓴 값은 ``PipelineConfig.to_dict()``로 결과 폴더에 저장된다.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class PipelineConfig:
    # ---- 월별 횡단면 표현 (Raw / Rank) ----
    winsor_lower: float = 0.01            # DRAFT: 월별 하위 절단 분위
    winsor_upper: float = 0.99            # DRAFT: 월별 상위 절단 분위
    rank_low: float = -0.5                # DRAFT: Rank 범위 하한 (중립값 = 범위 중앙)
    rank_high: float = 0.5                # DRAFT: Rank 범위 상한
    add_missing_flags: bool = False       # DRAFT: m_<factor> 결측 지시변수 생성 여부

    # ---- Fold 내부 결측 대체 (학습 기간에서만 적합) ----
    raw_impute_strategy: str = "median"   # DRAFT: Raw 입력 결측 대체 (fold train 통계)
    # Rank 입력 결측은 범위 중앙(중립값)으로 채운다. 학습 통계를 쓰지 않는다.

    # ---- 재무자료 이용 가능 시점 ----
    fallback_lag_days_quarter: int = 45   # DRAFT: 공시일 없는 분기·반기 자료의 보수적 지연
    fallback_lag_days_annual: int = 90    # DRAFT: 공시일 없는 사업보고서(연간)의 보수적 지연
    month_end_shift: bool = True          # 월말 당일 공개는 포함 여부가 불확실하므로 다음 달로 미룬다
    max_fundamental_age_months: int = 18  # DRAFT: 이보다 오래된 재무값은 사용하지 않음(NaN)
    negative_book: str = "nan"            # DRAFT: 자본<=0 인 B/M·ROE 처리 ("nan" | "keep")
    fundamental_basis: str = "consolidated_first"  # DRAFT: "consolidated_first" | "consolidated" | "separate"

    # ---- 일별 자료 기반 팩터 ----
    beta_window_months: int = 12          # DRAFT: CAPM Beta 추정창(개월, 일별 수익률)
    beta_min_days: int = 120              # DRAFT: Beta 추정 최소 공통 관측일 수
    rf_day_count: int = 365               # DRAFT: CD 연율(%) -> 일별 무위험수익률 환산 일수
    limit_change_date: str = "2015-06-15"  # 가격제한폭 확대 시행일 (±15% -> ±30%)
    limit_before: float = 0.15
    limit_after: float = 0.30
    limit_tolerance: float = 0.005        # DRAFT: 플래그 없이 수익률로 상하한가를 판정할 때의 허용오차
    min_trading_days: int = 10            # DRAFT: Turnover·MAX 계산 최소 거래일 수

    # ---- 거시 민감도 ----
    macro_beta_window_months: int = 60    # DRAFT: 거시 민감도 추정창(개월, 월별 수익률)
    macro_beta_min_months: int = 36       # DRAFT: 거시 민감도 최소 관측 개월 수

    # ---- 2단계 공시 위험 ----
    disclosure_window_months: int = 12            # DRAFT: 최근 N개월 공시의 최댓값
    disclosure_available_from: str = "2015-07"    # DRAFT: 공시 점수 원천이 있는 첫 target 월 (이전은 NaN)

    # ---- 평가 ----
    ic_min_assets: int = 30               # DRAFT: 월별 IC를 정의할 최소 유효 종목 수
    newey_west_lags: int = 3              # DRAFT: 월별 IC 차이 검정의 Newey-West lag

    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_CONFIG = PipelineConfig()
