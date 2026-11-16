"""파이프라인 정책 설정.

1단계 재실행 전(2026-11-12) 아래 값을 docs/PIPELINE.md '사전 확정 기록'에 확정했다(주석 '확정').
이후 Validation 결과를 이유로 바꾸지 않는다. Beta 관련 값(beta_*)은 BETA_DG를 그대로 쓰므로 실행에 쓰이지 않는다.
2단계 공시 관련 값(disclosure_*)은 아직 초안(DRAFT)이다.
실험마다 실제로 쓴 값은 ``PipelineConfig.to_dict()``로 결과 폴더에 저장된다.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class PipelineConfig:
    # ---- 월별 횡단면 표현 (Raw / Rank) ----
    winsor_lower: float = 0.01            # 확정(11/12): 월별 하위 절단 분위
    winsor_upper: float = 0.99            # 확정(11/12): 월별 상위 절단 분위
    rank_low: float = -0.5                # 확정(11/12): Rank 범위 하한 (중립값 = 범위 중앙)
    rank_high: float = 0.5                # 확정(11/12): Rank 범위 상한
    add_missing_flags: bool = False       # 확정(11/12): m_<factor> 결측 지시변수 생성 여부

    # ---- Fold 내부 결측 대체 (학습 기간에서만 적합) ----
    raw_impute_strategy: str = "median"   # 확정(11/12): Raw 입력 결측 대체 (fold train 통계)
    # Rank 입력 결측은 범위 중앙(중립값)으로 채운다. 학습 통계를 쓰지 않는다.

    # ---- 재무자료 이용 가능 시점 ----
    fallback_lag_days_quarter: int = 45   # 확정(11/12): 공시일 없는 분기·반기 자료의 보수적 지연
    fallback_lag_days_annual: int = 90    # 확정(11/12): 공시일 없는 사업보고서(연간)의 보수적 지연
    month_end_shift: bool = True          # 월말 당일 공개는 포함 여부가 불확실하므로 다음 달로 미룬다
    max_fundamental_age_months: int = 18  # 확정(11/12): 이보다 오래된 재무값은 사용하지 않음(NaN)
    negative_book: str = "nan"            # 확정(11/12): 자본<=0 인 B/M·ROE 처리 ("nan" | "keep")
    fundamental_basis: str = "consolidated_first"  # 확정(11/12, 원천이 주재무제표 basis='primary'이면 그대로 사용): "consolidated_first" | "consolidated" | "separate"

    # ---- 일별 자료 기반 팩터 ----
    beta_window_months: int = 12          # 미사용(BETA_DG 사용): CAPM Beta 추정창(개월, 일별 수익률)
    beta_min_days: int = 120              # 미사용(BETA_DG 사용): Beta 추정 최소 공통 관측일 수
    rf_day_count: int = 365               # 미사용(BETA 직접 계산용, IVOL은 252일): CD 연율(%) -> 일별 무위험수익률 환산 일수
    limit_change_date: str = "2015-06-15"  # 가격제한폭 확대 시행일 (±15% -> ±30%)
    limit_before: float = 0.15
    limit_after: float = 0.30
    limit_tolerance: float = 0.005        # 미사용(상하한가 가격 플래그 사용): 플래그 없이 수익률로 상하한가를 판정할 때의 허용오차
    min_trading_days: int = 10            # 확정(11/12): Turnover·MAX 계산 최소 거래일 수

    # ---- 거시 민감도 ----
    macro_beta_window_months: int = 60    # 확정(11/12): 거시 민감도 추정창(개월, 월별 수익률)
    macro_beta_min_months: int = 36       # 확정(11/12): 거시 민감도 최소 관측 개월 수

    # ---- 2단계 공시 위험 ----
    disclosure_window_months: int = 12            # DRAFT: 최근 N개월 공시 중 가장 위험한 값 (DISC 는 최솟값)
    disclosure_available_from: str = "2015-07"    # DRAFT: 공시 점수 원천이 있는 첫 target 월 (이전은 NaN)

    # ---- 평가 ----
    ic_min_assets: int = 30               # 확정(11/12): 월별 IC를 정의할 최소 유효 종목 수
    newey_west_lags: int = 3              # 확정(11/12): 월별 IC 차이 검정의 Newey-West lag

    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_CONFIG = PipelineConfig()
