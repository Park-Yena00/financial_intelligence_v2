"""확정 팩터 등록 (중간보고서 부록 A1 가설 부호).

새 팩터 추가 방법
1. builder(panel, external, config) -> DataFrame 작성 (행 t는 t-1월 말까지 정보만)
2. register_builder("<builder>", func); register(FactorSpec(...))
3. tests/test_leakage.py 가 자동으로 누수 검사 대상에 포함한다.
"""
from src.factors.daily import build_beta, build_beta_external, build_turnover_max
from src.factors.disclosure import build_disclosure_factors
from src.factors.fundamental import build_fundamental_factors
from src.factors.ivol import build_ivol
from src.factors.macro import build_macro_factors
from src.factors.price import build_price_factors
from src.factors.registry import (BUILDERS, REGISTRY, ExternalData, FactorSpec, register,
                                  register_builder, registry_table, resolve, signs)

register_builder("price", build_price_factors)
register_builder("fundamental", build_fundamental_factors)
register_builder("turnover_max", build_turnover_max)
register_builder("beta", build_beta)
register_builder("beta_dg", build_beta_external)
register_builder("ivol", build_ivol)
register_builder("macro", build_macro_factors)
register_builder("disclosure", build_disclosure_factors)

_F = ("fundamentals",)
for spec in [
    FactorSpec("REV", -1, "price", description="단기반전: r_{t-1}"),
    FactorSpec("MOM3", +1, "price", description="3개월 모멘텀 t-3~t-1"),
    FactorSpec("MOM6", +1, "price", description="6개월 모멘텀 t-6~t-1"),
    FactorSpec("MOM12_2", +1, "price", description="12-2 모멘텀 t-12~t-2"),
    FactorSpec("MOM12_6", +1, "price", description="12-6 모멘텀 t-12~t-7"),
    # 진단용 비교(기본 실행 제외): 직전 월을 뺀 단기 모멘텀 (11/11 탐색적 분석)
    FactorSpec("MOM3_S", +1, "price", group="aux", description="3개월 모멘텀 t-3~t-2 (직전 월 제외, 진단용)"),
    FactorSpec("MOM6_S", +1, "price", group="aux", description="6개월 모멘텀 t-6~t-2 (직전 월 제외, 진단용)"),
    FactorSpec("SIZE", -1, "price", description="ln(MC_{t-1})"),
    FactorSpec("BM", +1, "fundamental", _F, description="지배자본 / MC_{t-1}"),
    FactorSpec("EP", +1, "fundamental", _F, description="TTM 지배순이익 / MC_{t-1}"),
    FactorSpec("ROE", +1, "fundamental", _F, description="TTM 지배순이익 / 평균 지배자본"),
    FactorSpec("TURNOVER", -1, "turnover_max", ("daily",), description="Σ 거래량/상장주식수 (t-1월)"),
    FactorSpec("MAX", -1, "turnover_max", ("daily",), description="UpLHR - DownLHR (t-1월)"),
    # 부록 A2 'MAX 두 변수는 별도로 비교' 용 보조 팩터 (기본 실행에서는 제외, --factors 로 지정)
    FactorSpec("UP_LHR", -1, "turnover_max", ("daily",), group="aux", description="상한가 도달일/유효거래일 (t-1월)"),
    FactorSpec("DOWN_LHR", +1, "turnover_max", ("daily",), group="aux",
               description="하한가 도달일/유효거래일 (t-1월). 부호는 MAX=Up-Down 의 음(-) 가설에서 유도"),
    FactorSpec("BETA", +1, "beta", ("daily", "market_daily"), description="CAPM Beta (일별, t-1월 말까지)"),
    FactorSpec("BETA_DG", +1, "beta_dg", ("beta_monthly",),
               description="DataGuide 52주 로그베타 그대로 사용 (월말 m -> t=m+1). 본 연구 Beta 팩터(교수님 확인)"),
    # 2026-11-11 추가 (경영 팀 제안, 중간보고서에서는 Turnover 통제 시 비유의로 제외했던 팩터)
    FactorSpec("IVOL", -1, "ivol", ("ivol_monthly",),
               description="고유변동성: 월 m 일별 FF3 회귀 잔차 표준편차(거래량>0인 날만, 최소 15일, 미달 결측) -> t=m+1"),
    FactorSpec("IR_EXP", -1, "macro", ("macro",), group="macro", description="ΔCD91_{t-1} × β"),
    FactorSpec("FX_EXP", -1, "macro", ("macro",), group="macro", description="ΔlnFX_{t-1} × β"),
    FactorSpec("OIL_EXP", -1, "macro", ("macro",), group="macro", description="ΔlnWTI_{t-1} × β"),
    # 2단계: OpenDART 공시 (disclosure_scores.csv 가 있을 때만). 가설: 위험 높을수록 다음 달 수익률 낮음
    # DISC 는 데사 팀 척도(0 = 고위험, 5 = 위험 신호 없음)라 값이 클수록 안전 -> 가설 부호 +
    FactorSpec("DISC", +1, "disclosure", ("disclosure",), group="disclosure",
               description="공시 위험도 기대점수 Σk·P(k) 0~5 (0 = 고위험), 최근 12개월 최솟값, 공시 없음 5"),
    FactorSpec("DISC_EVENT", -1, "disclosure", ("disclosure",), group="disclosure",
               description="정형 위험 공시 이벤트 (최근 12개월 최댓값, Model B0)"),
    FactorSpec("DISC_RISK_DICT", -1, "disclosure", ("disclosure",), group="disclosure",
               description="사전 기반 공시 위험도 (Model B)"),
]:
    register(spec)

PRICE_FACTORS = ["REV", "MOM3", "MOM6", "MOM12_2", "MOM12_6", "SIZE"]

__all__ = ["BUILDERS", "REGISTRY", "ExternalData", "FactorSpec", "register", "register_builder",
           "registry_table", "resolve", "signs", "PRICE_FACTORS"]


# 1단계에서 확정(2026-11-12)한 정형 팩터 16개. main.py 기본 실행은 이 목록만 쓴다(모델 A).
# 공시 팩터(DISC 등)는 --add-factors 로 이름을 지정했을 때만 더한다(모델 A+X).
FROZEN_FACTORS = ("REV", "MOM3", "MOM6", "MOM12_2", "MOM12_6", "SIZE", "BM", "EP", "ROE",
                  "TURNOVER", "MAX", "BETA_DG", "IVOL", "IR_EXP", "FX_EXP", "OIL_EXP")
