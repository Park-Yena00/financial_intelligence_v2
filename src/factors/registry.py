"""팩터 레지스트리.

팩터 하나 = 이름, 가설 부호(부록 A1), 필요한 외부자료, 계산 builder.
새 팩터(예: 2단계 공시 위험도)는 builder를 만들고 ``register``만 하면 파이프라인에 들어간다.

builder 규약
------------
``builder(panel, external, config) -> pd.DataFrame``
- panel: load_data() 출력 (asset_id, date 정렬, 월 x 종목 전체 격자)
- 반환: panel과 같은 index, 컬럼은 builder가 담당하는 factor 이름들 (접두사 없이)
- 행 t의 값은 t-1월 말까지 관측 가능한 정보만으로 계산되어야 한다.
  (tests/test_leakage.py가 모든 등록 팩터에 대해 이를 검사한다)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

Builder = Callable[..., pd.DataFrame]


@dataclass(frozen=True)
class FactorSpec:
    name: str
    sign: int                      # 가설 부호: +1 양(+), -1 음(-)
    builder: str                   # BUILDERS 키. 같은 builder의 팩터는 한 번에 계산된다
    requires: tuple = ()           # 필요한 외부자료: fundamentals | daily | market_daily | macro
    group: str = "stock"           # stock | macro | disclosure | aux(기본 실행 제외)
    description: str = ""
    available_from: str | None = None   # 이 월 이전에는 원천이 없음(문서화용, 계산은 builder가 NaN 처리)


REGISTRY: dict[str, FactorSpec] = {}
BUILDERS: dict[str, Builder] = {}


def register_builder(name: str, func: Builder) -> None:
    BUILDERS[name] = func


def register(spec: FactorSpec) -> None:
    if spec.sign not in (1, -1):
        raise ValueError(f"{spec.name}: sign은 +1 또는 -1")
    REGISTRY[spec.name] = spec


def signs(names) -> dict[str, int]:
    return {n: REGISTRY[n].sign for n in names}


def resolve(names=None, available_sources=()) -> tuple[list[str], dict[str, str]]:
    """계산 가능한 팩터 목록과, 건너뛴 팩터 -> 사유를 반환한다."""
    # 기본 실행 = 확정 팩터(aux 제외). aux는 이름을 지정했을 때만 계산
    names = [n for n, s in REGISTRY.items() if s.group != "aux"] if names is None else list(names)
    unknown = [n for n in names if n not in REGISTRY]
    if unknown:
        raise KeyError(f"등록되지 않은 팩터: {unknown}. 등록 목록: {list(REGISTRY)}")
    ok, skipped = [], {}
    for n in names:
        missing = [r for r in REGISTRY[n].requires if r not in available_sources]
        if missing:
            skipped[n] = f"외부자료 없음: {', '.join(missing)}"
        else:
            ok.append(n)
    return ok, skipped


def registry_table() -> pd.DataFrame:
    return pd.DataFrame([
        {"factor": s.name, "sign": s.sign, "group": s.group, "builder": s.builder,
         "requires": ",".join(s.requires) or "-", "description": s.description}
        for s in REGISTRY.values()
    ])


@dataclass
class ExternalData:
    """표준 형식으로 변환된 외부자료 묶음. 없는 자료는 None."""
    fundamentals: pd.DataFrame | None = None
    daily: pd.DataFrame | None = None
    market_daily: pd.DataFrame | None = None
    macro: pd.DataFrame | None = None
    extra: dict = field(default_factory=dict)   # 공시 등 추후 원천

    def available(self) -> tuple[str, ...]:
        out = [k for k in ("fundamentals", "daily", "market_daily", "macro")
               if getattr(self, k) is not None]
        out += [k for k, v in self.extra.items() if v is not None and not k.startswith("_")]
        return tuple(out)
