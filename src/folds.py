"""시간순 검증 분할.

- 기본: 중간보고서의 3-Fold Expanding Window (학습 시작 2001-01)
- 1단계(학습기간 적합성): 공통 Validation 2018-01~2021-12 에서 학습창만 바꿔 비교
    1A 2001-01~2017-12 (전체), 1B 2015-07~2017-12 (가격제한폭 확대 이후),
    1C 2001-01~2015-06 (확대 이전만; '최근성' vs '표본 크기' 분리용 통제)
- 어떤 fold도 warmup(2000)을 학습에 쓰거나 test(2022~)를 건드리지 않는다.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from src.schema import TEST_START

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


def get_folds(experiment: str) -> list[Fold]:
    if experiment not in EXPERIMENTS:
        raise KeyError(f"알 수 없는 실험: {experiment}. 선택지: {list(EXPERIMENTS)}")
    return EXPERIMENTS[experiment]
