# 개편 버전 검토·검증 기록 (2026-11-30)

## 1. 무엇을 했나

- 기준: `fdi-team08-factor-pipeline_2026-11-23.zip`(공유용2\Claude outputs\후보선정_25개입력_2026-11-23). 원본 zip과 폴더는 바꾸지 않았다.
- 목표 구조: 첨부 저장소 `financial-intelligence-stock-prediction`의 `main.py` + `src/{data_loader,features,model,evaluation}.py`.
- 방법: 손으로 다시 쓰지 않고 스크립트로 기계적으로 옮겼다. 함수·클래스 본문은 원문 그대로이고, 바뀐 것은 다음뿐이다.
  - 파일 배치와 import 경로
  - 한 파일로 합치며 겹친 이름 6개 개명 (`build` 3개, `FILES` 3개)
  - 모듈별 CLI(`python -m src.ingest.*`)를 `python main.py --build-data`로 일원화
  - 데이터 사용 범위 제한 추가 (아래 3절)

## 2. 구조 대응

| 개편 파일 | 옛 11-23 파일 |
|---|---|
| `src/data_loader.py` | schema, config, data_loader, ExternalData, ingest/{standard, dataguide, dataguide_build, ivol_build, macro_csv}, synthetic |
| `src/features.py` | asof, factors/*, preprocess, pipeline(feature table), features, reports |
| `src/model.py` | folds, pipeline(Target·분할), model |
| `src/evaluation.py` | evaluation |

넣지 않은 것: 연구·보고용 분석 도구(interaction, final25, screening, procedures, explore, sensitivity,
noninferiority, compare, stage2_panel, analysis, audit, verify_ivol_timing, reconcile_ids), macro_fetch(API), experiments/.
이 도구들 전용 테스트 12개도 뺐다. 필요하면 11-23 zip에서 실행한다.

## 3. 데이터 사용 범위: 2021-12-31까지

- `DATA_END = "2021-12-31"`: DataGuide·IVOL 원본(엑셀)과 거시 CSV를 **읽은 직후 메모리에서** 이후 행을 버린다.
  원본 파일은 읽기만 하고 수정·재저장하지 않는다.
- 발표일이 2022년 이후인 재무값(실제 1,616행, 2021년 실적의 2022년 발표 등)은 표준 파일에 저장하지 않는다.
  11-23도 load_external의 Test 격리에서 같은 행을 버리므로 모델 입력은 같다.
- `TEST_LOCKED = True`: `load_data/load_external(include_test=True)`와 `main.py --final`을 거부한다.
- 교수님 CSV는 warmup·train 12개만 썼다. test_2022_2025 6개는 작업 환경으로 가져오지도 않았다.

## 4. 검증 결과

실행 설정: `python main.py --experiment wf_1B --models rank_average,ridge,gbrt,rf,mlp --representations raw,rank --target rank`
(학습 2015-07 ~ 예측 연도 직전 12월, 검증 2018·2019·2020·2021년 walk-forward). 기준 실행은 11-23 코드를 고치지 않고 원본 읽기 함수만 감싸 같은 2021-12-31 차단을 적용했다.

| 항목 | 결과 |
|---|---|
| 테스트 | 101개 통과(설계상 건너뜀 7개). 누수 검사(test_leakage), 데이터 사용 범위 검사(test_data_end) 포함 |
| 교수님 CSV 해시 | warmup·train 12개 OK, test 반입 0개 |
| 표준 파일 | daily·ivol_monthly·beta_monthly·macro_monthly 바이트 단위 동일, fundamentals는 3절 1,616행만 차이 |
| 모델 입력 외부자료(load_external) | 7개 항목 모두 동일 |
| feature table | 동일 (286,704행 × 55열, 팩터 16개) |
| 예측 | 316,593행 동일, 최대 절대 차이 1.1e-16 |
| summary.csv, monthly_ic.csv | 동일 |
| 사용 자료 최대 날짜 | 패널·feature 2021-12, 일별 2021-12-30, 재무 발표일 2021-12-15, 거시·IVOL·Beta 2021-12 |

48개월 합산 월별 Spearman IC (실제 자료, 개편 버전 = 기준 실행과 동일)

| 모델 | 평균 IC | t(NW) | 양(+)인 달 |
|---|---|---|---|
| RF Raw | 0.1195 | 7.01 | 81% |
| RF Rank | 0.1132 | 6.90 | 81% |
| GBRT Raw | 0.1107 | 6.60 | 77% |
| Ridge Raw | 0.1102 | 6.12 | 77% |
| Ridge Rank | 0.1061 | 6.72 | 81% |
| GBRT Rank | 0.1014 | 6.60 | 79% |
| MLP Rank (시드 5개 평균) | 0.1009 | 6.62 | 81% |
| MLP Raw (시드 5개 평균) | 0.0918 | 5.65 | 79% |
| Rank Average | 0.0601 | 4.40 | 81% |

## 5. 사용해도 되나

계산 결과는 11-23과 같아서, 2015-07~2021-12 구간의 모델 실행·검증용으로 그대로 써도 된다.
다만 첨부 저장소의 `.cursor/rules`(스켈레톤 단계 규칙)와는 다음이 다르다. 팀이 이 차이를 받아들일지 정해야 한다.

- 다른 모듈이 `src.data_loader`의 컬럼 상수·헬퍼를 import한다 (규칙: 문자열 직접 사용, 로더 의존 금지)
- dataclass 5개(PipelineConfig, ExternalData, FactorSpec, FeatureInfo, Fold)와 일부 try/except가 있다 (규칙: 클래스·예외 처리 도입 금지)
- GBRT·RF·MLP, Rank Target, walk-forward를 포함한다 (규칙: 중간평가 이후 요청 시에만). 11-23에서 이미 팀이 확정한 내용이다
- `tests/`, `docs/`가 있다. 첨부 저장소에도 tests/가 이미 있어 규칙 문서가 실제보다 오래됐다
- 파일 하나가 길다 (data_loader 약 1,300줄, features 약 940줄)
- 최종평가(`--final`)는 Test 잠금 때문에 이 버전에서는 실행되지 않는다
