# experiments/ — 참고 실험·점검 재현 스크립트 (2026-11-22)

결과로 주 설정을 바꾸지 않는 **참고·점검용** 스크립트입니다. 정식 분석 도구는 `src/`에 있습니다.

| 스크립트 | 내용 | 관련 문서 |
|---|---|---|
| `build_factor_panel.py` | 원본 → 정형 팩터 패널(16개, 2001~2021, Test 제외) 생성. `src.stage2_panel`·`src.interaction`·`src.sensitivity`의 입력 | 데사 팀 전달(11/17) |
| `leak_factors.py` | 팩터 16개 × 기준월 4개 미래 자료 교란 시험 | H1 미래정보누수 점검 |
| `leak_h1_perturb_future.py` | 2020-01 이후 수익률·팩터 교란 → 2018·2019 예측·조건부 IC·앙상블 불변 확인 | 〃 |
| `leak_h1_perturb_target.py` | 예측 연도 수익률만 교란 → 그해 예측 불변 확인 | 〃 |
| `exp_mom_skip_last_month.py` | 참고 실험 X-SKIP: MOM3·MOM6 직전 월 제외 버전 비교 | 참고실험_MOM3·MOM6직전월제외 |
| `diag_momentum_weakening.py` | 2015 전후 모멘텀 약화 원인 진단(분해·조건부) | 모멘텀약화_원인분석 |

경로는 환경변수로 지정합니다(기본값은 저장소 기준).

```bash
export FDI_DATA_RAW=data/raw                       # 교수님 CSV
export FDI_EXTERNAL=data/external/standard         # 표준 외부자료
export FDI_PANEL=outputs/panel/factor_panel_2001-2021.csv.gz
export FDI_H1_OUT=outputs/h1                       # src.interaction 결과 폴더 (X-SKIP 비교용)
export FDI_OUT=outputs/experiments
python experiments/build_factor_panel.py            # 먼저 패널 생성
```
