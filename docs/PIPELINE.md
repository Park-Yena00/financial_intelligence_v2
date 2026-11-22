# 팩터 데이터 파이프라인

원본 → 표준 형식 → as-of 결합 → base factor → Raw/Rank 표현 → fold별 학습 → 월별 IC

```
data/raw/ (교수님 CSV)          ─ load_data() ───────────────┐
data/external/raw/ (DataGuide)  ─ [파서: 원본 수령 후 작성] ─┐ │
ECOS / FRED (macro_fetch.py)    ────────────────────────────┤ │
                                 data/external/standard/*.csv │
                                    load_external() ─────────┤ │
                                                             ▼ ▼
                     build_feature_table(): 레지스트리의 builder 실행
                        x_<factor>   변환 전 값 (t-1월 말까지 정보)
                        f_raw_<f>    월별 winsorize
                        f_rank_<f>   월별 횡단면 rank [-0.5, 0.5]
                                    ▼
                     split_fold() → make_model() (fold Train에서만 결측대체·표준화 적합)
                                    ▼
                     calculate_monthly_ic() / summarize_ic() / compare_ic()
```

## 모듈

| 파일 | 역할 | 상태 |
|---|---|---|
| `src/schema.py` | 컬럼명, 외부자료 표준 형식 정의 | 완료 |
| `src/config.py` | 정책 값 (DRAFT 표시 = 사전 확정 필요) | 초안 |
| `src/factors/registry.py` | 팩터 등록·가설 부호·필요 자료 | 완료 |
| `src/factors/price.py` | REV, MOM3/6/12-2/12-6, SIZE | 완료 (실데이터 즉시 실행 가능) |
| `src/asof.py` | 공시일 기준 as-of 결합, 공시일 대체 규칙 | 완료 |
| `src/factors/fundamental.py` | BM, EP, ROE (TTM, 분기 평균자본) | 실데이터 검증 완료(2026-11-11) |
| `src/factors/daily.py` | TURNOVER, MAX, BETA | 로직 완료, 실데이터 검증 필요 |
| `src/factors/macro.py` | IR/FX/OIL 노출 (A2 식, 단일 회귀 β) | 실데이터 검증 완료(2026-11-10) |
| `src/preprocess.py` | 월별 winsorize/rank, 결측 플래그 | 완료 |
| `src/folds.py` | 3-Fold, 1단계 학습창(1A/1B/1C) | 완료 |
| `src/model.py` | Rank Average(부호 정렬), Ridge/GBRT/RF/MLP Pipeline | 완료 (하이퍼파라미터 초안) |
| `src/evaluation.py` | 월별 IC(사유 기록), 요약, Newey-West 비교 | 완료 |
| `src/reports.py` | 커버리지, 매핑, 가공본 대조 | 완료 |
| `src/ingest/standard.py` | 표준 파일 로드·검증·test 격리 | 완료 |
| `src/ingest/dataguide.py` | 값/날짜/단위/코드 정리, wide 시트 파서 | **원본 확인 후 마무리** |
| `src/ingest/macro_fetch.py` | ECOS/FRED 수집 | 완료 (ECOS 키·시리즈 코드 확인 필요) |
| `src/synthetic.py` | 합성 데이터 (테스트·데모) | 완료 |

## 실행 모드

| 모드 | 명령 | 설명 |
|---|---|---|
| Validation | `python main.py --experiment 3fold` | 기본. 3-Fold 월별 IC, 모델 vs Rank Average 비교(NW) |
| 1단계 학습창 | `--experiment window_1A / window_1B / window_1C` | 공통 Validation 2018~2021 |
| Target 비교 | `--target return` / `--target rank` | Rank Target = 같은 월 학습 표본 내 순위. 평가는 항상 실제 수익률 IC |
| 보조 팩터 | `--factors MAX,UP_LHR,DOWN_LHR,...` | 부록 A2 'MAX 두 변수 별도 비교'용 (기본 실행 제외) |
| 최종평가 | `--final --confirm-test-access --train-start 2001-01` | train 전체 학습 → 2022~2025 예측·IC. 두 플래그가 모두 있어야 test를 연다 |

## 외부자료 표준 형식 (`data/external/standard/`)

파일이 없으면 해당 팩터는 자동으로 건너뛴다 (`[features] 건너뜀 BM: 외부자료 없음: fundamentals`).

| 파일 | 필수 컬럼 | 비고 |
|---|---|---|
| `fundamentals.csv` | asset_id, fiscal_year, fiscal_quarter(1~4), period_end, item(`ni_parent`/`equity_parent`), value(**원**), available_at | 선택: is_cumulative, basis(consolidated/separate), source. available_at 비우면 대체 규칙 |
| `daily.csv` | date, asset_id, ret(소수), volume(주) | 선택: shares, upper_hit, lower_hit, raw_ret |
| `market_daily.csv` | date, mkt_ret(소수), rf_annual_pct(CD91 %) | |
| `macro_monthly.csv` | date(YYYY-MM), cd91(%), usdkrw, wti | 월말 값 |

## DataGuide 수집본으로 표준 파일 만들기 (2026-11 수집본 기준, 구현 완료)

```bash
# 공유용1, 공유용2 폴더(엑셀 원본)를 인자로 준다. 원본은 pickle 캐시(data/external/cache)로 한 번만 읽는다.
python -m src.ingest.dataguide_build <공유용1 경로> <공유용2 경로>
python main.py
```

| 원본 | 사용처 | 처리 |
|---|---|---|
| ClosingPrice, UpperLimit, LowerLimit | MAX, 일별 수익률 | 상한가 도달 = 종가 **==** 상한가 (재상장일처럼 상·하한가가 갱신 안 된 날 오판 방지), 상·하한가 0(거래정지) 제외 |
| CumulativeVolume, SharesOutstanding | TURNOVER | Σ 거래량/상장주식수 (일별), 유효 거래일 = 종가 있음 & 거래량>0 |
| CAPMBeta | BETA_DG | **본 연구의 Beta 팩터로 확정(2026-11-10)**. DataGuide 52주 로그베타를 가공 없이 그대로 사용, 월말 m 값 -> t=m+1. 교수님 확인: A2 정의와 세부 산식 차이는 매우 세밀한 수준이라 사용 무방. 부록 A2 BETA(직접 계산)는 KOSPI 일별 자료가 없어 자동 제외 |
| (ivol 폴더) DailyReturn, KospiReturn, smb, hml, cd(CD 91일물, 11/12 교체) | IVOL | **2026-11-11 추가.** 월 m 일별 FF3 회귀(종목 초과수익률 ~ 시장초과수익률·SMB·HML, OLS 상수항) 잔차 표본표준편차, 최소 15 거래일, % → 소수, Rf = (금리/100)/252, 월 m → t = m+1. **확정 규칙(2026-11-12, 경영 팀 합의): 그 종목의 거래량 0인 날(수정수익률이 0%로 채워짐)은 회귀에서 제외, 제외 후 15일 미만이면 결측** — Beta·MAX·Turnover의 '유효 거래일' 원칙과 같음. `src.ingest.ivol_build` → `ivol_monthly.csv`. 가설 부호 − |
| NI + AvailableAtN | EP, ROE | 분기 단독(천원 -> 원). 값·발표일이 바뀌는 지점으로 회계기간을 나눠 3·6·9월 결산 기업도 처리. TTM = 연속 4분기 합 |
| EquityAll + AvailableAtE | BM, ROE | **2026-11-11부터.** 자본총계(지배) 주재무제표(M000903003, 연결 있으면 연결·없으면 별도) **분기 말 잔액**. 분기마다 실적보고서 발표일 기준으로 결합. BM = 공개된 최신 분기 자본, ROE 분모 = (자본_q + 자본_(q−4))/2 (중간보고서 정의). 결산월은 분기별 '기간 말 → 발표일' 간격(사업보고서 90일 vs 분기 45일)으로 추정 |
| Equity + AvailableAtE | (예비) | 11/10까지 쓰던 연결 기준 결산 자본(6000903003). EquityAll이 없을 때만 사용. 연결재무제표가 없는 기업이 비어 BM 69%·ROE 62% |
| MarketCap | 대조용 | 교수님 시가총액과 대조 (target·SIZE는 교수님 자료 사용) |

DataGuide 월별 출력은 '달력기준'이라 그 달이 속한 회계기간 값을 **발표 전부터** 보여 준다. 반드시 AvailableAt 발표일로 as-of 결합한다(파이프라인이 처리).

## 자료 도착 후 할 일 (체크리스트)

1. 원본을 `data/external/raw/`에 그대로 두고 해시 기록. 경영학우 명세표(`docs/DATA_SPEC_TEMPLATE.csv` 양식) 수령
2. `src/ingest/dataguide.py`의 `read_dataguide_wide()`가 실제 파일 헤더와 맞는지 확인, `to_fundamentals_standard()`·`to_daily_standard()` 작성
3. `save_standard()`로 표준 파일 저장 → `python main.py` 한 번 실행
4. 결과 폴더의 `coverage_by_year.csv`로 팩터별 확보율 확인 (특히 2000~2014 재무, 공시일 대체 비율)
5. `src/reports.reconcile()`로 경영학우 가공본과 대조, 불일치는 단위·시점·기준 중 원인 분류
6. 실제 파일 일부 손검산 테스트를 `tests/`에 추가

## 사전 확정 기록 (Validation 결과 확인 전에 채우고 이후 변경 금지)

| 항목 | 초안 | 확정 값 | 확정일 |
|---|---|---|---|
| winsorize 분위 | 1% / 99% | 월별 1% / 99% (Raw 입력만) | 2026-11-12 |
| Rank 범위·결측 | [-0.5, 0.5], 결측 0 | 같음 | 2026-11-12 |
| Raw 결측 대체 | fold Train 중앙값 | 같음 (Ridge·MLP는 fold Train 기준 표준화) | 2026-11-12 |
| 결측 지시변수 | 미사용 | 같음 | 2026-11-12 |
| 공시일 대체 지연 | 분기 45일 / 연간 90일 | 같음 | 2026-11-12 |
| 재무값 최대 경과 | 18개월 | 같음 | 2026-11-12 |
| 자본 ≤ 0 | NaN | 같음 | 2026-11-12 |
| 연결/별도 | 연결 우선 | **주재무제표**(DataGuide 주재무제표 기준 NI·EquityAll, 11/11 재추출) | 2026-11-12 |
| Beta 추정창 | 12개월, 최소 120일 | **해당 없음: DataGuide 52주 로그베타(BETA_DG)를 그대로 사용**(교수님 확인). 직접 계산 BETA는 실행하지 않음 | 2026-11-12 |
| 거시 민감도 추정창 | 60개월, 최소 36개월 | 같음 (단일 회귀) | 2026-11-12 |
| MAX 근사 허용오차 | 0.5%p | 해당 없음: DataGuide 상하한가 가격으로 판정(근사 미사용) | 2026-11-12 |
| Turnover·MAX 최소 거래일 | 10일 | 같음 | 2026-11-12 |
| IC 최소 종목 수 | 30 | 같음 | 2026-11-12 |
| Rank Average 결측 | 중립값 0으로 채워 평균 | 같음 | 2026-11-12 |
| Beta·거시 β의 Validation 중 월별 갱신 | 허용(직전 월까지 자료로 매월 재추정) | 같음 (BETA_DG는 DataGuide 월말 값) | 2026-11-12 |
| 하이퍼파라미터·탐색 규칙 | model.DEFAULT_PARAMS | **DEFAULT_PARAMS, 탐색 없음**(한계로 기록). Ridge α=1 / GBRT 트리 200·학습률 0.05·깊이 3 / RF 300·깊이 6·잎 200 / MLP (32,16)·α 1e-3·반복 200 | 2026-11-12 |
| **학습 Target** | Rank / Return 비교 | **Rank Target.** 중간보고서 규칙(같은 Ridge, Target만 변경, IC 비교). 16개 팩터: Rank 입력 0.0912 vs Return 0.0821, Raw 입력 0.0927 vs 0.0484. Return Target 참고 실행은 이후 하지 않음 | 2026-11-12 |
| **입력 표현** | Raw / Rank | **판정·모델 비교는 Rank 표현.** Ridge Raw는 참고(3-Fold·walk-forward). 근거: `팀08_1단계_Target·입력표현_채택판단_2026-11-12.md` | 2026-11-12 |
| **MLP 시드** | 시드 0 하나 | **시드 0~4(5개)로 각각 학습, 예측 평균 후 IC**(`model.MLP_SEEDS`). 1A·1B·1C·모든 Fold·연도에 같은 시드. 시드별 IC는 참고 키 `mlp#s<k>`로 저장 | 2026-11-12 |
| **GBRT 조기 종료** | sklearn 기본('auto': 학습 자료 1만 행 초과 시 10% 무작위 분할로 조기 종료) | **끔(early_stopping=False), 트리 200개 고정.** 시드에 따라 트리 수가 달라지고(1B 33~102개) 중간보고서의 "무작위 검증이나 Early Stopping으로 시간순 검증 원칙을 위반하지 않는다"에 어긋나므로. 난수를 쓰지 않아 시드 무관(random_state=0 기록) | 2026-11-12 |
| **RF 시드** (참고 모델) | 0 | 0 고정 | 2026-11-12 |
| IVOL 추정 표본 | 월 m의 일별 자료 중 그 종목의 거래량 > 0인 날만. 요인 자료·다른 날은 그대로 | 같음 | 2026-11-12 (경영 팀 합의) |
| IVOL 최소 관측일 | 15일, 미달 시 결측(거래정지가 길었던 종목·월) | 같음 | 2026-11-12 (경영 팀 합의) |
| IVOL 가설 부호 | 음(−) | 같음 | 2026-11-12 |
| IVOL 무위험수익률 | CD 91일물 유통수익률(일별, 연 %), DataGuide E11.02.003.005, 파일 `cd.xlsx`. Rf,d = (금리/100)/252. 아이템명에 'CD'가 없으면 빌드 중단 | 같음 | 2026-11-12 (CP에서 교체) |
| 1단계 재시작 팩터 집합 | 16개: REV, MOM3, MOM6, MOM12-2, MOM12-6, SIZE, B/M, E/P, ROE, TURNOVER, MAX, BETA_DG, IVOL, IR·FX·OIL_EXP (보조 UP/DOWN_LHR, MOM3_S·MOM6_S 제외) | 같음 | 2026-11-12 |

### 1단계 판정 규칙 (2026-11-10 기록, 2026-11-12 재설계 반영)

| 항목 | 규칙 | 상태 |
|---|---|---|
| Rank Average 하한선 | 3-Fold(2010~2021, 144개월) 통합 월평균 IC. 이 값 이하인 모델은 배제(점추정 기준) | 적용 |
| Ridge 선형 기준선 | 같은 Ridge·같은 Target(Rank Target, 아래 ④와 일치)에서 Raw/Rank 표현을 바꿔 비교. **11/12 변경: 판정·모델 비교의 기준선은 Ridge Rank, Ridge Raw는 참고**(아래 관문 조건). Return Target 참고 실행은 하지 않음(Target 채택 완료) | 변경(11/12) |
| Rank 표현이 기준선에서 지면 | ~~이후 단계 중단, 진행 사항 보고 후 팀 결정~~ **11/12 변경: Rank 표현이 유의하게(단측 NW t ≤ −1.645) 질 때만 중단, 보고 후 팀 결정.** 그 외에는 Ridge Rank를 기준선으로, Ridge Raw를 참고로 보고 | 변경(11/12) |
| ① 허용 하락폭 δ | **0.015 IC로 확정(2026-11-11, 0.02에서 변경).** 사유: 0.02는 GBRT의 선형 기준선 대비 개선폭(0.0151)보다 커 경제적으로 넓음. 0.015는 그 개선폭과 같은 크기이고, 두 방식이 같을 때의 하한(약 −1.645×0.009=−0.0148)을 통과할 수 있는 최소값. 0.01은 같은 성능도 통과 불가(사실상 우월성 검정). 단일 Fold 결과 확인 후 변경했으나 결론(일부 통과: Ridge·GBRT)은 변경 전후 같음. walk-forward 전 확정, 이후 변경 금지. 0.02·0.01은 민감도로 보고 | 확정 |
| ② 신뢰구간 | d_t = IC_1B,t − IC_1A,t, Newey-West lag 3, 단측 95% 하한 = 평균 − 1.645×SE. 하한 > −δ 이면 비열등. 하한 > 0 이면 우월(참고) | 확정 |
| ③ 결측 월 | IC 미정의 월은 두 창 공통 월에서 제외 | 확정 |
| ④ 대표 모델·조건 | Ridge·GBRT·MLP, Rank 표현·Rank Target 고정, 하이퍼파라미터 DEFAULT_PARAMS. **11/12 추가: MLP는 시드 0~4 예측 평균(`mlp|rank|rank`), GBRT는 조기 종료 없이 트리 200개.** 판정 키: `ridge|rank|rank`, `gbrt|rank|rank`, `mlp|rank|rank` (`src.noninferiority.JUDGE_MODELS`) | 확정(11/12) |
| ⑤ 판정 | 전부 통과 → 2015-07 확정 / 일부 통과 → 통과 모델군만 적용, 나머지는 1A 병행 보고 / 전부 실패 → 1A 유지, 2단계 재검토 (`src.noninferiority.conclusion`) | 확정 |
| 범위 | **11/12 변경: 본 판정은 walk-forward**(`wf_1A`·`wf_1B`·`wf_1C`). 2018·2019·2020·2021년을 매년 다시 학습해 예측하고 48개월 월별 IC로 판정. 1A·1B는 예측 연도 직전 12월까지 확장, 1C는 2001-01~2015-06 고정(통제, 참고). 단일 Fold(`window_*`)는 판정에서 제외(walk-forward 2018년과 같은 학습창) | 확정(11/12) |
| walk-forward 참고 실행 | 선형 기준선이 Ridge Rank로 정해졌지만 Raw와 차이가 0.0003(t 0.10)으로 사실상 동점이므로, walk-forward에서 **Ridge Raw(Rank Target)도 1A·1B·1C로 함께 실행해 참고 보고**한다. 판정은 ④의 대표 모델(Ridge Rank·GBRT·MLP)로만 한다 (2026-11-11 추가). 11/12: Raw가 IVOL 꼬리 정보를 쓰는 선형 모델이라, 입력 표현에 따라 학습기간 결론이 달라지는지 확인하는 역할 | 확정 |

#### 1단계 실행 순서 (2026-11-12 재설계, 근거 `팀08_1단계_재설계안_2026-11-12.md`)

| 단계 | 내용 | 명령 (요지) |
|---|---|---|
| S0 | 사전 확정 기록 완료 (위 표) | — |
| S1 | 코드 준비: walk-forward 실험, MLP 시드 평균, 판정·관문 함수, 테스트 | `python -m unittest` |
| S2 | 새 환경·입력 해시 대조, Test CSV 미복사 | — |
| S3 | 데이터 점검 3회: 테스트·빌드(DataGuide·거시·IVOL)·식별자 대조·감사 / 16개 팩터 확보율 / 재빌드 동일성·반복 실행 | `python -m src.ingest.dataguide_build …`, `macro_csv`, `ivol_build <ivol> --volume <공유용1>`, `python -m src.audit --ivol-dir <ivol>` |
| S4 | 3-Fold 모델 확인 (Rank Target): 하한선, Ridge Rank·Raw, GBRT, RF(참고), MLP(시드 5개) → Step 5 관문 | `python main.py --experiment 3fold --models rank_average,ridge,gbrt,rf,mlp --representations rank --target rank` + `--models ridge --representations raw --target rank`, `python -m src.noninferiority --gate <3fold 폴더>` |
| S5 | walk-forward 1A·1B·1C: 판정 Ridge Rank·GBRT·MLP, 참고 Ridge Raw | `python main.py --experiment wf_1A --models ridge,gbrt,mlp --representations rank --target rank` (1B·1C 같음) + `--models ridge --representations raw` |
| S6 | 비열등성 판정 (δ 0.015, 민감도 0.02·0.01), 연도별 d_t, 1C − 1A 참고 | `python -m src.noninferiority --a <wf_1A> --b <wf_1B> --by-year` |
| S7 | 보고·점검 피드백·비정형 팀 인계 | — |

제외한 것: 파서 수정 단계, 규칙 재정리 단계, 단일 Fold 1A·1B·1C, Return Target 참고 실행, 3fold_from_2015_07.

**Step 5 결과와 팀 결정 (2026-11-10):** Rank Target에서 Ridge Raw 0.0846 > Rank 0.0830(차이 −0.0016, NW t −0.51, 유의하지 않음). 사전 규칙대로 **선형 기준선 = Ridge Raw(Rank Target)**. ④(Ridge·GBRT·MLP, Rank 표현·Rank Target)는 학습 기간 비교 조건이므로 유지. Ridge Raw로도 1A·1B를 참고 실행한다.

**Step 5 재실행 (2026-11-11, EquityAll 반영, 새 환경):** Rank Target에서 Ridge Rank 0.0852 > Raw 0.0849(차이 +0.0003, NW t 0.10, Rank 우세 1/3 Fold). 사전 규칙상 Rank가 더 높으므로 **선형 기준선 = Ridge Rank**로 확정하고 다음 단계 진행. 차이는 유의하지 않아 사실상 동점이며, 11/10의 Raw 기준선 결정은 이 결과로 대체된다.

**Step 5 재실행 (2026-11-12, 16개 팩터·IVOL CD 기준):** Rank Target에서 Ridge Raw 0.0927 > Rank 0.0912(차이 −0.0016, NW t −0.60, 월 중앙값 +0.0030, Rank 우세 53% 월·1/3 Fold). 원인은 IVOL 추가뿐이다(IVOL의 꼬리 집중·시기별 퍼짐을 Raw가 반영, 15개 팩터는 11/11과 동일). **팀 결정(11/12):**
- 학습 Target = **Rank Target**: 중간보고서 규칙(같은 Ridge, Target만 변경, IC 비교)대로 판단. Rank 표현 0.0912 vs Return 0.0821(t 1.36), Raw 표현 0.0927 vs 0.0484(t 4.22)
- 입력 표현 = **Rank 유지(④)**: 중간보고서는 입력 변환 효과를 '별도 기록' 대상으로 둠. 차이가 유의하지 않고 2020-04 한 달을 빼면 −0.0009, 극단값에 강함, 학습 통계 불필요, 비교 조건 통일. Ridge Raw는 walk-forward 참고 실행
- 선형 기준선 = Ridge Rank(판정·모델 비교), Ridge Raw 참고
- **Step 5 중단 조건 변경:** "Rank 표현이 지면 중단" → "Rank 표현이 유의하게 지면(단측 NW t ≤ −1.645) 중단". 11/12 결과를 본 뒤 정한 규칙임을 기록한다
- 근거 문서: `팀08_1단계_Target·입력표현_채택판단_2026-11-12.md`

**1단계 재설계 실행 결과 (2026-11-12, S2~S6, 커밋 6458276, 새 환경):** 점검 통과(테스트 100, 누수 16팩터, 손계산 640/640, 재빌드·반복 동일). 3-Fold: RA 0.0794, Ridge Rank 0.0912 / Raw 0.0927(관문 t −0.60 → 진행), GBRT 0.1029, RF 0.0970, MLP(5시드) 0.0964. **walk-forward 1B − 1A: Ridge +0.0116(하한 −0.0020), GBRT −0.0015(−0.0135), MLP +0.0005(−0.0120) → δ 0.015 전부 통과 → 규칙 ⑤에 따라 학습 시작 2015-07 확정.** δ 0.02 같음, 0.01이면 Ridge만. 우월 없음. 1C − 1A 세 모델 모두 유의하게 음. 주의: MLP 단일 시드는 5개 모두 1B가 낮고 4개가 0.015 실패(시드 평균 효과가 1B에서 큼) → 최종 모델도 시드 5개 평균 필수. GBRT 하한 경계(여유 0.0015). 근거 `팀08_1단계_재설계실행보고_S2-S6_2026-11-12.md`

**1단계 확정 이후 동결 설정 (2026-11-12, S7):** 학습 2015-07 ~ 예측 직전 월(최종 Test는 `--train-start 2015-07`), 16개 팩터, Rank Target·Rank 입력, GBRT 트리 200개(조기 종료 없음), MLP 시드 0~4 예측 평균, RF 시드 0, 하이퍼파라미터 기본값. ~~최종 모델 선택은 3-Fold 통합 IC 최댓값(현재 GBRT 0.1029), 2단계 후 최종 Test 전에 다시 확인.~~ → 2026-11-15 변경(아래 '최종 모델 선택 규칙'). 2단계(A vs A+공시)는 같은 기간·종목·walk-forward로 비교. 남은 일: Robustness Check(Validation 24·36·48·60개월). 전체 목록 `팀08_1단계_최종정리_인계_2026-11-12.md`

**최종 모델 선택 규칙 (2026-11-15 결정, 2단계 결과를 보기 전에 기록):**
- **변경 사유:** 11/10 규칙("3-Fold 144개월 통합 IC 최댓값")은 2001년부터 학습하는 전제였다. 학습 시작을 2015-07로 확정한 뒤에는 실제 사용 조건과 선택 근거가 맞지 않는다. 2015-07 학습 3-Fold는 Fold 3만 가능하다.
- **지금은 하나로 고르지 않는다.** Ridge(Rank)·GBRT(트리 200개)·MLP(시드 0~4 예측 평균) 세 모델을 모두 2단계(정량 A vs 정량+공시 A+X) 비교에 가져간다. Ridge Raw·RF는 참고이며 선택 대상이 아니다.
- **최종 선택 (최종 Test 전 한 번만 적용):** 학습 2015-07 시작 walk-forward(2018~2021, 48개월) 월평균 IC가 가장 높은 모델을 고른다. 그 모델과 더 단순한 모델의 월별 IC 차이가 유의하지 않으면(NW lag 3, |t| < 1.645) 더 단순한 모델을 고른다. 단순성 순서는 Ridge → GBRT → MLP이다.
- 최종 모델의 팩터 집합(공시 팩터 포함 여부)은 2단계 판정 규칙(데사 팀원과 협의 중, 보류)에 따른다.
- **기록:** 이 규칙은 1단계 walk-forward 1B 평균(Ridge 0.1061, GBRT 0.1014, MLP 0.1009)을 본 뒤 정했다. 2단계 결과에 대해서만 사전 규칙이다.
- **2026-11-22 추가 (앙상블 후보, 앙상블 결과를 보기 전에 기록):** 후보에 앙상블 4개를 더한다. 앙상블 = 같은 행(종목·월)에서 구성 모델 예측값을 월별 순위(−0.5~0.5)로 바꾼 뒤 단순 평균. 구성 모델은 위 동결 설정 그대로(재학습·가중치 탐색 없음). 후보: Ridge+GBRT, Ridge+MLP, GBRT+MLP, Ridge+GBRT+MLP. **단순성 순서: Ridge → GBRT → MLP → Ridge+GBRT → Ridge+MLP → GBRT+MLP → Ridge+GBRT+MLP.** 선택 방식(IC 최댓값, 더 단순한 후보와 |t| < 1.645면 단순한 후보)은 같다. 이 결정은 단일 모델 결과(1단계·H1)를 본 뒤, 앙상블 결과는 보기 전에 했다.
- **함께 실행하는 탐색적 비교 (2026-11-22, 후보 아님):** 팩터 집합 A(16개) 외에 A+사전 10쌍 항 전부(26개), A+16개 팩터의 모든 두 팩터 곱 120개(136개)를 같은 모델·앙상블로 돌린다. 위약 대조: A+난수 10개(시드 3개), A+난수 120개(시드 1개). 팩터 집합은 16개로 동결돼 있으므로 이 결과로 바꾸지 않는다.
- **결과 (2026-11-22):** 팩터 A에서 V48 Ridge 0.1061 / GBRT 0.1014 / MLP 0.1009 / Ridge+GBRT 0.1092 / Ridge+MLP 0.1079 / GBRT+MLP 0.1064 / Ridge+GBRT+MLP 0.1099. 최고 IC 후보(Ridge+GBRT+MLP)와 Ridge 차이 +0.0038(t 1.45) → 규칙 적용 시 Ridge(참고, 최종 적용은 2단계 후). 상호작용 10쌍 동시 투입은 모든 후보에서 변화 없음, 120쌍 투입은 GBRT 불변·Ridge −0.008·MLP −0.044. MLP 위약: 난수 1개 +0.005, 10개 −0.005 → 입력 구성 변화에 ±0.005 흔들림. 근거 `팀08_H1추가_상호작용전체투입·앙상블_결과보고_2026-11-22.md`

**Validation 길이별 강건성 해석 규칙 (2026-11-15, 실행 전 기록):**
- 조건: valid_end 2021-12, Validation 24(2020~21)·36(2019~21)·48(2018~21, 본 판정)·60(2017~21)개월.
  - 24·36개월은 기존 walk-forward 결과의 부분 구간으로 계산한다.
  - 60개월은 2017년 walk-forward(1A 2001-01~2016-12, 1B 2015-07~2016-12, 1C 2001-01~2015-06)를 추가 실행한다.
- 모델: Ridge(Rank)·GBRT·MLP(시드 0~4), 참고 Ridge Raw. 판정 규칙(δ 0.015, NW lag 3, 단측 95%)을 조건마다 그대로 적용해 표로 보고한다.
- **본 판정은 V48 그대로이며, 이 결과로 바꾸지 않는다**(중간보고서: Robustness Check로 재최적화하지 않음).
  - 조건들은 서로 겹쳐 독립 검증이 아니다.
  - 짧은 구간은 월 수가 적어 표준오차가 크므로, 평균 차이의 방향·크기를 함께 본다.
  - V60의 2017년은 1B 학습 자료가 18개월이라 1B에 불리한 조건이다.
- **MLP 시드 묶음 강건성:** 시드 5~9로 두 번째 5개 평균 MLP를 만들어 V48 1B − 1A 판정을 반복한다. 참고로만 보고하고, 본 판정(시드 0~4)은 바꾸지 않는다.

**강건성 결과 (2026-11-15, 커밋 650309d, 근거 `팀08_3번보완_강건성검증_결과_2026-11-15.md`):** 1B − 1A 단측 하한 (Ridge / GBRT / MLP):
- V24: −0.0031 / −0.0214 / −0.0099 → 일부 통과(Ridge·MLP)
- V36: −0.0089 / −0.0204 / −0.0155 → 일부 통과(Ridge)
- V48: −0.0020 / −0.0135 / −0.0120 → 전부 통과(본 판정)
- V60: −0.0214 / −0.0303 / −0.0304 → 전부 실패. 2017년 1B는 18개월 학습으로 IC 약 0.008, 하한선 0.049 미만

사전 규칙대로 본 판정(2015-07 확정)은 유지한다. 해석:
- 비열등성은 학습 자료가 약 30개월 이상일 때, 특히 선형 모델에서 견고하다. GBRT는 구간에 민감하다.
- 1C − 1A는 모든 조건에서 음수다.
- MLP 시드 5~9 평균은 하한 −0.0102, 10개 평균은 −0.0095로 통과했다(시드 묶음에 견고). 단일 시드는 불안정하다.

**Step 7 잠정 보류(이번 실험은 아래 값 그대로 진행):** 하이퍼파라미터 = DEFAULT_PARAMS(탐색 없음), 거시 β 60개월·최소 36개월·Validation 중 월별 재추정, ΔCD=0 월의 IR_EXP 그대로, 자본 재추출 전 BM·ROE 커버리지, Rank Target 채택 근거 기록(예비 실행에서 전 모델 우세 확인 후 채택). Step 8 '최고 모델' = 3-Fold 144개월 통합 월평균 IC 최댓값(Rank Average 이하 모델 배제).

## 파서 작성 시 규칙 (표준 형식으로 바꿀 때 반드시 지킬 것)

- 금액은 **원** 단위 (천원·백만원이면 `scale_unit`). 자본 중앙값이 1억 미만이면 경고가 뜬다.
- 수익률은 **소수** (5% = 0.05). |수익률|>1 비율이 0.1%를 넘으면 오류로 멈춘다. `rf_annual_pct`는 % (3.5).
- `fiscal_quarter=4`는 **연간(사업보고서) 값**이며 flow 항목이면 `is_cumulative=True`.
  단독분기로 줄 때는 1~3분기가 모두 있어야 누적·TTM 계산이 된다(빠지면 경고).
- bool 컬럼(`is_cumulative`, `upper_hit`, `lower_hit`)은 TRUE/FALSE·1/0 모두 가능. 비어 있으면 각각 True / False로 본다.
- 2011년 이전(K-GAAP) 개별재무제표는 '지배주주' 구분이 없다 → `ni_parent`에는 당기순이익, `equity_parent`에는 자본총계를 넣고 `basis=separate`.
- `available_at`은 그 값이 **처음 공개된 날**. DataGuide 공시일(잠정, FP50000500)을 쓰면, 잠정치와 확정치가 다를 때 값에는 확정치가 들어갈 수 있음을 한계로 기록.

## 점검·분석 도구 (2026-11-09 추가)

| 명령 | 내용 |
|---|---|
| `python -m src.audit` | test 격리, 실데이터 누수 검사(여러 기준월), 독립 손계산 대조(가격·Turnover·MAX·BETA_DG·EP·BM·ROE), 커버리지 |
| `python -m src.compare runs <결과A> <결과B>` | 두 실행의 같은 모델 월별 IC 차이(같은 월, Newey-West) — 1단계 1A/1B/1C 비교 |
| `python -m src.compare regime --split 2015-06` | 팩터별 IC를 가격제한폭 확대 전후로 비교 |
| `src.analysis.fama_macbeth(feat, factors, interactions)` | 사용하지 않음: 팀 논의 없이 추가된 4단계 분석 후보. 4단계 방법은 팀에서 결정 |
| `data/external/standard/disclosure_scores.csv` | 2단계 공시 점수 -> DISC / DISC_EVENT / DISC_RISK_DICT 자동 계산 (아래 '2단계 공시 팩터' 참고) |

검토 항목 전체와 결과: `docs/REVIEW_CHECKLIST.md`, 팀 논의 사항: `docs/TEAM_DISCUSSION.md`

### 2단계 공시 팩터 (2026-11-16, 데사 팀 결정 반영)

데사(비정형) 팀이 정한 방법과 척도를 그대로 따른다. 정량 쪽이 바꾸지 않는다.

| 항목 | 내용 | 결정 주체 |
|---|---|---|
| 방법 | 인간 라벨(평가자 2명) + 문자 n-gram(2,5) TF-IDF + 다중분류 로지스틱 회귀, 능동학습으로 추가 라벨. LLM은 수집 품질검사 보조만(위험도 판정·정답 생성 금지) | 데사 팀 확정 |
| 척도 | **0 = 높은 위험, 5 = 뚜렷한 위험 신호 없음** (값이 클수록 안전) | 데사 팀 확정 |
| 점수 값 | 기대점수 Σ k·P(k), 0~5 연속값 | 데사 팀 확정 |
| 0벡터 등 유효 추정 불가 | NaN (위험도 0점과 구분) | 데사 팀 확정 |
| 팩터 이름 / score_name | `DISC` / `disc` | 데사 팀 자료 명칭 |
| 가설 부호 | **양(+)**: 점수가 높을수록(안전할수록) 다음 달 수익률이 높다 (= 위험이 높을수록 낮다) | 척도에서 도출 |
| 기업-월 집계 | 최근 12개월 안 사용 가능 공시 중 **최솟값**(가장 위험한 값), 공시가 없으면 **5**, 창 안 값이 모두 NaN이면 NaN | DRAFT: 척도 방향에 맞춘 구현, 데사 팀 확인 대기 |
| 삭제 | `DISC_RISK_LLM`(LLM 0~4 직접 채점) — 데사 팀 결정과 충돌 | 2026-11-16 |
| 유지(참고) | `DISC_EVENT`, `DISC_RISK_DICT`: 클수록 위험, 최댓값·공시 없음 0, 부호 −. 사용 여부는 데사 팀 결정 | — |

구현: `src/factors/disclosure.py`의 `DISCLOSURE_SPECS`(점수별 집계·채움값), 등록 `src/factors/__init__.py`, 테스트 `tests/test_review_fixes.py::test_disc_scale_low_is_risky`.

**2단계 실행 방법 (2026-11-17)**
- 기본 실행 팩터 = 1단계 확정 16개(`src.factors.FROZEN_FACTORS`). 공시 팩터는 `--add-factors DISC`로만 더한다.
  - 모델 A: `python main.py --experiment wf_1B --models ridge,gbrt,mlp --representations rank --target rank`
  - 모델 A+DISC: 위 명령 + `--add-factors DISC` (점수 파일 `data/external/standard/disclosure_scores.csv`)
  - 비교(참고): `python -m src.compare runs <A 폴더> <A+DISC 폴더>` → mean_diff = A − (A+DISC)
- 원본 자료 없이 팩터 패널로 실행: `python -m src.stage2_panel --panel factor_panel_2001-2021.csv.gz --scores disclosure_scores.csv`
  - 1단계 1B 결과를 정확히 재현함(Ridge 0.1061, GBRT 0.1014, MLP 0.1009, 2026-11-17 확인)
  - 점수 파일에 `model_year`가 있으면 예측 연도 Y에 model_year == Y−1 점수만 사용(협의안 A-9). 없으면 경고
- 2단계 판정 규칙(단측 검정·Holm·결론 규칙)은 데사 팀 협의 후 기록. 현재 t값은 참고용.

### IVOL 시점 검증 (2026-11-21, 교수님 피드백 반영)

교수님 확정 범위: '코드에서 확인해야 할 부분' ① 월별로 나눠서 회귀 ② 계산 결과를 다음 달로 이동, 두 가지만 검증.
`python -m src.verify_ivol_timing <ivol 폴더> --volume <공유용1> --raw-dir <교수님 CSV> --external-dir <표준 폴더>` (Test 미개봉, 계산월 ~2021-11)

| 검증 | 방법 | 결과 |
|---|---|---|
| ①a | 월 m 일별 자료만으로 독립 재계산(날짜 문자열로 달 선택, 정규방정식) vs 표준 파일 | 191,665개 종목·월(2000-01~2021-11) 전부 일치 (최대 차이 8.9×10⁻¹⁶) |
| ①b | 2015-06·2015-07·2008-10·2020-03: 앞·뒤 달 일별 자료(주식·KOSPI·SMB·HML·CD)를 임의 값으로 바꿔도 월 m IVOL 불변 | 3,001건 전부 동일 (앞·뒤 달 IVOL은 100% 바뀜 → 교란 유효) |
| ② | 행 t(예측 월)의 IVOL = 월 t−1 값 | 286,704행 전부 일치. 2015-07 행 717종목은 모두 2015-06 값 |

코드 위치: ① `src/ingest/ivol_build.monthly_ivol`의 `for m in months.unique(): sel = months == m` ② `src/factors/daily._attach_next_month` (`t_no = m_no + 1`).

### H1 정형 팩터 상관·기여도·상호작용 분석 규칙 (2026-11-22 사전 기록, 결과 보기 전)

근거: `팀08_H1_정형팩터상호작용_실행계획_2026-11-22.md` + 11/12 설계안. 결정(11/22): 10쌍 모두 판정, M1+M2(+M3 참고), V60·2017 참고, 범위 = 11/12 설계안 전체(R1~R6). 공시 팩터는 넣지 않는다.

| 항목 | 규칙 |
|---|---|
| 고정 조건 | 1단계 동결 설정(16개 팩터, Rank 입력·Rank Target, Ridge α1, GBRT 200·깊이3, MLP (32,16) 시드 0~4 평균), 학습 2015-07 ~ 예측 직전 12월, 매년 재학습. Test 미사용 |
| 학습 단위 | walk-forward 2017·2018·2019·2020·2021 (2017은 학습 18개월, 참고용) |
| Validation 경우 | **판정 V48**(2018~2021). 강건성 V24(2020~21)·V36(2019~21)·연도별 WF2018~2021. 참고 V60(2017~21)·WF2017. 경우들은 겹치므로 독립 검정으로 세지 않음 |
| R1 모델 성능 | 경우별 Rank Average·Ridge·GBRT·MLP 월평균 IC, 하한선 대비. 기술 요약 |
| R2 상관 구조 | 매달 16개 팩터 순위의 횡단면 Spearman 상관 → 경우별 월평균(학습 구간·평가 구간). \|상관\| ≥ 0.5 쌍 표시 |
| R3 단일 팩터 | 경우별 가설 부호 IC, NW t, IC>0 비율. **안정적 = V24·V36·V48 모두 같은 부호 + 연도별 4개 중 3개 이상 같은 부호** |
| R4-a 하나 빼기 | 16개 각각 제외 후 재학습, ΔIC = IC(전체) − IC(제외), Ridge·GBRT·MLP |
| R4-b 그룹 빼기 | 가격·모멘텀(REV·MOM3·MOM6·MOM12_2·MOM12_6) / 가치·수익성(BM·EP·ROE) / 거래·위험(TURNOVER·MAX·IVOL·BETA_DG) / 규모(SIZE) / 거시(IR·FX·OIL_EXP) |
| R4-c 순열 중요도(참고) | 재학습 없이 평가 구간에서 한 팩터를 같은 달 안에서 섞은 뒤 IC 하락. GBRT·MLP, 시드 0 |
| R5-a M3(참고) | GBRT 깊이 1 vs 깊이 3 IC 차이 (상호작용 총량) |
| R5-b 쌍 | 10쌍 (아래). **M1 조건부 IC:** 매달 Z 3분위, 각 분위에서 X의 가설 부호 IC, d = IC(가설상 강한 분위) − IC(약한 분위), NW lag 3. **M2 모델 기여:** I = 월별 순위(X 순위 × Z 순위)를 17번째 입력으로 추가, ΔIC = IC(A+I) − IC(A), 세 모델 각각 |
| 판정 | V48에서 M1: 방향 쌍 단측 t > 1.645, 양측 쌍(6·8) \|t\| > 1.96, **10쌍 Holm**. M2: 모델별 ΔIC 단측(>0), 10쌍 Holm |
| 견고 | 유의한 쌍 중 V24·V36·V48 모두 같은 방향 + 연도별 2018~2021 중 3개 이상 같은 방향 |
| 분류 | 견고한 상호작용 / 유의하지만 구간 의존 / 유의하지 않음 / 가설과 반대 방향(V48 t < −1.645) |
| 금지·활용 | 결과를 보고 쌍·방향·기준을 바꾸지 않음. 결과로 모델·팩터를 다시 고르지 않음(해석 자료). 추가 탐색은 '탐색적' 표기. Fama-MacBeth 미사용 |

| # | X × Z | 가설상 강한 분위 (d = 강 − 약) |
|---|---|---|
| 1 | REV × TURNOVER | TURNOVER 하위 |
| 2 | MOM12_2 × SIZE | SIZE 하위(소형) |
| 3 | MOM12_2 × IVOL | IVOL 상위 |
| 4 | IVOL × MAX | MAX 상위 |
| 5 | BM × ROE | ROE 상위 |
| 6 | BETA_DG × SIZE | 방향 없음(양측), d = 상위 − 하위 |
| 7 | REV × SIZE | SIZE 하위 |
| 8 | IVOL × TURNOVER | 방향 없음(양측), d = 상위 − 하위 |
| 9 | MAX × SIZE | SIZE 하위 |
| 10 | EP × SIZE | SIZE 하위 |

**H1 실행 결과 (2026-11-22, 근거 `팀08_H1_정형팩터상호작용_결과보고_2026-11-22.md`):** 모델 A 연도별 IC가 1단계와 동일(재현 확인). M1: 10쌍 모두 Holm 후 유의하지 않음, B/M×ROE(t −3.05)·MOM12-2×IVOL(t −1.91)은 7개 경우 모두 가설과 반대. M2: Ridge·GBRT 기여 없음. M3: GBRT 깊이 1이 깊이 3보다 높음(V48 −0.011, t −2.15).
**탐색적 추가(결과 본 뒤): 위약 입력 대조군** `placebo:1~3`(정보 없는 난수의 월별 순위를 17번째 입력으로). MLP는 위약 1개만으로 V48 ΔIC +0.005(t 1.5~2.2), Ridge·GBRT는 0. (정정: 위약 10개는 −0.005 → 방향 없는 ±0.005 변동) MLP의 M2 상승(1번 쌍 사전 규칙상 '견고')은 위약 대비 유의하지 않음 → 해석에서 제외. **2단계 판정에 위약 대조군 포함을 데사 팀과 협의할 것.**

### 보고 전용 민감도 (2026-11-22 사전 기록, 결과 보기 전) — 중간보고서 계획 대응

**결과로 주 설정(하이퍼파라미터 기본값, 학습·검증 방식)을 절대 바꾸지 않는다.** 보고서에는 '민감도(보고 전용)'로 표기한다. 공통: 팩터 16개, Rank 입력·Rank Target, 학습 시작 2015-07, Test 미사용, 비교는 월별 IC 차이 NW lag 3.

**S-HP 제한적 하이퍼파라미터 탐색 (중간보고서: Outer Train 마지막 구간을 Inner Validation으로 쓰는 제한적 탐색)**
- 후보: Ridge α ∈ {1(기본), 100, 1000} / GBRT (깊이, 트리 수) ∈ {2, 3(기본)} × {100, 200(기본)}, 학습률 0.05 / MLP 은닉층 ∈ {(16,), (32,16)(기본)}, 시드 0~4 평균. 그 밖의 값은 기본값.
- 중첩 선택: 평가 연도 Y ∈ {2019, 2020, 2021}. 내부 학습 2015-07 ~ (Y−2)-12(최소 30개월), 내부 검증 Y−1년 12개월의 월평균 IC가 가장 높은 후보를 모델별로 고름(동점이면 기본값). 고른 후보를 2015-07 ~ (Y−1)-12로 다시 학습해 Y년을 예측.
- 보고: 모델별 '탐색 모델 − 기본값 모델'의 2019~2021(36개월) IC 차이와 NW t, 연도별 선택 결과, 후보별 고정 성능표.
- 해석: |차이| < 0.005 또는 |t| < 1.645면 "탐색 효과 없음". 그 이상이어도 주 설정은 바꾸지 않고 결과만 보고.

**S-RB 중간보고서 방식 강건성 (한 번 학습 후 Validation 기간 고정)**
- 조건: valid_end 2021-12. V24 학습 2015-07~2019-12(54개월) / V36 ~2018-12(42개월) / V48 ~2017-12(30개월) / V60 ~2016-12(18개월, 참고). 조건마다 한 번 학습하고 검증 기간 내내 모델 고정(팩터 값은 매달 갱신).
- 모델: Rank Average(하한선), Ridge, GBRT, MLP(시드 5개 평균), 앙상블 4개.
- 보고: 조건별 월평균 IC·NW t, 하한선 대비, 후보 순위, 같은 구간 walk-forward 결과와의 차이. 재최적화하지 않음.

**결과 (2026-11-22, 설정 변경 없음):** S-HP 2019~2021 탐색 − 기본값: Ridge −0.0007(t −0.99), MLP +0.0025(t 1.26) → 효과 없음 / GBRT +0.0126(t 2.79), 3년 모두 더 단순한 설정 선택 → 기본값 유지, 'GBRT 성능은 보수적 추정일 수 있음'을 한계로 기재. S-RB 한 번 학습: V48 Ridge 0.098·GBRT 0.094·MLP 0.084·Ridge+GBRT 0.102, 모든 조건 하한선 초과·순위 유지, 매년 재학습보다 0.001~0.017 낮음(V48 전 모델 유의). 정정: 18개월 학습 모델은 2017년만 실패하고 2018~2021년은 정상 → 2017년 실패를 학습 길이만으로 설명하지 않음. 근거 `팀08_보고전용민감도_제한적탐색·중간보고서식강건성_2026-11-22.md`

## 2026-11-08 실데이터 점검 결과 (요약)

- 교수님 자료 체크섬 OK. DataGuide 월말 종가는 교수님 종가와 99.9% 일치, 주식수·시가총액 97.7% 일치
- 팩터 값을 원자료에서 손으로 다시 계산해 5개 종목·월에서 12개 팩터 모두 일치 확인
- 자본: 11/10까지는 연결 기준(6000903003) 결산 자본만 있어 BM 69%, ROE 62%. **11/11 주재무제표 분기 자본(EquityAll)으로 교체 → BM 98%, ROE 94%**. 기준 전환(2011년 이전 개별, 2011~2012 일부 분기 개별, 이후 연결)은 한계로 기록
- 2000~2004 발표일 결측 비율 높음(순이익 29%) -> 보수적 대체 규칙 적용 중
- Return Target 은 월 수익률 최대 +896% 같은 극단값에 Ridge 계수가 끌려가 Raw+Ridge 성능이 낮음. Rank Target 으로 학습하면 개선(사전 등록된 비교 항목)
- Beta: DataGuide 52주 로그베타(BETA_DG)를 그대로 사용(교수님 확인, 2026-11-10). KOSPI 일별이 없어 A2 직접 계산 BETA는 제외
- 거시 노출 3개: 팀 수집 월말 CSV(CD91·원/달러·WTI, 2001-01~)로 계산(`src.ingest.macro_csv`)

## 알려진 한계

- IVOL 무위험수익률: 11/11~11/12 오전 결과(구현 보고, 1단계 Step 1~5 중단 보고, Rank·Raw 원인 분석)는 CP(91일, E11.02.003.017, 현재 `cd_CP91_기존.xlsx`)로 계산했다. 11/12에 CD 91일물(E11.02.003.005)로 교체. 두 버전 IVOL의 월별 순위상관 최소 0.9999987, 단일 IC 차이 ≤ 1.6×10⁻⁶(2010~2021 2.2×10⁻⁷), 순위 이동 최대 2칸 → 이전 결과의 결론에는 영향 없음. 상세: `팀08_IVOL_무위험수익률_CP_CD_영향확인_2026-11-12.md`. CP 재현: `--rf-file cd_CP91_기존.xlsx --allow-non-cd --out <다른 폴더>`
- IVOL 거래정지일: DataGuide 수정주가수익률은 거래량 0인 날도 0%로 채워 둔다(거래량 0인 75,982개 종목·일 중 72,016개). 포함하면 IVOL이 작게 계산되어 거래정지 종목이 '가장 안정적인 종목'으로 분류된다. 제외 시(확정 규칙) 경영 팀 원 코드 대비 5,018개 종목·월 값 변경(90%가 커짐, 중앙값 +2.7%), 5,041개 결측(15일 미만). 합계 약 1만 개(정지일 포함 방식 235,918개 대비 4.3%). 경영 팀 의견: 거래정지는 드물고 거의 징벌적으로 발생하므로 결측 처리가 타당
- IVOL은 중간보고서(계획서)에서 제외했던 팩터. 경영 팀 설명(11/12): 계획서 작성 시점에는 일별 요인 자료 확보가 사실상 불가능할 것으로 보아 선행 논문(김정무 외 2022, 'Turnover 통제 시 비유의')을 근거로 제외했으나, 자료 확보 후 통제된 환경에서 확인한 결과 Turnover를 통제해도 유의(2010~2021 IC 0.047, t 7.5). 보고서에는 이 경위를 그대로 기재. 11/11 경영 팀 제안으로 추가 → 확정 팩터 집합 변경이므로 1단계부터 재실행

- 거시 노출은 예상 밖 충격이 아닌 단순 변화량 × 종목별 회귀 민감도. 교수님 피드백(예상 밖 충격이 중요)은 한계로 남기기로 결정(2026-11-11). 전월 변화로 설명되는 비율: CD 21%, 환율 1%, 유가 3%. 보완안: 시점별 AR 예측오차를 충격으로 사용

- DataGuide 재무값이 정정 반영된 최신값이면 시점 재현이 불완전하다. 파이프라인은 레코드별 available_at만 믿고, 같은 기간 여러 공시본이 있으면 최초본만 쓴다.
- 2011년 K-IFRS 도입으로 연결/별도 기준이 바뀐다. `consolidated_first`는 기간별로 기준이 섞일 수 있으므로 커버리지 리포트와 함께 확인한다.
- 거시 노출은 월내 공통 ΔX × β 이므로 Rank 표현은 β 순위(ΔX<0이면 역순)와 같다.
- 개발 환경 확인: Python 3.13 / pandas 3.0에서 테스트 통과. 팀 공통 환경(Python 3.11, pandas 2.2)에서도 한 번 실행해 확인할 것.
