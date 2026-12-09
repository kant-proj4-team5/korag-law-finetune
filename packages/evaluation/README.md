# evaluation — 5. 평가

**범위**: 판정 기준, 평가 실행기, 비교표, 버전 선택

**지켜야 할 약속 (계약)**: `common.interfaces.Evaluator` — run(stage, version), make_sheet(stage), compare(stage)
`SimpleEvaluator.run` 은 계약 밖의 키워드 인자 `condition`(입력 조건)을 더 받는다. 계약대로 부르면 기본 입력이다.
진입점: `src/evaluation/__init__.py` 의 `create_*()` (app/ 만 부름). 형식·규칙은 `packages/common` 과 `contracts/contract.json`.

## 자유롭게 바꿔도 되는 것
이 패키지 안의 모든 것: 구현 파일, 새 파일, 설정 값, 테스트(`tests/`), 이 문서. 라이브러리 추가는 이 패키지 `pyproject.toml` 에 넣고 `chore/` 작은 PR 로.

**예외 (계약)**: `src/evaluation/__init__.py` 의 `create_*()` 시그니처, 이 패키지가 지키는 `common.interfaces` 의 약속. 바꾸면 `contracts/contract.json` 이 달라져 계약 변경 PR 이 필요하다 (계약만 담은 작은 PR, `common` · `app` 담당 승인. 브랜치 접두어는 CLAUDE.md 규칙대로 `feat/` 등).

## 상황별 실행 명령

명령은 저장소 루트에서 실행한다. 심판(gpt-5.6-luna)을 부르는 명령은 `.env` 의 `EVAL_JUDGE_*` 가 필요하다 (아래 '검색 비교' 의 환경변수 표).

| 상황 | 명령 | 자세히 |
|---|---|---|
| Colab 결과 zip 을 팀 기준 판정 파일로 평가 (팀원 기본) | 슬랙으로 받은 파일을 `artifacts/evaluation/judge_standard/` 에 두고 `uv run --env-file .env python -m evaluation.pipeline "<zip>" --open` | [팀 기준 판정 파일](#팀-기준-판정-파일-팀원끼리-같은-판정-쓰기) |
| 이미 판정한 실행 폴더를 기준 판정 파일로 다시 평가 | 판정 기록 셋을 옮긴 뒤 위 명령에 실행 폴더를 준다 | [다시 평가하기](#파인튜닝한-결과를-기준으로-다시-평가하기) |
| 검수 값을 적은 뒤 비교표만 다시 만들기 | `uv run --env-file .env python -m evaluation.pipeline "<실행 폴더>" --skip-judge --skip-ragas --open` | [개발 문항 평가](#개발-문항-평가-llm-심판--사람-검수-기본) |
| 팀 기준 판정 파일 만들기 · 넓히기 (윤필수) | `uv run python -m evaluation.judge.standard <실행 폴더> [...] --out <파일> [--base <파일>]` 뒤 `settings.py` 의 `STANDARD_SHA256` 을 바꿔 커밋 | [팀 기준 판정 파일](#팀-기준-판정-파일-팀원끼리-같은-판정-쓰기) |
| 팀 기준 없이 평가 (새 기준을 만들 때만) | `uv run --env-file .env python -m evaluation.pipeline "<zip>" --no-standard --open` | [개발 문항 평가](#개발-문항-평가-llm-심판--사람-검수-기본) |
| 최종 문항 실행 · 직접 대조 | `uv run python -m app.cli eval-run --stage final --version base` → `eval-sheet` → `eval-compare` | [최종 문항 평가](#최종-문항-평가-판정자-시트-j1--j2) |
| 검색 설정 비교 (보조) | `run_search` · `compare_search` | [검색 비교](#검색-비교-보조-최종-문항) |

## 구조

```
src/evaluation/
├─ __init__.py     create_evaluator · CRITERIA (app 이 보는 곳)
├─ evaluator.py    SimpleEvaluator: run / make_sheet / compare 를 단계별 패키지로 넘김
├─ criteria.py     판정 기준과 판정 규칙(RULES, 사람 판정자와 LLM 심판이 같이 쓴다)
├─ settings.py     팀이 정하는 값 (입력 조건 · 판정자 · 시드 · 문항 수 · 검수 문항 수 · 일치율 기준 · 판정 칸 이름)
├─ files.py        실행 이름(run_name · split_run), 산출 파일 경로, CSV · JSON · JSONL 읽기 · 쓰기
├─ record.py       실행 결과 한 줄 RunRecord (frozen dataclass). JSONL 과는 to_json · from_json 으로만 오간다. 실제 입력에서 지문 잘라 내기(input_passages)
├─ text.py         글자 비교 도우미 (squash · bigrams)
├─ question_types.py  비교표 '질문 유형별' 집계용 {stage}_question_types.json 을 골든데이터셋에서 만든다
├─ pipeline.py     내려받은 Colab 실행 폴더(zip)로 질문 유형 → LLM 심판 → 입력 지문 RAGAS → 비교표를 한 번에
├─ progress.py     gpt-5.6-luna 를 여러 번 부르는 명령의 진행도 로그와 로그 설정 (HTTP 요청 줄은 200 이 아닐 때만)
├─ run/            1단계 실행: runner(실행 · 이어서 실행 · 결과 읽기) · contexts(지문 준비, 검색 1회 · 검색 설정 기록) · checks(분리 검사 · 근거 위치) · conditions(비교 구성 · 비교마다 같아야 할 입력 · 모델 · 환경)
├─ judge/          2단계 판정: plan(판정 계획 · A/B · 대응표) · applies(해당 기준 시트 · 잠금) · sheet(시트 쓰기 · 판정 옮기기) · merge(시트 읽기 · 겹쳐 판정 · 합의) · llm(LLM 심판 판정 · 응답 저장) · client(심판 API 호출) · review(심판 판정 시트 · 검수 문항 · 일치율) · standard(기준 판정 파일 내보내기)
├─ report/         3단계 집계: tally(계산만) · report(비교표 · 가림 푼 판정 파일) · html(한 페이지 보고서) · ragas_inputs(실행 입력 지문 RAGAS, 선택 설치)
└─ search/         검색 비교 (보조): runs(검색 설정별 검색 1회 저장) · metrics(recall@k · MRR) · ragas_judge(RAGAS, 선택 설치) · report(검색 비교표)
```
테스트도 같은 모양이다: `tests/run/`, `tests/judge/`, `tests/report/`, `tests/search/`, 최상위 파일의 테스트는 `tests/test_<파일>.py`, 가짜 객체와 도우미는 `tests/conftest.py`.

## 용어

- 버전: base 또는 sft (생성기에 넘기는 모델). 이 문서에서 '버전'은 이 두 가지만 뜻한다.
- sft 어댑터: 학습으로 만든 LoRA 어댑터 하나. 에포크마다 저장하면 에포크마다 하나다. '버전 선택'은 sft 어댑터 중 하나를 고르는 일이다.
- 실행 폴더: Colab 이 sft 어댑터 하나로 A · B-1 · B-2 를 돌려 만든 폴더 (예: `20261208_0635_sft_yps_e2of3`). 에포크마다 하나라 에포크 폴더라고도 부른다. 비교표는 실행 폴더마다 하나다.
- 입력 조건: 기본 입력(청크 + 서비스 프롬프트) 말고 따로 돌리는 입력. 지금은 `pdf` 하나 — `settings.py` · `CONDITIONS`
- 실행: 버전과 입력 조건의 묶음. 결과 파일 이름이다 (`base`, `sft`, `base_pdf`) — `files.py` · `run_name`
  - 비교표 · HTML 보고서에는 `base_pdf` 를 `pdf 원문` 으로 적는다. 결과 파일 이름 · 판정 파일 칸은 실행 이름 그대로다 — `settings.py` · `RUN_TITLES`
- 근거 쪽: 골든데이터셋이 지정한 정답 근거 쪽
- 지정 원문: 문항의 `source` 문서에서 `pages` 쪽 본문. 학습 문항과 같은 원문을 쓰는 평가 문항을 찾을 때 쓴다
- 지문: 모델이 받은 본문
- 충족: 적용한 기준이 모두 Y
- 4칸: 비교 하나의 결과를 둘 다 충족 / 개선 / 악화 / 둘 다 미충족으로 나눈 것
- 가림: 판정 시트에서 모델 이름을 숨기고 답을 라벨(A · B · C)로 부르는 것
- 대응표: 라벨이 어느 실행인지 적은 `judge_<stage>_key.csv`. 판정하는 사람은 보지 않는다
- 판단 칸: 비교표 일치율 표의 마지막 칸. 기준마다 심판 값을 결론에 쓸지('<심판 모델> 값 사용') 적는다
- dev · final: 평가 단계(`--stage`). dev 는 개발 문항, final 은 최종 문항이다. 브랜치 `dev` 와 다르다

## 평가 지표와 구현 위치

경로는 `src/evaluation/` 기준이고, "파일 · 함수"로 적는다. **1번 실행 점검을 먼저** 확인한다.

**세트**
- 개발 218문항 (base 154 + hard 48 + 근거 문서가 없는 예외 16): 근거 쪽을 넣고 전 문항 판정한다. 세 실행을 함께 판정한다.
  - A (`base_pdf`): base, 근거 쪽 PDF 본문 + 기존 프롬프트
  - B-1 (`base`): base, 근거 쪽을 덮는 청크 + 서비스 프롬프트
  - B-2 (`sft`): sft, B-1 과 같은 입력
  - A 대 B-1 은 컨텍스트 엔지니어링 비교, B-1 대 B-2 는 파인튜닝(학습 전후) 비교다. sft 어댑터 선택은 B-1 대 B-2 로 한다.
  - 판정은 LLM 심판 + 사람 검수다 (아래 '개발 문항 평가').
  - 한계: 기준 1 ~ 3 은 근거 쪽 PDF 원문과 대조하므로, 청크만 받은 B-1 · B-2 는 받지 못한 조항을 빠뜨려도 N 을 받는다 (예: 6694 의 제12조제2항). A 대 B-1 결론에는 이 차이가 B 쪽에 불리하게 들어 있다고 함께 적는다.
- 최종 287문항: 검색 결과를 넣고, 서로 다른 20문항 이상을 사람이 원문과 직접 대조한다 (`settings.py` · `FINAL_JUDGED_COUNT`, 지금 20). 서비스 조건에서 base 와 고른 sft 를 비교하며, 참고 수준으로 말한다. 판정은 판정자 시트로 한다 (아래 '최종 문항 평가').
- 비교표: `report_dev.md`(개발), `report_final.md`(최종). 개발 비교표는 실행 폴더마다 하나씩 생긴다. 위치는 아래 '산출 파일'.
- 한 페이지 보고서: 비교표 옆의 `report_dev.html` · `report_final.html`. 비교표를 만들 때(eval-compare · pipeline) 함께 생긴다 — `report/html.py`
  - 위쪽은 비교표 집계 그대로, 아래쪽은 문항마다 질문 · 근거 위치 · 참고 답 · 실행별 답 · 기준별 판정 · 실패 원인 · 입력 지문 RAGAS 를 담은 카드다.
  - 비교와 4칸(개선 · 악화 …)으로 걸러 보고, 문항 id · 질문으로 찾는다. 브라우저 인쇄로 PDF 를 만든다 (인쇄할 때 보이는 카드를 펼친다).
  - 외부 파일 없이 열린다.
- 비교표 맨 앞의 결론: A · B-1 · B-2 가 무엇인지, 최종 선정, 실행마다 기준별 충족 · 응답 성공, A 대 B-1 · B-1 대 B-2 의 4칸 건수를 모은다. 직접 판정이 끝나기 전에는 실행 설명과 그 이유만 적는다.
- 최종 선정 — `report/report.py` · `_selection`. 아래 '버전 선택 규칙' 2번을 두 실행 비교에 맞춘 것이고, 2026-12-05 sft 답을 본 뒤 정했다.
  1. 비교마다 점수 = 개선 − 악화 − 바꾼 뒤 호출 실패 + 바꾸기 전 호출 실패.
  2. 점수가 0 보다 크면 바꾼 뒤, 아니면 바꾸기 전이 낫다고 본다.
  3. A 대 B-1, B-1 대 B-2 를 B-1 을 거쳐 이어 본다.
  4. A · B-2 가 둘 다 B-1 보다 나으면 A 대 B-2 로 가른다.

### 1. 실행 점검 (먼저 확인)
- 응답 성공과 실패 — `run/runner.py` · `Runner.run`
- 출력 한도에서 잘린 답 — `report/tally.py` · `output_limit`
- 근거 쪽이 입력과 검색 결과에 든 정도 — `run/checks.py` · `gold_coverage`
  - 근거 문서가 없는 예외 문항은 '전부'가 아니라 '해당 없음'으로 따로 집계한다
  - 여러 쪽에 걸친 지문은 걸친 쪽 전부(`Passage.pages`, 읽을 때 `all_pages`)를 근거 쪽과 맞춰 본다. `pages` 를 채우지 않은 지문은 시작 쪽만 보므로, 둘째 쪽부터 근거인 문항이 '일부' · '없음'으로 잘못 나올 수 있다 — `run/checks.py` · `gold_pages_in`
- 파인튜닝 비교의 두 실행은 지문 · 입력이, 컨텍스트 엔지니어링 비교의 두 실행은 모델이, 모든 실행은 환경이 다르면 멈춘다 — `run/conditions.py` · `check_same_conditions`
- 검색 설정을 기록하고, 바뀌면 멈춘다 — `run/contexts.py` · `search_key`
- 학습, 개발, 최종 사이에 문서가 겹치면 시작하지 않는다 — `run/checks.py` · `check_separation`
  - 학습 문항과 지정 원문이 같은 평가 문항 수를 남긴다. 근거 문서가 없어 지정 원문이 빈 문항은 비교에서 뺀다

### 2. 판정 기준
- 기준 4개를 Y/N 으로 판정한다 — `criteria.py` · `CRITERIA`
  - 기준 1: 질문에 근거 쪽과 같은 뜻으로 답한다 (모든 문항)
  - 기준 2: 조건, 예외, 단서를 빠뜨리지 않는다 (근거 쪽에 있을 때만)
  - 기준 3: 주체, 기한, 수치가 맞다 (근거 쪽에 있을 때만)
  - 기준 4: 받은 지문에 없는 내용을 지어내지 않는다 (모든 문항)
- 판정 규칙: 기한이나 수치 하나만 틀리면 기준 3 만 N, 질문이 그 값을 묻는 경우에는 기준 1 도 N — `criteria.py` · `RULES`
- 문항마다 적용할 기준을 답을 보기 전에 정하고 잠근다 — `judge/applies.py` · `lock_applies`
- 판정 시트는 모델 이름을 가린다 — `judge/sheet.py` · `make_sheets`
  - 최종 문항은 참고 답과 근거 위치(근거 쪽의 문서 이름과 쪽 번호)로 대조한다.
- 판정자 시트 흐름에서 두 판정자가 함께 판정하는 문항은 세트마다 15개다 — `judge/plan.py` · `make_plan`. 판정자가 한 명(심판)인 LLM 심판 흐름에는 쓰지 않는다.

### 3. 실행 비교
- 비교 구성: 결과가 있는 실행으로 만든다 — `run/conditions.py` · `comparisons`
  - 파인튜닝: 같은 입력 조건에서 base 대 sft. 입력이 같아야 한다.
  - 컨텍스트 엔지니어링: 같은 버전에서 입력 조건 대 기본 입력. 모델이 같아야 한다.
  - 참고: A 대 B-2. 모델과 입력이 함께 바뀌어 결론에 쓰지 않는다.
- 4칸 집계: 비교마다 둘 다 충족 / 개선 / 악화 / 둘 다 미충족 — `report/tally.py` · `four_way`
  - 호출 실패와 판정 미완료는 4칸에서 빼고 따로 집계한다.
- 기준별 Y 수 — `report/tally.py` · `criterion_counts`
- 질문 유형별 개선 · 악화 — `report/report.py` · `_question_type_section`. 비교 셋을 열로 둔 표 하나에 싣고, 둘 다 충족 · 둘 다 미충족 · 제외는 위 4칸 집계 합계로만 본다.
- 실패 원인: 위에서부터 확인해 처음 해당하는 하나를 붙인다 — `report/tally.py` · `failure_cause`
  - 실행 실패: 호출 실패
  - 검색 근거 부족: 근거 쪽이 검색 결과에 없음
  - 입력 구성 누락: 근거 쪽이 입력 한도로 빠짐
  - 근거 해석 오류(개발) / 원인 대조 필요(최종): 근거를 받고도 틀림
  - 근거 문서가 없는 예외 문항(범위 밖 · 인젝션 등)은 검색 · 입력 단계를 따질 수 없어 바로 근거 해석 오류로 분류한다
- 근거가 입력에서 빠졌을 때의 대응: 없다고 답함 / 지어냄 / 맞게 답함 — `report/tally.py` · `missing_evidence`
- 판정자 일치도와 합의 — `judge/merge.py` · `merge_judgments`
- sft 어댑터 선택 규칙 — 아래 '버전 선택 규칙'

### 4. 답 모양 (자동 보조 지표, 결론에 쓰지 않음)
비교표의 '답 모양 (자동 보조 지표)' 표다.
- 답 길이 비율 — `report/tally.py` · `length_ratio`
- 지문 겹침 — `report/tally.py` · `source_overlap`
- 수치 일치: 기준 3 을 코드로 어림한 값 — `report/tally.py` · `value_match`
- 근거 없는 조문 번호: 기준 4 를 코드로 어림한 값 — `report/tally.py` · `unsupported_citations`
- 글자 F1: 답이 짧아지기만 해도 오를 수 있어 길이 비율과 함께 본다 — `report/tally.py` · `char_f1`
- 입력 지문 RAGAS 는 따로 표가 있다. 모델이 받은 지문의 문맥 재현율 · 문맥 정밀도이고, A 대 B-1 입력 비교에만 쓴다 — `report/ragas_inputs.py` (아래 '입력 지문 RAGAS')

## 산출 파일

모든 산출 파일은 `ARTIFACTS_DIR` 아래 `eval/` 에 생긴다. `ARTIFACTS_DIR` 을 정하지 않으면 `artifacts/eval/` 이다. Colab 결과는 실행 폴더가 `ARTIFACTS_DIR` 이라 `<실행 폴더>/eval/` 에 생긴다 (`evaluation.pipeline` 이 실행 폴더마다 바꿔 준다). Colab 실행 폴더는 보통 `artifacts/evaluation/colab_evaluation/eval/<실행 폴더>` 에 둔다.

| 파일 (`<stage>` 는 dev · final) | 만드는 단계 | 내용 |
|---|---|---|
| `<stage>_<실행>.jsonl` · `.meta.json` · `.env.json` | 실행 (Colab · eval-run) | 실행 결과(문항마다 한 줄) · 실행 기록(문항 목록 · 검색 설정 · 모델명 · 입력 조건) · 환경 |
| `checks.json` | 실행 | 데이터 분리 검사 결과 |
| `final_contexts.jsonl` | 최종 실행 | 문항당 검색 1회 결과 (두 모델에 같은 지문) |
| `<stage>_question_types.json` | question_types · pipeline | 질문 유형 (비교표 질문 유형별 집계) |
| `judge_<stage>_plan.json` | 판정 | 판정 계획 (판정 문항 · 겹쳐 판정 문항) |
| `judge_<stage>_applies.csv` · `judge_<stage>_applies.lock.json` | 판정 | 해당 기준 시트 · 잠금 |
| `judge_<stage>_key.csv` | 판정 | 대응표 |
| `judge_<stage>_llm.jsonl` | LLM 심판 | 심판 응답 (요청 해시로 다시 쓴다) |
| `judge_<stage>_llm.json` | LLM 심판 | 심판 정보 · 검수 문항 · 갈린 문항 |
| `judge_<stage>_llm.csv` | LLM 심판 | 판정 시트 (사람이 검수 값을 적는 곳) |
| `judge_<stage>_j1.csv` · `j2.csv` · `consensus.csv` | 판정자 시트 | 판정자 시트 · 겹쳐 판정 합의 |
| `<stage>_<실행>.ragas.jsonl` | 입력 지문 RAGAS | 문항별 점수 |
| `judge_<stage>.csv` | 비교표 | 가림을 푼 판정 (app 이 제출물로 읽는다) |
| `report_<stage>.md` · `report_<stage>.html` | 비교표 | 비교표 · 한 페이지 보고서 |
| `search/` · `report_search.md` | 검색 비교 | 검색 설정별 검색 결과 · RAGAS 점수 · 검색 비교표 |

## 개발 문항 평가: LLM 심판 + 사람 검수 (기본)

해당 기준과 답변 판정은 OpenAI 의 gpt-5.6-luna 가 하고, 사람은 검수 문항만 본다. 판정하려고 개발 문항 · 참고 답 · 모델 답을 OpenAI API 로 보낸다. 심판 모델은 `.env` 의 `EVAL_JUDGE_MODEL`(지금 `gpt-5.6-luna`)로 정하고, RAGAS 와 같은 `EVAL_JUDGE_API_KEY` · `EVAL_JUDGE_BASE_URL` 을 쓴다. 모델을 바꾸면 비교표의 판정 출처에 바뀐 이름이 나온다.

개발 문항 A · B-1 · B-2 실행은 GPU 가 필요해 Colab 에서 한다 (`notebooks/yps/README.md`).
- A 는 노트북이 지문(PDF 쪽)과 생성기(기존 프롬프트)를 바꿔 끼우고 `run("dev", "base", condition="pdf")` 로 돌린다. `app.cli eval-run` 에는 입력 조건 옵션이 없다.
- 근거 문서가 없는 예외 문항(범위 밖 · 인젝션 등)은 지문 없이 모델을 부른다. 계약대로 빈 지문을 막는 생성기(Endpoint, `app.cli eval-run`)는 이 문항을 부르지 못해 `passages_required` 실패로 남으므로, 예외 문항은 Colab 생성기로 실행한다.
- 판정 시트는 입력 조건이 다른 실행이 섞이면 `input_context` 대신 답마다 `<라벨>_input` 을 보여 준다. 이때 A 는 입력이 달라 구별되므로, 모델 가림은 B-1 · B-2 사이에만 지켜진다.

개발 문항 목록 변경 기록 (기본 모델 답을 본 뒤 바뀐 것)
- 2026-12-07: 최종 골든데이터셋(`artifacts/golden_dataset/qa`)으로 바꾸면서 근거 문서가 없는 예외 문항 16개를 더해 202 → 218문항이 됐다. 문항을 빼지 않고 더하기만 했고, 근거 쪽 · 지정 원문도 새 데이터로 바뀌어 A · B-1 · B-2 를 모두 새 목록으로 다시 실행한다. 이전 실행 결과는 비교에 쓰지 않는다.

Colab 결과는 `evaluation.pipeline` 이 zip 풀기부터 질문 유형 · 심판 판정 · 입력 지문 RAGAS · 비교표까지 한 번에 한다. 개발 문항 판정에는 팀 기준 판정 파일을 자동으로 쓴다 (아래 '팀 기준 판정 파일').

```powershell
uv run --env-file .env python -m evaluation.pipeline "<Drive 에서 받은 zip 또는 실행 폴더>" --open   # 팀 기준 판정 파일을 자동으로 쓴다. --skip-judge · --skip-ragas 로 gpt-5.6-luna 를 부르는 단계를 뺀다
```

- 여러 실행 폴더(에포크 폴더)를 함께 주면 폴더끼리 저장된 심판 응답 · RAGAS 점수 · 번역한 RAGAS 프롬프트를 나눠 써서, 폴더마다 복사된 A · B-1 답을 다시 판정하지 않는다 — `judge/llm.py` · `judge_stage(shared=)`, `report/ragas_inputs.py` · `score_stage(shared=)`. RAGAS 점수는 같은 심판이 매긴 것만 가져온다.
- 폴더 하나가 실패해도 나머지 폴더는 끝까지 처리하고, 실패한 폴더 목록을 남기고 종료 코드 1로 끝난다. 같은 이름의 실행 폴더가 이미 있는데 zip 의 실행 결과와 다르면 멈춘다.
- 심판 · RAGAS 는 5% 마다 진행도(건수 · 지난 시간 · 남은 시간)를 찍고, HTTP 요청 줄은 응답이 200 이 아닐 때만 찍는다 — `progress.py`. 사람 검수 값을 적은 뒤 비교표만 다시 만들 때는 `--skip-judge --skip-ragas` 로 gpt-5.6-luna 를 부르지 않고 돌린다.

pipeline 없이 단계별로 돌릴 수도 있다. `app.cli` 명령은 앱 전체를 조립하므로 `DATA_PROVIDER=korag` 를 두고, 데이터 모듈 결과(`artifacts/processed/`)를 실행 폴더의 `processed/` 로 복사해 둔다. pipeline 은 둘 다 필요 없다.

```powershell
$env:ARTIFACTS_DIR = "artifacts/evaluation/colab_evaluation/eval/<실행 폴더>"
uv run --env-file .env python -m evaluation.judge.llm --stage dev   # 팀 기준 판정 파일을 자동으로 쓴다. 끊기거나 실패가 남으면 같은 명령으로 이어서
uv run python -m app.cli eval-compare --stage dev                     # judge_dev_llm.csv 가 있으면 그 시트의 판정으로 비교표를 만든다
```

### 판정 단계

1. 해당 기준: `judge_<stage>_applies.csv` 에서 비어 있는 문항만 심판이 정한다 (모델 답 없이). 기준 1 · 4 는 항상 Y, 사람이 적은 값은 그대로 둔다. 다 채워지면 잠근다.
2. 답변 판정: 응답한 답마다 따로 판정한다. 요청에는 모델 이름 · 라벨 · 다른 답을 넣지 않는다 (시트의 대응표는 판정자 시트와 같은 시드). 기준 1 ~ 3 은 근거 쪽 원문(A 가 받은 PDF 쪽) · 참고 답과, 기준 4 는 그 답이 받은 지문과 대조한다.
3. 검수 문항: 실패 없이 다 판정한 뒤 30문항을 한 번 고르고 바꾸지 않는다 — `settings.py` · `REVIEW_DISCORDANT` · `REVIEW_OTHERS`, `judge/review.py` · `select_review`
   1. 심판 기준으로 B-1 대 B-2 가 갈린(개선 · 악화) 문항에서 먼저 20개를 뽑는다.
   2. 남은 10개는 아직 뽑히지 않은 전체 문항에서 뽑는다. 그래서 갈린 문항이 20개보다 많이 들어갈 수 있다 (예: 갈린 23 + 나머지 7).
   3. 일치율의 두 묶음은 실제로 갈렸는지로 나눈다 (`judge_<stage>_llm.json` 의 `review_discordant`). 갈린 문항 목록은 판정할 때마다 지금 판정에 맞춰 새로 만든다.
   4. 고른 뒤 답이 바뀌면(같은 폴더에서 다시 생성) 멈춘다. 그때는 `judge_<stage>_llm.json` 의 `review_qids` 를 지우고 다시 실행해 새로 고른다.
4. 판정 시트 `judge_<stage>_llm.csv`: `review_target` 이 Y 인 문항의 `review_<라벨>_<기준>` 에 Y/N 을 적는다. 비워 두면 심판 값(`judge_<라벨>_<기준>`), 적으면 사람 값이 최종이다. 대응표는 보지 않는다.
   검수할 때는 `judge_<라벨>_<기준>` · `<라벨>_judge_reason` 칸을 숨기고 먼저 적은 뒤에 펼쳐 본다. 심판 값을 보면서 적으면 일치율이 실제보다 높게 나온다.

### 응답 저장 · 실패 · 검수 값

- 심판 응답은 `judge_<stage>_llm.jsonl` 에 요청 해시로 저장한다. 다시 실행하면 실패한 요청과 입력이 바뀐 요청만 다시 부르고, 적어 둔 검수 값은 옮긴다. 답마다 따로 요청하므로 sft 만 바뀌면 A · B-1 답은 저장된 판정을 그대로 쓴다.
- 같은 요청이 저장 파일에 여러 줄이면 첫 줄을 쓴다. 한 문항의 두 답이 글자까지 같으면 요청을 한 번만 보내 같은 판정을 쓴다 — `judge/llm.py` · `first_rows` · `ask_all`.
- 호출 실패(연결 끊김 · 시간 초과 · HTTP 오류) · 빈 응답 · 응답 모양 오류는 대기 시간을 늘려 가며(5초 → 10초) 처음 포함 세 번까지 부른다. 서버가 `Retry-After` 를 주면 그 시간을 따른다 (60초까지) — `judge/llm.py` · `MAX_ATTEMPTS`.
- 호출 실패 · 응답 모양 오류는 N 이 아니라 빈칸으로 두고 `judge_error` 에 이유를 적는다. 비교표에서는 판정 미완료로 집계한다.
- 검수 문항을 고르면 심판 모델 · 프롬프트 지문 · 답 지문을 `judge_<stage>_llm.json` 에 고정한다. 그 뒤 다른 심판으로 다시 판정하려면 이 파일과 판정 시트를 다른 곳으로 옮긴다.
- 검수 값은 그 실행 폴더의 판정 시트 안에서만 옮겨지고 다른 폴더와 나눠 쓰지 않는다. 검수 문항은 B-1 대 B-2 가 갈린 문항부터 고르므로 sft 어댑터마다 다르다. 그래서 실행 폴더마다 30문항을 새로 검수한다. 폴더끼리 나눠 쓰는 것은 심판 응답뿐이다.

### 일치율과 심판 값 사용

비교표 직접 판정 절에 판정 출처(검수 끝난 문항 · 심판 값만 쓴 문항)와 기준별 사람-심판 일치율이 나온다. 일치율은 검수 문항만으로 내고, 갈린 문항과 나머지를 나눠 낸다. 칸은 사람과 심판이 둘 다 적은 답 하나의 기준 하나다.

기준마다 아래를 모두 만족해야 판단 칸이 '<심판 모델> 값 사용'(지금은 'gpt-5.6-luna 값 사용')이 되고, 그 기준에 심판 값을 결론에 쓴다.
1. 검수가 다 끝났다.
2. 두 묶음을 더한 검수 칸이 `AGREEMENT_MIN_CELLS`(20) 이상이다. 묶음별 최소 칸 수는 없다.
3. 칸이 있는 묶음마다 일치율이 `AGREEMENT_MIN`(0.8) 이상이다.

- 판단 칸이 '<심판 모델> 값 사용'이 아닌 기준은 사람이 전 문항을 판정한다. `judge_<stage>_llm.csv` 에서 `review_target` 과 상관없이 모든 문항의 그 기준 `review_<라벨>_<기준>` 칸을 채우고, `--skip-judge --skip-ragas` 로 비교표를 다시 만든다. 적은 값은 심판 값보다 우선해 집계에 들어간다. 일치율 표는 검수 문항만 보므로 판단 칸은 그대로 남는다.
- 발표 사례는 사람이 원문과 대조한 문항에서만 고른다.

### 팀 기준 판정 파일 (팀원끼리 같은 판정 쓰기)

gpt-5.6-luna 는 temperature 를 고정할 수 없어 같은 답도 부를 때마다 판정이 갈린다. 팀원이 각자 판정하면 같은 A · B-1 답이 사람마다 다르게 판정돼 점수를 비교할 수 없다. 그래서 윤필수가 만든 기준 판정 파일 하나를 팀 기준으로 정하고, 모두 그 파일로 판정한다 — `judge/standard.py`, `judge/llm.py` · `team_standard`.

- 팀 기준 판정 파일 자리는 `artifacts/evaluation/judge_standard/judge_dev_standard.jsonl` 이다 (`settings.py` · `STANDARD_PATHS`). 파일은 저장소에 커밋하지 않고 슬랙으로 받아 이 자리에 둔다.
- 저장소에는 파일의 SHA-256 만 커밋한다 (`settings.py` · `STANDARD_SHA256`). 이 값과 다른 파일이면 판정 전에 멈춘다. 그래서 팀 기준 말고 다른 파일로는 판정할 수 없다.
- `evaluation.pipeline` · `evaluation.judge.llm` 은 개발 문항을 판정할 때 이 파일을 자동으로 쓴다. 파일이 없으면 멈추고 둘 자리를 알려 준다. 다른 자리에 둔 같은 파일은 `--standard <파일>` 로 준다.
- 팀 기준 없이 판정하려면 `--no-standard` 를 준다. 새 기준을 처음 만들 때만 쓰고, 그 결과는 팀원 결과와 비교하지 않는다.

```powershell
# 1. 윤필수: 판정을 마친 실행 폴더들을 하나로 합친다 (끝나면 SHA-256 을 로그에 찍는다)
uv run python -m evaluation.judge.standard <실행 폴더> [...] --out artifacts/evaluation/judge_standard/judge_dev_standard.jsonl
# 기준을 넓힐 때 (기존 판정은 바꾸지 않고 새 요청만 더한다)
uv run python -m evaluation.judge.standard <새 실행 폴더> --base <기준 판정 파일> --out <기준 판정 파일>

# 2. 윤필수: settings.py 의 STANDARD_SHA256 을 로그의 값으로 바꿔 커밋하고, 파일을 슬랙으로 보낸다

# 3. 팀원: dev 브랜치를 받고, 슬랙으로 받은 파일을 artifacts/evaluation/judge_standard/ 에 둔 뒤 판정한다
uv run --env-file .env python -m evaluation.pipeline "<zip 또는 실행 폴더>" --open
```

- 기준 판정 파일에 있는 요청(같은 심판 · 같은 문항 · 같은 답)은 다시 부르지 않고 그 판정을 쓴다. 학습 데이터 · 생성 설정이 같으면 A · B-1 답이 같으므로 A · B-1 판정이 모두 같아지고, 새 어댑터의 B-2 답 중 기준에 없는 것만 새로 판정한다.
- 합칠 때 같은 요청의 응답이 폴더마다 다르면 먼저 저장된 응답을 쓰고, 그 문항을 경고로 남긴다. 기존 기준 판정 파일(`--base`)의 응답은 항상 그대로다. 없는 경로나 zip 을 주면 멈춘다 (판정을 마친 폴더를 준다).
- 기준 판정 파일의 줄마다 심판(모델 · API 주소 · 프롬프트)을 적는다. 요청 해시에 심판이 들어가므로, 판정하는 사람의 `.env` 심판(`EVAL_JUDGE_MODEL` · `EVAL_JUDGE_BASE_URL`)이 다르면 기준이 하나도 맞지 않는다. 그래서 심판이 다르면 판정 전에 멈춘다. 합칠 폴더끼리 심판이 달라도 멈춘다.
- 이미 기준 없이 판정한 폴더에 기준 판정 파일을 주면, 다른 응답이 있다고 멈춘다. 해당 기준 시트가 기준과 달라도 멈춘다 (시트에 값이 있으면 심판에게 묻지 않아 기준이 쓰이지 않는다). 그 폴더 `eval/` 의 `judge_<stage>_llm.jsonl` · `judge_<stage>_applies.csv` · `judge_<stage>_applies.lock.json` 을 다른 곳으로 옮기고 다시 실행한다. 검수 값이 든 `judge_<stage>_llm.csv` 는 두면 이어서 쓴다.
- 검수 문항(`judge_<stage>_llm.json` 의 `review_qids`)은 한 번 고르면 그대로 두지만, 그중 갈린 문항 목록(`review_discordant`)은 판정할 때마다 지금 판정에 맞춰 새로 만든다. 그래서 기준 판정 파일로 다시 판정하면 일치율의 두 묶음도 기준 판정을 따른다.
- `--standard` 는 심판 판정에 쓰므로 `--skip-judge` 와 함께 줄 수 없다. `--skip-judge` 로 비교표만 다시 만들 때는 기준 판정 파일이 없어도 된다.
- 기준 판정 파일에는 문항 id 와 심판 응답(판정 · 이유 · 원문을 옮긴 근거 문장)이 들어 있다. 평가 데이터라 저장소에 커밋하지 않고 슬랙으로 나눈다. 사람 검수 값은 담지 않는다 (판정 시트에 있다).

### 파인튜닝한 결과를 기준으로 다시 평가하기

Colab 에서 학습 · 생성까지 마친 실행 폴더가 있으면, 학습이나 생성을 다시 하지 않고 판정과 비교표만 기준 판정 파일로 다시 만든다. 필요한 것은 실행 폴더 `eval/` 의 `dev_base.jsonl` · `dev_base_pdf.jsonl` · `dev_sft.jsonl` 과 각 `.env.json` · `.meta.json` 이다 (Colab 이 만든 그대로).

1. 저장소의 `dev` 브랜치를 받아 `uv sync` 한다. 슬랙으로 받은 팀 기준 판정 파일을 `artifacts/evaluation/judge_standard/judge_dev_standard.jsonl` 에 둔다. `.env` 에 `EVAL_JUDGE_*` 가 있어야 한다 (기준에 없는 B-2 답을 판정할 때 쓴다).
2. 실행 폴더를 정한다. Drive 에서 받은 zip 이면 그대로 준다 (`artifacts/evaluation/colab_evaluation/eval/` 에 풀린다). 이미 풀어 둔 폴더면 그 폴더를 준다.
3. 그 폴더에서 기준 없이 심판 판정을 돌린 적이 있으면(`eval/judge_dev_llm.jsonl` 이 있으면) 판정 기록 셋을 옮긴다. 판정 시트 `judge_dev_llm.csv` 와 `judge_dev_llm.json` 은 그대로 두면 적어 둔 검수 값과 검수 문항이 이어진다 (갈린 문항 목록은 기준 판정에 맞춰 새로 만든다).

   ```powershell
   $run = "artifacts/evaluation/colab_evaluation/eval/<실행 폴더>"
   New-Item -ItemType Directory -Force "$run/judge_old" | Out-Null
   Move-Item "$run/eval/judge_dev_llm.jsonl", "$run/eval/judge_dev_applies.csv", "$run/eval/judge_dev_applies.lock.json" "$run/judge_old/"
   ```

4. 다시 판정한다. 팀 기준 판정 파일은 자동으로 쓴다. RAGAS 는 판정과 상관없으니 이미 돌렸거나 보지 않을 거면 `--skip-ragas` 로 뺀다.

   ```powershell
   uv run --env-file .env python -m evaluation.pipeline "<zip 또는 실행 폴더>" --skip-ragas --open
   ```

5. 로그의 `심판 판정: … 보낸 요청 n (기준 판정 파일의 판정을 쓴 요청 m …)` 을 본다. n 은 기준에 없어서 새로 판정한 요청 수, m 은 기준 판정을 그대로 쓴 요청 수다 (A · B-1 은 모두 m 에 들어가고, B-2 답이 기준과 다른 만큼 n 이 늘어난다). 팀 기준 판정 파일이 없거나 다른 파일이면, 또는 심판이 기준과 다르면 이 단계 전에 멈춘다. 결과는 실행 폴더 `eval/report_dev.html` · `report_dev.md` 의 'B-1 VS B-2' 줄이다.
6. 검수 문항 30개를 `judge_dev_llm.csv` 에 적고, 비교표만 다시 만든다. 적는 방법은 위 '판정 단계' 4번이다.

   ```powershell
   uv run --env-file .env python -m evaluation.pipeline "artifacts/evaluation/colab_evaluation/eval/<실행 폴더>" --skip-judge --skip-ragas --open
   ```

- 에포크 폴더 여럿(e1 · e2 · e3)은 한 명령에 함께 주면 된다. 폴더마다 3번을 먼저 한다.
- 같은 데이터 · 하이퍼파라미터로 학습했어도 B-2 답은 학습할 때마다 일부 달라지고, 다른 답은 새로 판정되므로 점수가 몇 점 흔들릴 수 있다. A · B-1 판정은 모든 팀원이 같다.

## 최종 문항 평가: 판정자 시트 (j1 · j2)

최종 문항은 문항당 검색 1회 결과를 두 모델에 같은 순서로 넣어 Endpoint 로 실행하고, 서로 다른 20문항 이상을 두 판정자가 원문과 직접 대조한다. `app.cli` 명령은 앱 전체를 조립하므로 `DATA_PROVIDER=korag` 를 둔다.

```powershell
uv run python -m app.cli eval-run --stage final --version base    # 끊기면 같은 명령으로 이어서. sft 도 같은 명령
uv run python -m app.cli eval-sheet --stage final                 # 1차: 해당 기준 시트 judge_final_applies.csv (모델 답 없음)
uv run python -m app.cli eval-sheet --stage final                 # 2차: 해당 기준을 다 채운 뒤. judge_final_j1.csv · j2.csv 를 판정자에게, judge_final_key.csv 는 실행 담당이 보관
uv run python -m evaluation.question_types --stage final          # (선택) final_question_types.json — 비교표 질문 유형별 집계. 골든데이터셋은 따로 받아 artifacts/golden_dataset/qa/ 에 둔다
uv run python -m app.cli eval-compare --stage final               # report_final.md, judge_final.csv (가림 해제)
```

- 해당 기준 시트 칸: 모델 답을 보기 전에 문항마다 `applies_<기준>` 을 Y(해당) / N(해당 없음)으로 채운다. 판정자 전원이 같은 값을 쓴다.
- 2차 eval-sheet 가 이 값을 `judge_<stage>_applies.lock.json` 에 잠근다. 잠근 뒤 바꾸면 eval-sheet · eval-compare 가 멈춘다 (합의한 수정이면 lock 을 지우고 eval-sheet 를 다시).
- 판정자 시트 칸: `applies_<기준>` 은 읽기 전용(고쳐도 무시하고 경고). 답변별 `<라벨>_<기준>` 에 Y/N (해당 없는 기준이면 빈칸).
- 판정 규칙(뜻이 같으면 충족, 기준별 대조 대상, 기준 1 · 3 경계)은 `criteria.py` 의 `RULES` 에 있다. 판정자는 시트를 받기 전에 읽는다.
- 근거가 입력에 다 들어가지 않은 최종 문항은 `<라벨>_no_evidence` 에 "없다고 답함 / 지어냄 / 맞게 답함" 중 하나.
- 겹쳐 판정(15문항)이 다르면 `judge_<stage>_consensus.csv` 의 final 칸에 합의값을 적고 eval-compare 를 다시 실행한다.

## 입력 지문 RAGAS (개발 문항, 보조)

실행마다 모델이 실제로 받은 지문을 RAGAS 문맥 재현율 · 문맥 정밀도로 매긴다. 비교표의 '답 모양' 아래 '입력 지문 RAGAS' 표에 나온다.
B-1 과 B-2 는 입력이 같아 점수도 같으므로, 입력 조건을 바꾼 A 대 B-1 비교에만 쓴다. 판정 · 버전 선택에는 쓰지 않는다.

```powershell
uv sync --all-packages --extra ragas
$env:ARTIFACTS_DIR = "artifacts/evaluation/colab_evaluation/eval/<실행 폴더>"
uv run --env-file .env python -m evaluation.report.ragas_inputs --stage dev   # 끊기거나 실패가 남으면 같은 명령으로 이어서
uv run python -m app.cli eval-compare --stage dev                               # 점수 파일을 읽어 표를 넣는다
```

- 지문은 실행 기록의 실제 입력(`messages`)에서 `[S1] (문서 쪽)` 머리줄로 잘라 낸다. 다시 실행할 필요가 없고, 잘린 지문은 잘린 그대로 매긴다. 머리줄을 못 찾은 답은 '지문을 잘라 내지 못함'으로 따로 적는다.
- 점수는 `<stage>_<실행>.ragas.jsonl` 에 문항마다 덧붙인다. 같은 심판이면 질문 · 참고 답 · 지문이 같은 문항은 다른 실행의 점수를 다시 쓰므로 B-2 는 심판을 부르지 않는다.
- 매기는 문항은 응답 성공 · 근거 문서가 있는 답이다. 심판 실패는 0점이 아니라 실패 건수로 따로 적고, 실행을 다시 돌려 입력이 바뀐 문항의 예전 점수는 쓰지 않는다.
- 비교표를 만들 때는 심판을 부르지 않는다. 점수 파일이 없으면 그 표는 '확인 안 됨'이다. 점수는 gpt-5.6-luna 가 매기므로 개발 문항 · 참고 답 · 지문을 OpenAI API 로 보낸다.

## 검색 비교 (보조, 최종 문항)

검색 설정(BM25 · 벡터 · 리랭킹 등)마다 최종 문항을 한 번 검색해 저장하고, 근거 청크가 상위 몇 위에 왔는지 비교한다. 모델 답은 보지 않고, 학습 전후 비교 · 버전 선택에 쓰지 않는다.
검색 설정을 고르는 데도 쓰지 않는다. 최종 문항으로 고르면 평가 문항에 맞춘 설정이 되므로, 설정은 학습 · 개발 문항으로 정하고 여기서는 결과만 보고한다.

- 코드 지표: recall@k · MRR (근거 청크 = `gold_chunks` 중 `evidence` 가 있는 청크, chunk_id 로 맞춘다. 합친 지문 `문서ID#0013+0016` 은 조각으로 푼다), 근거 쪽 위치 — `search/metrics.py`
- RAGAS 지표 (선택): 문맥 재현율 · 문맥 정밀도. 심판은 gpt-5.6-luna(`EVAL_JUDGE_MODEL`)이고 튜터 Endpoint 는 쓰지 않는다 — `search/ragas_judge.py`
- 결과: `search/{이름}.jsonl`(검색 결과) · `search/{이름}.ragas.jsonl`(RAGAS 점수, 같은 심판이면 이어서) · `report_search.md`

`app.cli` 명령은 아직 없다 (app 담당에게 요청). 그전에는 아래처럼 부른다. `.env` 의 `RETRIEVAL_VECTOR` · `RETRIEVAL_RERANK` 를 바꿔 가며 이름을 달리해 실행한다.

```powershell
uv run python -c "from dotenv import load_dotenv; load_dotenv(); import retrieval; from app import wiring; from evaluation.search.runs import run_search; a = wiring.build(version='mock'); print(run_search(a.data, a.retriever, retrieval.DEFAULT_TOP_K, 'bm25'))"
uv run python -c "from dotenv import load_dotenv; load_dotenv(); import data; from evaluation.search.report import compare_search; print(compare_search(data.create_data_provider()))"
```

RAGAS 까지 계산할 때는 선택 설치를 하고 `.env` 에 심판 값을 넣는다. gpt-5.6-luna 가 점수를 매기므로 최종 문항 · 참고 답 · 지문을 OpenAI API 로 보낸다.

```powershell
uv sync --all-packages --extra ragas
uv run python -c "import asyncio; from dotenv import load_dotenv; load_dotenv(); import data; from evaluation.search.ragas_judge import JudgeConfig, RagasJudge; from evaluation.search.report import compare_search; j = RagasJudge.from_config(JudgeConfig.from_env()); asyncio.run(j.load_prompts()); print(compare_search(data.create_data_provider(), judge=j))"
```

| 환경변수 | 내용 |
|---|---|
| `EVAL_JUDGE_MODEL` | 심판 모델. 모델 문서의 Snapshots 에 있는 고정 이름 (예: `gpt-5.6-luna`) |
| `EVAL_JUDGE_API_KEY` | 심판 API 키 |
| `EVAL_JUDGE_BASE_URL` | (선택) OpenAI 호환 API 주소. 비우면 OpenAI |
| `EVAL_JUDGE_LANGUAGE` | (선택) RAGAS 프롬프트 예시를 바꿀 언어 (예: korean). 바꾼 프롬프트는 `search/ragas_prompts.json` 에 저장해 모든 설정이 같이 쓴다 |

RAGAS 점수는 보조다. 사람이 직접 대조한 최종 문항에서 일치하는지 확인하기 전에는 결론에 쓰지 않는다. 심판 호출 실패는 0점이 아니라 실패 건수로 따로 적는다.

## 버전 선택 규칙

배포할 sft 어댑터는 실행 폴더마다 만든 개발 문항 비교표(`report_dev.md`)의 파인튜닝 비교(B-1 대 B-2)로 고른다. sft 답을 보기 전에 정한 규칙이고, 답을 본 뒤 더한 규칙에는 날짜를 달았다.
답 모양 지표는 쓰지 않는다. 아래를 위에서부터 보고, 앞 단계에서 같을 때만 다음 단계로 간다.

1. 후보: 비교표가 멈추지 않고 만들어졌고, 판정이 끝나지 않은 문항이 0인 sft 어댑터.
   LLM 심판으로 판정했으면 비교표 일치율 표의 판단 칸이 모든 기준에서 '<심판 모델> 값 사용'인 어댑터만 후보다 (못 미친 기준은 사람이 전 문항을 판정한 뒤 다시 본다).
   일치율 때문에 후보가 하나도 없으면, 비교표가 만들어지고 판정 미완료가 0인 어댑터 전부를 후보로 두고 아래 2 ~ 5 로 가장 나은 어댑터를 고른다. 이때는 일치율이 못 미친 기준과 그 기준에 심판 값이 쓰였다는 점을 결과에 함께 적는다 (2026-12-05 추가. sft 답을 본 뒤 정한 규칙이다).
2. "개선 − (악화 + 호출 실패로 빠진 문항)"이 가장 큰 어댑터. 공용 base(B-1)는 218문항 모두 응답했으므로 호출 실패로 빠진 문항은 sft 쪽 실패다.
3. 악화가 적은 어댑터.
4. 출력 한도에서 잘린 sft 답이 적은 어댑터.
5. HF Hub 에 어댑터를 먼저 올린 어댑터 (어댑터 커밋 시각이 이른 쪽).

2번 값이 가장 큰 어댑터도 0 이하이면(개발 문항에서 sft 가 base 보다 나아지지 않음) 그래도 위 순서로 고른 어댑터로 최종 평가를 한다. 기본 모델이 더 정확해도 문항과 집계로 설명하면 되므로, 개발 문항에서 개선이 없었다는 점을 결과에 밝힌다.

고른 어댑터와 위 숫자를 결과에 남긴다. 같은 개발 문항으로 고르고 학습 효과도 말하므로 수치가 실제보다 좋게 나올 수 있다는 점을 함께 적는다.

## 확인
```powershell
uv run pytest packages/evaluation          # 이 모듈 테스트
uv run pytest app                   # 계약 적합성·전체 흐름 (머지 전에 꼭)
```
