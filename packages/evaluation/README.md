# evaluation — 5. 평가

**범위**: 판정 기준, 평가 실행기, 비교표, 버전 선택

**지켜야 할 약속 (계약)**: `common.interfaces.Evaluator` — run(stage, version), make_sheet(stage), compare(stage)
진입점: `src/evaluation/__init__.py` 의 `create_*()` (app/ 만 부름). 형식·규칙은 `packages/common` 과 `contracts/contract.json`.

## 자유롭게 바꿔도 되는 것
**예외 (계약)**: `src/evaluation/__init__.py` 의 `create_*()` 시그니처, 이 패키지가 지키는 `common.interfaces` 의 약속. 바꾸면 `contracts/contract.json` 이 달라져 계약 변경 PR 이 필요하다 (계약만 담은 작은 PR, `common` · `app` 담당 승인. 브랜치 접두어는 CLAUDE.md 규칙대로 `feat/` 등).

그 밖에 이 패키지 안의 모든 것: 구현 파일, 새 파일, 설정 값, 테스트(`tests/`), 이 문서. 라이브러리 추가는 이 패키지 `pyproject.toml` 에 넣고 `chore/` 작은 PR 로.

## 구조

```
src/evaluation/
├─ __init__.py     create_evaluator · CRITERIA (app 이 보는 곳)
├─ evaluator.py    SimpleEvaluator: run / make_sheet / compare 를 단계별 패키지로 넘김
├─ criteria.py     판정 기준
├─ settings.py     팀이 정하는 값 (판정자 · 시드 · 문항 수 · 판정 칸 이름)
├─ files.py        artifacts/eval 경로, CSV · JSON · JSONL 읽기 · 쓰기 (실행 결과는 read_records · append_record)
├─ record.py       실행 결과 한 줄 RunRecord (frozen dataclass). JSONL 과는 to_json · from_json 으로만 오간다
├─ text.py         글자 비교 도우미 (squash · bigrams)
├─ question_types.py  비교표 '질문 유형별' 집계용 {stage}_question_types.json 을 골든데이터셋에서 만든다
├─ run/            1단계 실행: runner(실행 · 이어서 실행 · 결과 읽기) · contexts(지문 준비, 검색 1회 · 검색 설정 기록) · checks(분리 검사 · 근거 위치) · conditions(버전 간 같은 입력 · 환경)
├─ judge/          2단계 판정: plan(판정 계획 · A/B · 대응표) · applies(해당 기준 시트 · 잠금) · sheet(시트 쓰기 · 판정 옮기기) · merge(시트 읽기 · 겹쳐 판정 · 합의)
└─ report/         3단계 집계: tally(계산만) · report(비교표 · 가림 푼 판정 파일)
```
테스트도 같은 모양이다: `tests/run/`, `tests/judge/`, `tests/report/`, 가짜 객체와 도우미는 `tests/conftest.py`.

## 평가 지표와 구현 위치

경로는 `src/evaluation/` 기준이고, "파일 · 함수"로 적는다. **4번 실행 점검을 먼저** 확인한다.

**세트**
- 개발 154문항: 근거 쪽을 넣고 전 문항 판정한다. 학습 전후 비교와 sft 버전 선택에 쓴다.
- 최종 287문항: 검색 결과를 넣고 20문항만 판정한다. 서비스 조건에서 base 와 고른 sft 를 비교하며, 참고 수준으로 말한다.
- 비교표: `<실행 폴더>/eval/report_dev.md`(개발), `report_final.md`(최종). sft 버전마다 하나씩 생긴다.

**용어**
- 버전: base 또는 sft
- 근거 쪽: 골든데이터셋이 지정한 정답 근거 쪽
- 지문: 모델이 받은 본문
- 충족: 적용한 기준이 모두 Y

### 1. 판정 기준
- 기준 4개를 Y/N 으로 판정한다 — `criteria.py` · `CRITERIA`
  - 기준 1: 질문에 근거 쪽과 같은 뜻으로 답한다 (모든 문항)
  - 기준 2: 조건, 예외, 단서를 빠뜨리지 않는다 (근거 쪽에 있을 때만)
  - 기준 3: 주체, 기한, 수치가 맞다 (근거 쪽에 있을 때만)
  - 기준 4: 받은 지문에 없는 내용을 지어내지 않는다 (모든 문항)
- 판정 규칙: 기한이나 수치 하나만 틀리면 기준 3 만 N, 질문이 그 값을 묻는 경우에는 기준 1 도 N — `criteria.py` · 맨 위 설명
- 문항마다 적용할 기준을 답을 보기 전에 정하고 잠근다 — `judge/applies.py` · `lock_applies`
- 두 판정자가 함께 판정하는 문항은 세트마다 15개다 — `judge/plan.py` · `make_plan`
- 판정 시트는 모델 이름을 가린다 — `judge/sheet.py` · `make_sheets`
  - 최종 문항은 참고 답과 근거 위치(근거 쪽의 문서 이름과 쪽 번호)로 대조한다.

### 2. 버전 비교
- 네 칸 집계: 둘 다 충족 / 개선 / 악화 / 둘 다 미충족 — `report/tally.py` · `four_way`
  - 호출 실패와 판정 미완료는 네 칸에서 빼고 따로 센다.
- 기준별 Y 수 — `report/tally.py` · `criterion_counts`
- 질문 유형별 네 칸 집계 — `report/report.py` · `_question_type_section`
- 실패 원인: 위에서부터 확인해 처음 해당하는 하나를 붙인다 — `report/tally.py` · `failure_cause`
  - 실행 실패: 호출 실패
  - 검색 근거 부족: 근거 쪽이 검색 결과에 없음
  - 입력 구성 누락: 근거 쪽이 입력 한도로 빠짐
  - 근거 해석 오류(개발) / 원인 대조 필요(최종): 근거를 받고도 틀림
- 근거가 입력에서 빠졌을 때의 대응: 없다고 답함 / 지어냄 / 맞게 답함 — `report/tally.py` · `missing_evidence`
- 판정자 일치도와 합의 — `judge/merge.py` · `merge_judgments`
- sft 선택 규칙 — 아래 '버전 선택 규칙'

### 3. 자동 참고 숫자 (결론에 쓰지 않음)
- 답 길이 비율 — `report/tally.py` · `length_ratio`
- 지문 겹침 — `report/tally.py` · `source_overlap`
- 수치 일치: 기준 3 을 코드로 어림한 값 — `report/tally.py` · `value_match`
- 근거 없는 조문 번호: 기준 4 를 코드로 어림한 값 — `report/tally.py` · `unsupported_citations`
- 글자 F1: 답이 짧아지기만 해도 오를 수 있어 길이 비율과 함께 본다 — `report/tally.py` · `char_f1`

### 4. 실행 점검 (먼저 확인)
- 응답 성공과 실패 — `run/runner.py` · `Runner.run`
- 출력 한도에서 잘린 답 — `report/tally.py` · `output_limit`
- 근거 쪽이 입력과 검색 결과에 든 정도 — `run/checks.py` · `gold_coverage`
- 두 버전의 지문, 입력, 환경이 다르면 멈춘다 — `run/conditions.py` · `check_same_inputs`
- 검색 설정을 기록하고, 바뀌면 멈춘다 — `run/contexts.py` · `search_key`
- 학습, 개발, 최종 사이에 문서가 겹치면 시작하지 않는다 — `run/checks.py` · `check_separation`

## 평가 순서 (산출물: `artifacts/eval/`)

```powershell
uv run python -m app.cli eval-run --stage dev --version base    # 끊기면 같은 명령으로 이어서
uv run python -m app.cli eval-sheet --stage dev                 # 1차: 해당 기준 시트 judge_dev_applies.csv (모델 답 없음)
uv run python -m app.cli eval-sheet --stage dev                 # 2차: 해당 기준을 다 채운 뒤. judge_dev_j1.csv · j2.csv 를 판정자에게, judge_dev_key.csv 는 실행 담당이 보관
uv run python -m evaluation.question_types --stage dev          # (선택) dev_question_types.json — 비교표 질문 유형별 집계
uv run python -m app.cli eval-compare --stage dev               # report_dev.md, judge_dev.csv (가림 해제)
```

개발 문항 base · sft 실행은 GPU 가 필요해 Colab 에서 한다. 노트북 · 업로드 스크립트는 `notebooks/yps/`, 순서와 맞출 것은 `notebooks/yps/테스트_규칙.md`.
Colab 실행 폴더를 내려받아 `ARTIFACTS_DIR` 로 지정하면 위의 `eval-sheet` · `eval-compare` 를 그대로 쓴다.

해당 기준 시트 칸: 모델 답을 보기 전에 문항마다 `applies_<기준>` 을 Y(해당) / N(해당 없음)으로 채운다. 판정자 전원이 같은 값을 쓴다.
2차 eval-sheet 가 이 값을 `judge_<stage>_applies.lock.json` 에 잠근다. 잠근 뒤 바꾸면 eval-sheet · eval-compare 가 멈춘다 (합의한 수정이면 lock 을 지우고 eval-sheet 를 다시).
판정자 시트 칸: `applies_<기준>` 은 읽기 전용(고쳐도 무시하고 경고). 답변별 `<라벨>_<기준>` 에 Y/N (해당 없는 기준이면 빈칸).
판정 규칙(뜻이 같으면 충족, 기준별 대조 대상, 기준 1 · 3 경계)은 `criteria.py` 맨 위에 있다. 판정자는 시트를 받기 전에 읽는다.
근거가 입력에 다 들어가지 않은 최종 문항은 `<라벨>_no_evidence` 에 "없다고 답함 / 지어냄 / 맞게 답함" 중 하나.
겹쳐 판정이 다르면 `judge_<stage>_consensus.csv` 의 final 칸에 합의값을 적고 eval-compare 를 다시 실행한다.

## 버전 선택 규칙

배포할 sft 버전은 sft 버전마다 만든 개발 문항 비교표(`report_dev.md`)로 고른다. sft 답을 보기 전에 정한 규칙이다.
자동 참고 숫자(답 모양 절)는 쓰지 않는다. 아래를 위에서부터 보고, 앞 단계에서 같을 때만 다음 단계로 간다.

1. 후보: 비교표가 멈추지 않고 만들어졌고, 판정이 끝나지 않은 문항이 0인 sft 버전.
2. "개선 − (악화 + 호출 실패로 빠진 문항)"이 가장 큰 버전. 공용 base 는 154문항 모두 응답했으므로 호출 실패로 빠진 문항은 sft 쪽 실패다.
3. 악화가 적은 버전.
4. 출력 한도에서 잘린 sft 답이 적은 버전.
5. HF Hub 에 어댑터를 먼저 올린 버전 (어댑터 커밋 시각이 이른 쪽).

2번 값이 가장 큰 버전도 0 이하이면(개발 문항에서 sft 가 base 보다 나아지지 않음) 그래도 위 순서로 고른 버전으로 최종 평가를 한다. 기본 모델이 더 정확해도 문항과 집계로 설명하면 되므로, 개발 문항에서 개선이 없었다는 점을 결과에 밝힌다.

고른 버전과 위 숫자를 결과에 남긴다. 같은 개발 문항으로 고르고 학습 효과도 말하므로 수치가 실제보다 좋게 나올 수 있다는 점을 함께 적는다.

## 확인
```powershell
uv run pytest packages/evaluation          # 이 모듈 테스트
uv run pytest app                   # 계약 적합성·전체 흐름 (머지 전에 꼭)
```
