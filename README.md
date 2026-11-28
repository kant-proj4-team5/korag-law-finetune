# KoRAG 법률 파인튜닝 RAG

법령 문서(KoRAG 법률)로 Qwen3-14B 를 파인튜닝하고, 질문하면 근거 조항을 찾아 답과 출처를 돌려주는 질의응답 서비스입니다.
실전 프로젝트 (4) Fine-tuning, 팀 5.

> 진행 중인 프로젝트입니다. 작업은 `dev` 브랜치에서 하고, 완성된 결과를 `main` 에 반영합니다.

## 팀

| 모듈 | 담당 |
|---|---|
| 데이터 파이프라인 | 이정원 |
| 검색 | 최선영 |
| 답변 생성 | 최완위 |
| 백엔드 서비스 | 강승규 |
| 평가 | 윤필수 (보조 이정원) |

## 작업 방식

- `main`: 제출용. `dev` → `main` PR 로만 바뀝니다.
- `dev`: 통합 브랜치 (기본 브랜치). 각자 `feat/<모듈>-<설명>` 브랜치에서 작업하고 PR 로 머지합니다.
- PR 은 작성자 외 팀원 1명이 확인한 뒤 머지합니다.

자세한 규칙은 `dev` 브랜치의 `CLAUDE.md` 를 봅니다.

## 구조 (목업)

```
packages/
├── common/       계약: 타입 · 인터페이스 · 오류 · 수업 상수 · 필수 규칙 검사 (구현 없음, 표준 라이브러리 + pydantic 만)
├── data/         데이터 파이프라인   목업: 가상 고정 데이터     / 구현: korag.py
├── retrieval/    검색               목업: 단어 일치 검색        / 구현: bm25.py
├── generation/   답변 생성          목업: mock 모델             / 구현: prompt · context · endpoint.py, finetune/checks.py
├── service/      백엔드 서비스      목업: 기록 끄기(Noop)       / 구현: tracing.py(Langfuse), qa.py
└── evaluation/   평가               목업: 단순 실행 · 시트 · 비교 / 구현: criteria.py, evaluator.py
app/              조립만: API · CLI · 결과물 점검 · 전체 흐름 테스트 (모듈을 아는 유일한 곳)
notebooks/        Colab 파인튜닝 노트북 (SFT 필수, DPO 선택)
contracts/        contract.json (계약, scripts/build_contract.py 로 자동 생성)
docs/             contract_guide.html (모듈별 계약 설명)
```

각 패키지의 `README.md` 에 담당 범위, 지킬 약속, 할 일(TODO)이 있습니다. 모듈은 자기 패키지 `__init__.py` 의 `create_*()` 가 돌려주는 객체만 실제 구현으로 바꿉니다.
조용히 넘어가는 오류 금지: 실패는 `common.errors` 예외로 올리고, `except: pass` · 실패 시 기본값 대체 · 빈 값 몰래 반환을 하지 않습니다.

## 실행

```powershell
$env:PYTHONUTF8=1                                    # (Windows) 한글 출력 깨짐 방지
uv sync                                              # 의존성 설치 (workspace 전체)
copy .env.example .env                               # 값 채우기
uv run pytest                                        # 테스트 (계약·규칙·전체 흐름·모듈)
uv run uvicorn app.api:create_app --factory --reload # http://127.0.0.1:8000/docs
uv run python -m app.cli check-deliverables          # 발제문 결과물 점검 (진행 상황표)
uv run python scripts/build_contract.py              # 계약 파일·뷰어 다시 만들기 (계약 변경 PR 에서)
```

## 발제문 STEP 과 명령

| STEP | 할 일 | 명령 / 위치 | 담당 |
|---|---|---|---|
| 1 | 개발 문항에 기본 모델 답변 기록, 판정 기준 2개 이상 | `app.cli eval-run --stage dev --version base` → `eval-sheet` | 평가·생성 |
| 2 | FastAPI 로 기본 모델 호출 | `MODEL_VERSION=base` → `/docs` | 서비스·생성 |
| 3 | SFT, 선호쌍 3쌍 이상 | `app.cli build-sft-data` → `notebooks/sft_colab.ipynb`, `packages/data/preference_pairs.jsonl` | 생성·데이터 |
| 4 | 같은 질문·원문으로 학습 전후 비교, 제출·복원 | `eval-run --stage dev --version sft` → `eval-compare`, 노트북 8)·복원 셀 | 평가·생성 |
| 5 | RAG 최종 평가 (검색 한 번, 같은 지문·순서), 20문항 이상 직접 대조 | `eval-run --stage final --version base/sft` → `eval-sheet` → `eval-compare` | 평가 |
| 6 | 학습 모델 서비스 시연 + Langfuse | `MODEL_VERSION=sft`, `LANGFUSE_ENABLED=1` → `/docs` | 서비스 |

## 수업 공통 조건 (튜터 안내, `packages/common/src/common/constants.py`)

| 항목 | 값 |
|---|---|
| 기본 모델 | `unsloth/Qwen3-14B-unsloth-bnb-4bit` @ `46105e245750aad3be7fd1d81c21cb03a0e438ed` |
| Endpoint 한도 | 입력+출력 2,048토큰, 출력 256 → 입력 최대 1,792 |
| LoRA | r ≤ 16 (넘기려면 튜터 확인) |
| 제출 | `aicampusLLM/teamNN` 개인 브랜치 → 40자리 SHA → 새 Colab 복원 → 튜터 배포 요청 |
| 토큰 | `teamNN-call` → `.env` 의 `HF_TOKEN` / `teamNN-upload` → Colab 보안 비밀 `HF_UPLOAD_TOKEN` |

## 결과물 (발표 전 채우기)

- 학습 모델: Hub 제출 커밋 링크 — TODO
- 대표 질문의 Langfuse trace 링크 — TODO
- 개발 비교표 / 최종 비교표 — `artifacts/eval/report_*.md` 를 옮겨 적기
- 선호쌍 3쌍 이상 — `packages/data/preference_pairs.jsonl`
