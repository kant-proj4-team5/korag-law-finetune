# KoRAG 법률 파인튜닝 RAG

법령 문서(KoRAG 법률)로 Qwen3-14B 를 파인튜닝하고, 질문하면 근거 조항을 찾아 답과 출처를 돌려주는 질의응답 서비스입니다.
실전 프로젝트 (4) Fine-tuning, 팀 5.

서비스 대상: 규제 · 인허가 법령의 조건을 확인하려는 사업자 · 민원인과, 그 민원을 처리하는 담당 공무원(중앙부처 · 지방자치단체)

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

## 구조

```
packages/
├── common/       계약: 타입 · 인터페이스 · 오류 · 수업 상수 · 필수 규칙 검사 (구현 없음, 표준 라이브러리 + pydantic 만)
├── data/         데이터 파이프라인   korag.py (목업: mock/ 가상 고정 데이터)
├── retrieval/    검색               bm25.py · vector.py · rerank.py, 청크 chunking.py (목업: mock/ 단어 일치 검색)
├── generation/   답변 생성          prompt.py · context.py · generator.py · endpoint.py, finetune/checks.py (목업: MODEL_VERSION=mock)
├── service/      백엔드 서비스      qa.py · router.py · tracing.py (Langfuse, 끄면 Noop)
└── evaluation/   평가               evaluator.py · criteria.py, run/ · judge/ · report/ · search/, pipeline.py
app/              조립만: API · CLI · 결과물 점검 · 전체 흐름 테스트 (모듈을 아는 유일한 곳)
notebooks/        Colab 노트북: SFT(sft_colab) · DPO(선택) · 프롬프트 튜닝 · 학습 전후 테스트(yps/)
contracts/        contract.json (계약, scripts/build_contract.py 로 자동 생성)
docs/             계약 설명(contract_guide.html) · 검색 흐름(retrieval_pipeline.html) · 프롬프트 A/B · Qdrant 전달 메모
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

### Docker 로 실행 (uv · 파이썬 설치 없이 같은 환경)

Docker Desktop 만 있으면 됩니다. 이미지가 `uv.lock` 그대로 설치하고 파이썬 3.11 (Linux) 로 고정돼 있어서 팀원 모두 같은 환경이 됩니다.

```powershell
copy .env.example .env                 # 처음 한 번 (macOS 는 cp). 없어도 mock 모드로 뜹니다
docker compose up --build              # http://localhost:8000/docs  (처음엔 이미지를 만드느라 몇 분 걸립니다)
docker compose up --build --watch      # 위와 같고, 코드를 고치면 컨테이너에 바로 반영합니다
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build   # (선택) 검색을 NVIDIA GPU 로, 아래 참고
docker compose run --rm api pytest     # 테스트 (CI 와 같은 환경)
docker compose run --rm api python -m app.cli check-deliverables   # 그 밖의 명령도 같은 방식으로
docker compose down                    # 중지
```

- 산출물은 호스트의 `artifacts/` 에 그대로 남습니다 (컨테이너와 공유).
- `.env` 를 고치면 `docker compose up -d` 로 다시 띄웁니다. `.env` 값 뒤에는 주석(`#`)을 붙이지 않습니다.
- api(8000)와 벡터 검색용 Qdrant(6333, `docker compose --profile qdrant up` 일 때만 뜸)는 내 PC 에서만 열립니다 (`127.0.0.1`, Qdrant 는 `::1` 도). 같은 네트워크의 다른 기기에서 시연 화면을 열어야 하면 `docker-compose.yml` 의 api `ports` 를 바꿉니다.
- 의존성(`pyproject.toml` · `uv.lock`)이 바뀌면 `--build` 로 이미지를 다시 만듭니다 (`--watch` 는 자동으로 합니다).
- 에디터 자동완성이 필요하면 로컬에서도 `uv sync` 를 해 둡니다. 컨테이너 안 패키지는 에디터가 보지 못합니다.
- api 는 처음 뜰 때 Hugging Face 에서 토크나이저를 한 번 내려받습니다 (네트워크 필요). 벡터 검색 · 리랭커를 켜면 검색 모델(KURE)도 처음 한 번 받습니다.
- GPU(선택): NVIDIA GPU PC 는 `docker-compose.gpu.yml` 을 덧씌우면 검색(임베딩 · 리랭커)이 GPU 로 돕니다 (Windows 11 + Docker Desktop 에서 확인). 늘 GPU 를 쓰려면 `.env` 에 `COMPOSE_FILE=docker-compose.yml;docker-compose.gpu.yml` 을 넣습니다 (macOS · Linux 는 `;` 대신 `:`). torch 가 GPU 판이라 이미지가 약 14GB 이고 처음 빌드가 오래 걸립니다.
  - 개발 20문항, 벡터 · 리랭커를 켠 검색 시간 중앙값은 CPU 3.8초 → GPU 0.25초였습니다 (RTX 5060 Laptop, 2026-12-10). GPU 는 질문 임베딩 값이 아주 조금 달라 벡터 후보 10위 안팎이 바뀔 수 있고, 20문항 중 1문항은 그 때문에 2 · 3위 지문이 달랐습니다.
- PR 을 올리면 `docker` 검사가 이미지 빌드 · 컨테이너 안 테스트 · 서버 기동(`/health`)을 확인합니다. 실패하면 같은 명령(`docker compose build`, `docker compose run --rm api pytest`, `docker compose up`)으로 로컬에서 재현합니다.

## 발제문 STEP 과 명령

| STEP | 할 일 | 명령 / 위치 | 담당 |
|---|---|---|---|
| 1 | 개발 문항에 기본 모델 답변 기록, 판정 기준 2개 이상 | `notebooks/yps` (Colab) → `evaluation.pipeline` (`packages/evaluation/README.md`) | 평가·생성 |
| 2 | FastAPI 로 기본 모델 호출 | `MODEL_VERSION=base` → `/docs` | 서비스·생성 |
| 3 | SFT, 선호쌍 3쌍 이상 | `notebooks/yps/finetune_colab.ipynb` 또는 `app.cli build-sft-data` → `notebooks/sft_colab.ipynb`, `packages/data/preference_pairs.jsonl` | 생성·데이터 |
| 4 | 같은 질문·원문으로 학습 전후 비교, 제출·복원 | `notebooks/yps` → `evaluation.pipeline`, 노트북의 업로드 · 복원 셀 | 평가·생성 |
| 5 | RAG 최종 평가 (검색 한 번, 같은 지문·순서), 20문항 이상 직접 대조 | `eval-run --stage final --version base/sft` → `eval-sheet` → `eval-compare` | 평가 |
| 6 | 학습 모델 서비스 시연 + Langfuse | `MODEL_VERSION=sft`, `LANGFUSE_ENABLED=1` → `/docs` | 서비스 |

## 수업 공통 조건 (튜터 안내, `packages/common/src/common/constants.py`)

| 항목 | 값 |
|---|---|
| 기본 모델 | `unsloth/Qwen3-14B-unsloth-bnb-4bit` @ `46105e245750aad3be7fd1d81c21cb03a0e438ed` |
| 토큰 한도 | 입력+출력 3,072토큰, 출력 512 → 입력 최대 2,560 (튜터 Endpoint 최대 4,096 안에서 팀이 정함, 2026-12-03. 원본 `common.constants`) |
| LoRA | r ≤ 16 (넘기려면 튜터 확인) |
| 제출 | `aicampusLLM/teamNN` 개인 브랜치 → 40자리 SHA → 새 Colab 복원 → 튜터 배포 요청 |
| 토큰 | `teamNN-call` → `.env` 의 `HF_TOKEN` / `teamNN-upload` → Colab 보안 비밀 `HF_UPLOAD_TOKEN` |

## 결과물 (발표 전 채우기)

- 학습 모델: Hub 제출 커밋 링크 — TODO
- 대표 질문의 Langfuse trace 링크 — [ac261086](https://us.cloud.langfuse.com/project/cmx1ehtvb01soad0ez1lfe6r6/traces/ac261086bdc1b0bc5decbed712a4bf71) (Langfuse 프로젝트 멤버만 열림, 캡처는 아래)
- 개발 비교표 / 최종 비교표 — `artifacts/eval/report_*.md` 를 옮겨 적기
- 선호쌍 3쌍 이상 — `packages/data/preference_pairs.jsonl`

### 대표 질문 1건의 Langfuse 기록

- 질문: 자본시장과 금융투자업에 관한 법률에서 투자매매업은 무엇을 말하나요?
- 결과: sft 모델이 제6조제2항의 정의로 답했습니다. 검색 0.46초 · 생성 5.18초 · 전체 5.64초 (2026-12-10, 검색은 GPU)
- 서비스 코드: `POST /query` [router.py](packages/service/src/service/router.py) → [qa.py](packages/service/src/service/qa.py) `SimpleQAService.answer` → 기록 [tracing.py](packages/service/src/service/tracing.py) `LangfuseTracer`

![대표 질문의 Langfuse trace: retrieve · generate:sft 두 단계와 질문 · 답](docs/images/langfuse_trace_ac261086.png)
