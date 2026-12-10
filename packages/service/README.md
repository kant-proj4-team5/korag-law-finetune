# service — 4. 백엔드 서비스

**범위**: FastAPI, 체인, Langfuse, 오류 처리

**지켜야 할 약속 (계약)**: `common.interfaces.QAService` — answer(QueryRequest) → (QueryResponse, HTTP 상태), `Tracer`, HTTP `POST /query`·`GET /health`
진입점: `src/service/__init__.py` 의 `create_*()` (app/ 만 부름). 형식·규칙은 `packages/common` 과 `contracts/contract.json`.

## 자유롭게 바꿔도 되는 것
**예외 (계약)**: `src/service/__init__.py` 의 `create_*()` 시그니처, `src/service/router.py` (HTTP 경로·응답 설명), 이 패키지가 지키는 `common.interfaces` 의 약속. 바꾸면 `contracts/contract.json` 이 달라져 계약 변경 PR 이 필요하다 (계약만 담은 작은 PR, `common` · `app` 담당 승인. 브랜치 접두어는 CLAUDE.md 규칙대로 `feat/` 등).

그 밖에 이 패키지 안의 모든 것: 구현 파일, 새 파일, 설정 값, 테스트(`tests/`), 이 문서. 라이브러리 추가는 이 패키지 `pyproject.toml` 에 넣고 `chore/` 작은 PR 로.

## 할 일
- [x] `src/service/tracing.py` 의 `LangfuseTracer` 구현 (교안 LLMOps v4 방식, 검색 기록에서 parquet 출처는 뺌. #30)
- [x] `src/service/qa.py`: trace 에 모델 버전·실제 입력·답변·처리 시간·오류가 남도록 보강 (#30)
- [x] `src/service/__init__.py` 의 `create_tracer()`: `enabled=True` 면 `LangfuseTracer` (#30)
- [x] `src/service/qa.py`: 응답 출처에 지문이 걸친 쪽 전부(`Source.pages` = `Passage.all_pages`)를 넣는다 (계약 #42)

## 확인
```powershell
uv run pytest packages/service          # 이 모듈 테스트
uv run pytest app                   # 계약 적합성·전체 흐름 (머지 전에 꼭)
```
