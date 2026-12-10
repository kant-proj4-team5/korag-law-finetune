# CLAUDE.md — service (백엔드 서비스)

담당: 강승규. 루트 `CLAUDE.md` 를 먼저 읽는다. 이 폴더 밖은 고치지 않는다 (`common` · `app` 은 공동 담당으로 함께 본다).

## 역할

FastAPI 로 질문을 받아 검색 → 생성 체인을 실행하고 답변과 근거를 돌려준다. 한 요청 전체를 Langfuse trace 하나로 남긴다.
목업을 먼저 만들어 다른 모듈이 실제 구현 전에도 조립 · 시연(STEP 2)할 수 있게 한다.

## 지킬 것

- 사용자는 **질문만** 입력한다. 응답에는 답변, 근거 지문의 출처(문서명 · 쪽: 첫 쪽 `page` 와 지문이 걸친 쪽 전부 `pages`), 호출한 모델 버전, 처리 시간을 담는다.
- Langfuse: 한 질문 = 한 trace. 그 안에서 검색 지문, 최종 모델 입력, 모델 버전, 실제 응답, 처리 시간, 오류 여부를 확인할 수 있어야 한다. 대표 요청의 trace 링크 · 캡처는 README 에 들어간다.
- 입력 오류(빈 질문 · 너무 긴 질문 → 4xx)와 호출 실패(검색 실패 · Endpoint 실패 → 5xx)를 구분한다. 어디까지 성공했는지 응답과 trace 에 남긴다.
- 응답의 출처가 실제로 모델에 보낸 지문과 같은지 확인한다.
- 설정은 환경변수: `MODEL_VERSION`(mock · base · sft · dpo), `HF_TOKEN`(teamNN-call), `BASE_ENDPOINT_URL` · `BASE_MODEL_NAME`(`qwen3-14b-base`), `SFT_ENDPOINT_URL` · `SFT_MODEL_NAME`(배포 후 튜터 회신 값), `LANGFUSE_ENABLED` · `LANGFUSE_PUBLIC_KEY` · `LANGFUSE_SECRET_KEY` · `LANGFUSE_BASE_URL`. 목록은 `.env.example` 에만 적는다.
- 학습 모델 배포 후에는 `SFT_*` 값을 채우고 `MODEL_VERSION=sft` 로 바꿔 같은 경로로 시연한다 (STEP 6).
- 목업은 `common` 인터페이스를 그대로 만족해야 한다. 인터페이스가 바뀌면 목업부터 고친다.

## 끝내기 전에

`uv run pytest packages/service`, `uv run pytest app`, `python .github/scripts/import_lint.py` 를 돌리고, `/docs` 에서 질문 한 건을 보냈을 때의 응답과 trace 확인 결과를 보고한다.
