# CLAUDE.md — generation (답변 생성)

담당: 최완위. 루트 `CLAUDE.md` 를 먼저 읽는다. 이 폴더 밖은 고치지 않는다.

## 역할

질문과 검색 지문으로 모델 입력을 조립하고(Context Engineering), 프롬프트 템플릿을 채워(Prompt Engineering) 튜터가 배포한 Endpoint 를 호출한다.

## 지킬 것

- 입력 한도: 총 3,072토큰 중 답변 512토큰을 남긴다 → **지시문 + 질문 + 지문 ≤ 2,560토큰** (값의 원본은 `common.constants`, 2026-12-03 변경). Qwen3-14B 토크나이저로 센다.
- 프롬프트는 부르는 쪽이 고른다: `gold=True` = A(지정 원문 쪽), 기본 `gold=False` = B(검색 지문 · SFT gold_chunks). 지문의 score·rank 로 추측하지 않는다.
- 지시문(프롬프트 A·B)은 2026-12-07 튜닝 결과 지금 문구(R0)로 확정했다 (`docs/prompt_tuning_ab.md`). SFT 학습 데이터를 만든 뒤에는 바꾸지 않는다. 바꾸면 학습 전후 비교를 처음부터 다시 돌린다.
- 지문을 어떤 순서로 어디까지 넣었는지 결과에 남긴다: 실제로 넣은 지문 id · 순서 · 잘린 여부, 완성된 최종 입력 원문. 평가가 "입력 구성 중 근거 누락"을 판정하는 근거다.
- 줄일 때는 답의 근거가 되는 조항 · 문장을 남긴다. 잘라야 하면 무엇이 빠졌는지 기록한다.
- 템플릿은 LangChain `PromptTemplate` 또는 `ChatPromptTemplate`. 기본 모델과 학습 모델에 **같은 템플릿 · 같은 생성 설정**을 쓴다.
- 학습 노트북이 SFT 에 쓴 지시문 · 채팅 형식과 서비스 템플릿이 어긋나지 않는지 확인한다. 다르면 학습 효과가 서비스에서 안 보일 수 있다.
- Endpoint 주소 · 모델명 · 토큰은 환경변수로 받는다 (`HF_TOKEN` = teamNN-call 값, `BASE_ENDPOINT_URL` · `BASE_MODEL_NAME`, `SFT_ENDPOINT_URL` · `SFT_MODEL_NAME`. 목록 원본은 `.env.example`). 코드에 적지 않는다.
- 호출 실패(네트워크 · 시간 초과 · 4xx/5xx)와 빈 답을 구분해 돌려준다. 재시도했다면 횟수와 결과를 남긴다.
- 프롬프트 예시(few-shot)에 최종 평가 문항을 쓰지 않는다.

## 끝내기 전에

`uv run pytest packages/generation`, `python .github/scripts/import_lint.py` 를 돌리고, 개발 문항 하나의 최종 입력 토큰 수와 실제 응답을 보고한다.
