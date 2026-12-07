"""튜터 Endpoint 호출 (담당: 생성). 기본 모델(STEP 1·2)과 팀 모델(STEP 6) 모두 여기로 부른다.

튜터 예제(student-fastapi/app.py)와 같은 요청을 보낸다:
  POST {ENDPOINT_URL}/v1/chat/completions   헤더 Authorization: Bearer {HF_TOKEN}   (팀 호출 토큰 teamNN-call)
  body: model={모델명}, messages=[system, user], chat_template_kwargs={"enable_thinking": False},
        max_tokens=MAX_NEW_TOKENS(512), temperature=0, top_p=1, top_k=-1, repetition_penalty=1, seed=42
  .env: HF_TOKEN, BASE_ENDPOINT_URL / BASE_MODEL_NAME(qwen3-14b-base), SFT_ENDPOINT_URL / SFT_MODEL_NAME (튜터 배포 회신)
  응답 상태: 503·429 준비 중(첫 요청은 약 5분), 409 팀 모델 미배포, 400·413·422 요청·길이 오류, 403 토큰·모델명

Langfuse 에 모델 입력·출력이 남도록 LangChain ChatOpenAI(OpenAI 호환, base_url={URL}/v1)로 보내는 것을 권장한다.
모든 버전(base·sft·dpo)에 같은 생성 설정을 쓴다.

구현할 때 지킬 것 (조용히 넘어가지 않기)
- 설정이 비어 있으면 ModelConfigError, 상태코드는 common.errors 의 알맞은 예외로 바꾼다 (서버 메시지 포함)
- 답변에 <think> 가 남거나, finish_reason 이 stop 이 아니거나(MAX_NEW_TOKENS 에서 끊김), 빈 답이면 OutputInvalidError
- 재시도를 숨기지 않는다 (재시도하면 로그에 남긴다)
"""

from __future__ import annotations


def call_endpoint(version: str, messages: list[dict], *, callbacks: list | None = None) -> tuple[str, str]:
    """(모델 답변, 실제 호출한 모델명). TODO(generation)"""
    raise NotImplementedError(f"TODO(generation): Endpoint 호출 ({version}). 개발 중에는 version='mock' 을 쓴다")


def warmup_endpoint(version: str) -> None:
    """잠든 Endpoint 깨우기 (첫 요청 503). TODO(generation)"""
    raise NotImplementedError(f"TODO(generation): Endpoint 깨우기 ({version})")
