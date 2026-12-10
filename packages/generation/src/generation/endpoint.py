"""튜터 Endpoint 호출 (담당: 생성). 기본 모델(STEP 1·2)과 팀 모델(STEP 6) 모두 여기로 부른다.

튜터 예제(student-fastapi/app.py)와 같은 요청을 보낸다:
  POST {ENDPOINT_URL}/v1/chat/completions   헤더 Authorization: Bearer {HF_TOKEN}   (팀 호출 토큰 teamNN-call)
  body: model={모델명}, messages=[system, user], chat_template_kwargs={"enable_thinking": False},
        max_tokens=MAX_NEW_TOKENS(512), temperature=0, top_p=1, top_k=-1, repetition_penalty=1, seed=42
  .env: HF_TOKEN, BASE_ENDPOINT_URL / BASE_MODEL_NAME(qwen3-14b-base), SFT_ENDPOINT_URL / SFT_MODEL_NAME (튜터 배포 회신)
  응답 상태: 503·429 준비 중(첫 요청은 약 5분), 409 팀 모델 미배포, 400·413·422 요청·길이 오류, 403 토큰·모델명

Langfuse 에 모델 입력·출력이 남도록 LangChain ChatOpenAI(OpenAI 호환, base_url={URL}/v1)로 보낸다.
모든 버전(base·sft·dpo)에 같은 생성 설정(GENERATION_CONFIG)을 쓴다.

call_endpoint 는 재시도하지 않는다 (실패를 그대로 올린다). 잠든 Endpoint 는 warmup_endpoint 가 깨우며, 기다린 횟수를 로그에 남긴다.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass

import openai
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from common.constants import MAX_NEW_TOKENS
from common.errors import (
    InputTooLongError,
    ModelCallError,
    ModelConfigError,
    ModelNotReadyError,
    ModelTimeoutError,
    OutputInvalidError,
    ProjectError,
)

log = logging.getLogger(__name__)

# 두 모델 비교의 전제: 버전과 상관없이 이 설정 하나만 쓴다.
# max_tokens 는 extra_body 로 보낸다: ChatOpenAI 의 max_tokens 인자는 max_completion_tokens 로 바뀌어 나가는데,
# 튜터 예제는 max_tokens 를 쓰므로 같은 이름을 그대로 보낸다.
GENERATION_CONFIG = {
    "temperature": 0.0,
    "top_p": 1.0,
    "seed": 42,
    "extra_body": {"max_tokens": MAX_NEW_TOKENS, "chat_template_kwargs": {"enable_thinking": False},
                   "top_k": -1, "repetition_penalty": 1.0},
}
REQUEST_TIMEOUT_S = 120.0  # 생성 한 번 (최대 MAX_NEW_TOKENS 토큰) 의 최대 대기 시간
WARMUP_TIMEOUT_S = 600.0  # 첫 요청은 약 5분 걸린다 (튜터 안내)
WARMUP_INTERVAL_S = 15.0

_ENV_PREFIX = {"base": "BASE", "sft": "SFT", "dpo": "DPO"}
_ROLE = {"system": SystemMessage, "user": HumanMessage}


@dataclass(frozen=True)
class EndpointConfig:
    version: str
    url: str
    model_name: str
    token: str


def load_config(version: str) -> EndpointConfig:
    """환경변수에서 Endpoint 설정을 읽는다. 비어 있으면 ModelConfigError (기본값으로 대체하지 않는다).
    값의 앞뒤 공백 · 줄바꿈은 지운다 (토큰을 복사할 때 줄바꿈이 붙으면 HTTP 헤더를 만들 수 없다)."""
    prefix = _ENV_PREFIX.get(version)
    if prefix is None:
        raise ModelConfigError(f"Endpoint 를 부를 수 없는 version 입니다: {version!r} (base · sft · dpo 중 하나)")
    names = {"url": f"{prefix}_ENDPOINT_URL", "model_name": f"{prefix}_MODEL_NAME", "token": "HF_TOKEN"}
    values = {k: os.environ.get(v, "").strip() for k, v in names.items()}
    missing = [names[k] for k, v in values.items() if not v]
    if missing:
        raise ModelConfigError(f"{version} Endpoint 설정이 비어 있습니다: {', '.join(missing)} (.env 를 확인하세요)")
    url = values["url"].rstrip("/").removesuffix("/v1")  # 주소만 적는 것이 기본. /v1 까지 적어도 한 번만 붙인다
    return EndpointConfig(version, url, values["model_name"], values["token"])


def _http_client():
    """테스트에서 가짜 전송(httpx.MockTransport)으로 바꿔 끼우는 자리. 기본값 None 은 openai 기본 클라이언트."""
    return None


def _make_llm(cfg: EndpointConfig, *, max_tokens: int = MAX_NEW_TOKENS) -> ChatOpenAI:
    params = {**GENERATION_CONFIG, "extra_body": {**GENERATION_CONFIG["extra_body"], "max_tokens": max_tokens}}
    return ChatOpenAI(base_url=f"{cfg.url}/v1", api_key=cfg.token, model=cfg.model_name,
                      timeout=REQUEST_TIMEOUT_S, max_retries=0, http_client=_http_client(), **params)


def _to_lc(messages: list[dict]) -> list[BaseMessage]:
    try:
        return [_ROLE[m["role"]](content=m["content"]) for m in messages]
    except KeyError as e:
        raise ModelCallError(f"지원하지 않는 메시지 형식입니다: {e} (role 은 system · user)") from e


def _translate(e: Exception, cfg: EndpointConfig) -> ProjectError:
    """openai 예외 → 팀 공통 예외. 서버 메시지를 그대로 붙인다."""
    where = f"{cfg.version} Endpoint ({cfg.model_name})"
    if isinstance(e, openai.APITimeoutError):
        return ModelTimeoutError(f"{where} 응답 시간 초과 ({REQUEST_TIMEOUT_S:.0f}초)")
    if isinstance(e, openai.APIConnectionError):
        return ModelCallError(f"{where} 연결 실패: {e}")
    if isinstance(e, openai.APIStatusError):
        status, body = e.status_code, e.message
        if status in (503, 429):
            return ModelNotReadyError(f"{where} 준비 중 ({status}). 첫 요청은 약 5분 걸립니다: {body}")
        if status == 409:
            return ModelNotReadyError(f"{where} 모델이 아직 배포되지 않았습니다 (409): {body}")
        if status == 413:
            return InputTooLongError(f"{where} 입력이 너무 깁니다 (413): {body}")
        if status in (401, 403):
            return ModelCallError(f"{where} 인증 실패 ({status}). HF_TOKEN(teamNN-call)과 모델명을 확인하세요: {body}")
        return ModelCallError(f"{where} 호출 실패 ({status}): {body}")
    return ModelCallError(f"{where} 호출 실패: {type(e).__name__}: {e}")


def _check_output(msg, cfg: EndpointConfig) -> str:
    text = msg.content if isinstance(msg.content, str) else ""
    finish = (msg.response_metadata or {}).get("finish_reason")
    if "<think>" in text or "</think>" in text:
        raise OutputInvalidError(f"{cfg.version} 답변에 <think> 가 남아 있습니다 (enable_thinking=False 가 적용되지 않음)")
    if finish != "stop":
        raise OutputInvalidError(f"{cfg.version} 답변이 끝나지 않았습니다 (finish_reason={finish!r}, 최대 {MAX_NEW_TOKENS}토큰)")
    if not text.strip():
        raise OutputInvalidError(f"{cfg.version} 모델이 빈 답변을 돌려줬습니다")
    return text.strip()


def call_endpoint(version: str, messages: list[dict], *, callbacks: list | None = None) -> tuple[str, str]:
    """(모델 답변, 실제 호출한 모델명). 실패는 common.errors 예외로 올린다 (재시도하지 않음)."""
    cfg = load_config(version)
    llm = _make_llm(cfg)
    try:
        msg = llm.invoke(_to_lc(messages), config={"callbacks": callbacks or [], "run_name": f"generate:{version}"})
    except openai.OpenAIError as e:
        raise _translate(e, cfg) from e
    answer = _check_output(msg, cfg)
    return answer, (msg.response_metadata or {}).get("model_name") or cfg.model_name


def warmup_endpoint(version: str, *, timeout_s: float = WARMUP_TIMEOUT_S, interval_s: float = WARMUP_INTERVAL_S) -> None:
    """잠든 Endpoint 를 깨운다. 503·429 는 interval_s 마다 다시 묻고, timeout_s 를 넘기면 ModelNotReadyError.
    409(미배포) · 인증 오류 등은 기다려도 풀리지 않으므로 바로 올린다."""
    cfg = load_config(version)
    llm = _make_llm(cfg, max_tokens=1)
    ping = [HumanMessage(content="안녕")]
    started, attempt = time.monotonic(), 0
    while True:
        attempt += 1
        try:
            llm.invoke(ping)
            log.info("%s Endpoint 준비 완료 (시도 %d회, %.0f초)", version, attempt, time.monotonic() - started)
            return
        except openai.OpenAIError as e:
            err = _translate(e, cfg)
            status = getattr(e, "status_code", None)
            if not (isinstance(err, ModelNotReadyError) and status in (503, 429)):
                raise err from e
            elapsed = time.monotonic() - started
            if elapsed + interval_s > timeout_s:
                raise ModelNotReadyError(f"{version} Endpoint 가 {elapsed:.0f}초 동안 준비되지 않았습니다 (시도 {attempt}회): {err}") from e
            log.warning("%s Endpoint 준비 중 (%s). %.0f초 뒤 다시 시도 (시도 %d회, 경과 %.0f초)",
                        version, status, interval_s, attempt, elapsed)
            time.sleep(interval_s)
