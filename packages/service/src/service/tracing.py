"""요청 기록 (담당: 서비스). 계약: common.interfaces.Tracer

NoopTracer  : 기록하지 않는 목업 (시작할 때 경고를 남긴다). 로컬 개발·테스트용
LangfuseTracer: TODO(service). 교안 LLMOps 와 같은 Langfuse v4 방식으로 구현한다
  - .env: LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST
  - from langfuse import get_client; from langfuse.langchain import CallbackHandler
  - 시작할 때 auth_check() 가 실패하면 서버를 띄우지 않는다 (기록이 조용히 안 남는 상황 방지)
  - 한 질문의 검색·모델 호출을 하나의 trace 로: start_as_current_observation(name=..., as_type="span")
  - trace 에 모델 버전, 실제 모델 입력, 답변, 처리 시간, 오류를 남긴다 (발제문 STEP 6, 평가표 7)
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from typing import Any

log = logging.getLogger(__name__)


class NoopTracer:
    enabled = False

    def __init__(self) -> None:
        log.warning("요청 기록(Langfuse)이 꺼져 있습니다. 시연 전에 LangfuseTracer 를 켜야 합니다")

    def span(self, name: str, **kwargs: Any):
        return nullcontext(None)

    def callbacks(self) -> list:
        return []

    def current_trace_id(self) -> str | None:
        return None

    def flush(self) -> None:
        pass


class LangfuseTracer:
    enabled = True

    def __init__(self) -> None:
        raise NotImplementedError("TODO(service): LangfuseTracer")

    def span(self, name: str, **kwargs: Any):
        raise NotImplementedError

    def callbacks(self) -> list:
        raise NotImplementedError

    def current_trace_id(self) -> str | None:
        raise NotImplementedError

    def flush(self) -> None:
        raise NotImplementedError
