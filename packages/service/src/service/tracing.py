"""요청 기록 (담당: 서비스). 계약: common.interfaces.Tracer

NoopTracer  : 기록하지 않는 목업 (시작할 때 경고를 남긴다). 로컬 개발·테스트용
LangfuseTracer: 교안 LLMOps 와 같은 Langfuse v4 방식
  - .env: LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL
  - from langfuse import get_client; from langfuse.langchain import CallbackHandler
  - 시작할 때 auth_check() 가 실패하면 서버를 띄우지 않는다 (기록이 조용히 안 남는 상황 방지)
  - 한 질문의 검색·모델 호출을 하나의 trace 로: start_as_current_observation(name=..., as_type="span")
  - trace 에 모델 버전, 실제 모델 입력, 답변, 처리 시간, 오류를 남긴다 (발제문 STEP 6, 평가표 7)
  - 검색 결과 기록에서 지문 문서 정보의 parquet 출처만 뺀다 (_TraceHandler)
"""

from __future__ import annotations

import logging
import os
from contextlib import nullcontext
from typing import Any

from langchain_core.documents import Document
from langfuse import get_client
from langfuse.langchain import CallbackHandler

log = logging.getLogger(__name__)

_REQUIRED_ENV = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL")


class _TraceHandler(CallbackHandler):
    """검색 결과를 기록할 때 지문 문서 정보의 parquet 출처(metadata.parquet)만 뺀다.
    출처·쪽·본문·점수·doc_type·PDF 정보는 그대로 남긴다.
    parquet 파일 이름에 train·validation 이 들어 있어 평가 문서가 드러나고, 디버깅에는 쓰지 않는다.
    README 에 넣는 trace 캡처에서 평가 데이터를 쓰는 것처럼 보이지 않게 기록에서만 뺀다.
    서비스가 받는 Document 는 그대로라 생성에 넘기는 지문에는 영향이 없다."""

    def on_retriever_end(self, documents, *, run_id, parent_run_id=None, **kwargs):
        documents = [Document(id=d.id, page_content=d.page_content, metadata=_without_parquet(d.metadata)) for d in documents]
        return super().on_retriever_end(documents, run_id=run_id, parent_run_id=parent_run_id, **kwargs)


def _without_parquet(meta: dict) -> dict:
    doc_info = meta.get("metadata")  # Passage.metadata (문서 정보). 없으면 None
    if not isinstance(doc_info, dict) or "parquet" not in doc_info:
        return meta
    return {**meta, "metadata": {k: v for k, v in doc_info.items() if k != "parquet"}}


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
        # 서버 시작 때 한 번만 도는 검사라 common.errors 대신 RuntimeError (실패하면 서버가 뜨지 않는다)
        # 키가 없으면 get_client() 가 비활성 클라이언트를 조용히 돌려주므로 먼저 따로 확인한다
        missing = [k for k in _REQUIRED_ENV if not os.environ.get(k)]
        if missing:
            raise RuntimeError(f"Langfuse 설정이 비어 있습니다: {missing}. 끄려면 LANGFUSE_ENABLED=0")
        self._lf = get_client()
        if not self._lf.auth_check():
            raise RuntimeError("LANGFUSE_AUTH_FAILED: 키와 LANGFUSE_BASE_URL(지역 주소)이 같은 프로젝트인지 확인")

    def span(self, name: str, **kwargs: Any):
        # with 블록 동안 이 span 이 '현재 observation' 이 되어, 안에서 생기는 기록이 모두 자식으로 붙는다
        return self._lf.start_as_current_observation(as_type="span", name=name, **kwargs)

    def callbacks(self) -> list:
        # span 안에서 만들면 LangChain 실행(검색·생성)이 그 span 의 자식으로 붙는다
        # public_key 를 주지 않으면 클라이언트가 여러 개일 때 기록이 조용히 꺼지므로 명시한다
        return [_TraceHandler(public_key=os.environ["LANGFUSE_PUBLIC_KEY"])]

    def current_trace_id(self) -> str | None:
        return self._lf.get_current_trace_id()

    def flush(self) -> None:
        # 기록은 백그라운드에서 모아 보내므로, 서버 종료 전에(app/api.py lifespan) 남은 것을 모두 보낸다
        self._lf.flush()
