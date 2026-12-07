"""질문 한 건 처리 (담당: 서비스): LangChain 검색기 → 생성 → 응답. 계약: common.interfaces.QAService

지켜야 할 것
- 사용자는 질문만 보낸다. 정답·평가 정보는 쓰지 않는다
- sources 는 실제로 모델 입력에 들어간 지문(GenerationResult.used_passages) 기준. 쪽은 page(첫 쪽)와 pages(지문이 걸친 쪽 전부 = Passage.all_pages)
- 예상한 실패(common.errors)는 status=error + error_code + 그 HTTP 상태. 예상 못 한 예외는 그대로 올린다(app 이 500 으로 처리)
- 검색 결과가 없으면 모델을 부르지 않고 status=no_context

TODO(service): (선택) 캐시·세션 등
"""

from __future__ import annotations

import logging
import time
import uuid

from common.errors import ProjectError
from common.interfaces import Generator, Retriever, Tracer
from common.types import Passage, QueryRequest, QueryResponse, Source

log = logging.getLogger(__name__)

NO_CONTEXT_ANSWER = "제공된 문서에서 관련 근거를 찾지 못했습니다. 질문을 더 구체적으로 입력해 주세요."
ERROR_ANSWER = "요청을 처리하지 못했습니다."


class SimpleQAService:
    def __init__(self, retriever: Retriever, generator: Generator, tracer: Tracer, version: str, top_k: int) -> None:
        self._retriever, self._generator, self._tracer = retriever, generator, tracer
        self.version, self.top_k = version, top_k

    def answer(self, request: QueryRequest) -> tuple[QueryResponse, int]:
        request_id = uuid.uuid4().hex[:12]
        started = time.perf_counter()
        with self._tracer.span("answer-question", input={"question": request.question},
                               metadata={"request_id": request_id, "model_version": self.version}) as root:
            base = {"request_id": request_id, "model_version": self.version, "trace_id": self._tracer.current_trace_id()}
            generation: dict = {}  # 모델을 불렀을 때만 채운다 (no_context·오류면 비어 있음)
            error: dict = {}  # 예상한 실패일 때만 채운다 → Langfuse 에서 빨간 ERROR 로 보이고 필터할 수 있다
            try:
                docs = self._retriever.as_langchain(self.top_k).invoke(
                    request.question, config={"callbacks": self._tracer.callbacks(), "run_name": "retrieve"})
                passages = [Passage(text=d.page_content, **d.metadata) for d in docs]
                if not passages:
                    resp, status = QueryResponse(status="no_context", answer=NO_CONTEXT_ANSWER, **base), 200
                else:
                    g = self._generator.generate(request.question, passages, self.version, callbacks=self._tracer.callbacks())
                    # LangChain 핸들러는 모를 정보: 입력 한도(MAX_INPUT_TOKENS) 때문에 빠지거나 잘린 지문, 우리 기준 입력 토큰 수
                    generation = {"model_name": g.model_name, "input_tokens": g.input_tokens,
                                  "dropped_passages": g.dropped_passages, "truncated_passages": g.truncated_passages,
                                  "generation_latency_ms": g.latency_ms}
                    resp = QueryResponse(status="answered", answer=g.answer, model_name=g.model_name,
                                         sources=[Source(source=p.source, page=p.page, pages=p.all_pages, chunk_id=p.chunk_id)
                                                  for p in g.used_passages],
                                         **base)
                    status = 200
            except ProjectError as e:
                log.error("request %s 실패 [%s]: %s", request_id, e.code, e)
                resp, status = QueryResponse(status="error", answer=ERROR_ANSWER, error_code=e.code, **base), e.http_status
                error = {"level": "ERROR", "status_message": f"{e.code}: {e}"}  # 사용자 안내 문구가 아닌 실제 원인
            resp.latency_ms = (time.perf_counter() - started) * 1000
            if root is not None:
                # trace 목록에 보이는 output 은 사용자가 받은 답변만. 나머지 응답 정보는 metadata 로
                root.update(output=resp.answer,
                            metadata={"status": resp.status, "error_code": resp.error_code,
                                      "sources": [s.model_dump() for s in resp.sources], "latency_ms": resp.latency_ms,
                                      **generation},
                            **error)
        return resp, status
