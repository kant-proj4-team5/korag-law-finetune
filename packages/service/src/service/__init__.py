"""서비스 모듈 진입점. app/ 만 이 함수들을 부른다."""

from common.interfaces import Generator, QAService, Retriever, Tracer

from .qa import SimpleQAService
from .router import create_router
from .tracing import LangfuseTracer, NoopTracer


def create_tracer(enabled: bool) -> Tracer:
    # enabled=True 면 LangfuseTracer (TODO(service): tracing.py 에서 구현), False 면 기록하지 않는 NoopTracer
    if enabled:
        return LangfuseTracer()
    return NoopTracer()


def create_qa_service(retriever: Retriever, generator: Generator, tracer: Tracer, version: str, top_k: int) -> QAService:
    return SimpleQAService(retriever, generator, tracer, version, top_k)


__all__ = ["LangfuseTracer", "NoopTracer", "SimpleQAService", "create_qa_service", "create_router", "create_tracer"]
