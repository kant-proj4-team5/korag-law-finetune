"""서비스 모듈 테스트 (담당: 서비스). 자유롭게 추가한다."""

import json

import pytest

from service import NoopTracer, create_tracer


def test_tracing_off_is_noop_with_warning(caplog):
    t = create_tracer(False)
    assert isinstance(t, NoopTracer) and t.enabled is False and t.current_trace_id() is None
    assert "꺼져" in caplog.text


def test_tracing_on_without_keys_fails(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")
    with pytest.raises(RuntimeError, match="LANGFUSE_PUBLIC_KEY"):
        create_tracer(True)


def test_tracing_on_auth_failed(monkeypatch):
    for k in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL"):
        monkeypatch.setenv(k, "x")

    class _AuthFails:
        def auth_check(self):
            return False

    monkeypatch.setattr("service.tracing.get_client", lambda: _AuthFails())
    with pytest.raises(RuntimeError, match="LANGFUSE_AUTH_FAILED"):
        create_tracer(True)


@pytest.fixture
def memory_tracer(monkeypatch, request):
    """네트워크 없이: 실제 Langfuse 클라이언트에 메모리 exporter 를 달아 보낼 기록을 가로챈다.
    클라이언트는 public_key 마다 하나라서 테스트마다 다른 키를 쓴다."""
    from langfuse import Langfuse
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    public_key = f"pk-test-{request.node.name}"
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", public_key)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")
    exporter = InMemorySpanExporter()
    # flush_interval=60: 자동 전송이 끼어들지 않게 해서, 보내지는 시점을 flush() 로만 정한다
    client = Langfuse(public_key=public_key, secret_key="sk-test", span_exporter=exporter, flush_interval=60)
    monkeypatch.setattr(client, "auth_check", lambda: True)
    monkeypatch.setattr("service.tracing.get_client", lambda: client)
    return create_tracer(True), exporter


def test_span_records_trace_with_id(memory_tracer):
    t, exporter = memory_tracer
    assert t.current_trace_id() is None  # span 밖에서는 trace 가 없다
    with t.span("answer-question", input={"question": "q"}) as root:
        trace_id = t.current_trace_id()
        root.update(output={"answer": "a"})
    t.flush()

    assert trace_id is not None and len(trace_id) == 32  # W3C trace id (32자리 hex)
    assert [s.name for s in exporter.get_finished_spans()] == ["answer-question"]
    assert format(exporter.get_finished_spans()[0].context.trace_id, "032x") == trace_id


def test_langchain_run_nests_under_span(memory_tracer):
    # qa.py 와 같은 방식으로 LangChain 검색기를 span 안에서 callbacks 와 함께 부른다
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever

    class _OneDocRetriever(BaseRetriever):
        def _get_relevant_documents(self, query, *, run_manager):
            return [Document(page_content="지문")]

    t, exporter = memory_tracer
    with t.span("answer-question", input={"question": "q"}):
        _OneDocRetriever().invoke("q", config={"callbacks": t.callbacks(), "run_name": "retrieve"})
    t.flush()

    spans = {s.name: s for s in exporter.get_finished_spans()}
    root, child = spans["answer-question"], spans["retrieve"]
    assert child.context.trace_id == root.context.trace_id  # 같은 trace
    assert child.parent.span_id == root.context.span_id  # answer-question 의 자식
    assert child.attributes["langfuse.observation.type"] == "retriever"  # 검색은 retriever 타입


def test_flush_sends_buffered_records(memory_tracer):
    t, exporter = memory_tracer
    with t.span("answer-question"):
        pass
    assert exporter.get_finished_spans() == ()  # 끝난 기록도 바로 보내지 않고 모아 둔다
    t.flush()
    assert [s.name for s in exporter.get_finished_spans()] == ["answer-question"]


# ---------- qa.py 가 trace 에 남기는 내용 (5단계) ----------

def _fake_parts():
    """다른 모듈을 import 하지 않고 계약(common)만으로 만든 가짜 검색기·생성기."""
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever

    from common.types import GenerationResult, Passage

    passage = Passage(chunk_id="c1", doc_id="d1", source="a.pdf", page=1, text="지문", score=1.0, rank=1)

    class _Retriever(BaseRetriever):
        def _get_relevant_documents(self, query, *, run_manager):
            return [Document(page_content=passage.text, metadata=passage.model_dump(exclude={"text"}))]

    class _FakeRetriever:
        def as_langchain(self, k):
            return _Retriever()

    class _FakeGenerator:
        def generate(self, question, passages, version, *, callbacks=None):
            return GenerationResult(answer="답변", model_version="mock", model_name="mock-model", used_passages=passages,
                                    truncated_passages=["c1"],
                                    messages=[{"role": "user", "content": question}], input_tokens=10, latency_ms=1.0)

    return _FakeRetriever(), _FakeGenerator()


def test_qa_root_output_is_answer_and_rest_in_metadata(memory_tracer):
    from common.types import QueryRequest
    from service import create_qa_service

    t, exporter = memory_tracer
    resp, status = create_qa_service(*_fake_parts(), t, "mock", 3).answer(QueryRequest(question="질문"))
    t.flush()

    root = next(s for s in exporter.get_finished_spans() if s.name == "answer-question")
    a = root.attributes
    assert status == 200 and resp.trace_id == format(root.context.trace_id, "032x")
    assert a["langfuse.observation.output"] == "답변"  # output 은 답변만
    assert a["langfuse.observation.metadata.request_id"] == resp.request_id  # 시작할 때 넣은 값도 남는다
    assert a["langfuse.observation.metadata.status"] == "answered"
    assert "a.pdf" in a["langfuse.observation.metadata.sources"]
    assert "langfuse.observation.metadata.latency_ms" in a


def test_qa_records_generation_info(memory_tracer):
    from common.types import QueryRequest
    from service import create_qa_service

    t, exporter = memory_tracer
    create_qa_service(*_fake_parts(), t, "mock", 3).answer(QueryRequest(question="질문"))
    t.flush()

    a = next(s for s in exporter.get_finished_spans() if s.name == "answer-question").attributes
    assert a["langfuse.observation.metadata.model_name"] == "mock-model"
    assert a["langfuse.observation.metadata.input_tokens"] == 10
    assert "c1" in a["langfuse.observation.metadata.truncated_passages"]  # 잘린 지문이 남는다
    assert float(a["langfuse.observation.metadata.generation_latency_ms"]) == 1.0  # SDK 가 소수는 문자열로 저장한다
    assert "langfuse.observation.level" not in a  # 성공이면 ERROR 표시가 없다


def test_qa_records_expected_failure_as_error(memory_tracer):
    from common.errors import ModelTimeoutError
    from common.types import QueryRequest
    from service import create_qa_service

    retriever, _ = _fake_parts()

    class _TimeoutGenerator:
        def generate(self, question, passages, version, *, callbacks=None):
            raise ModelTimeoutError("60초 안에 응답 없음")

    t, exporter = memory_tracer
    resp, status = create_qa_service(retriever, _TimeoutGenerator(), t, "mock", 3).answer(QueryRequest(question="질문"))
    t.flush()

    a = next(s for s in exporter.get_finished_spans() if s.name == "answer-question").attributes
    assert status == 504 and resp.error_code == "model_timeout"
    assert a["langfuse.observation.level"] == "ERROR"
    assert a["langfuse.observation.status_message"] == "model_timeout: 60초 안에 응답 없음"
    assert "langfuse.observation.metadata.model_name" not in a  # 모델 답이 없으면 생성 정보도 없다


def test_qa_trace_keeps_doc_info_but_not_parquet_source(memory_tracer):
    """검색 지문(출처·본문)과 문서 정보(doc_type·PDF 정보)는 trace 에 남기고, parquet 출처만 남기지 않는다.
    parquet 파일 이름에 validation 이 들어 있어 평가 문서가 드러난다 (README 캡처에서 오해를 사지 않게)."""
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever

    from common.types import DocMetadata, ParquetInfo, Passage, PdfInfo, QueryRequest
    from service import create_qa_service

    meta = DocMetadata(parquet=ParquetInfo(repo="LDCC/korag", file="sources/validation-00000-of-00001.parquet",
                                           file_size=1, file_rows=1, category="law"),
                       pdf=PdfInfo(producer="가상 PDF 프로그램", mod_date="2024-06-29T00:27:23+09:00"))
    passage = Passage(chunk_id="c1", doc_id="d1", source="a.pdf", page=1, text="지문", score=1.0, rank=1,
                      doc_type="법률", metadata=meta)

    class _Retriever(BaseRetriever):
        def _get_relevant_documents(self, query, *, run_manager):
            return [Document(page_content=passage.text, metadata=passage.model_dump(exclude={"text"}))]

    class _WithDocMetadata:
        def as_langchain(self, k):
            return _Retriever()

    _, generator = _fake_parts()
    t, exporter = memory_tracer
    resp, status = create_qa_service(_WithDocMetadata(), generator, t, "mock", 3).answer(QueryRequest(question="질문"))
    t.flush()

    spans = exporter.get_finished_spans()
    # SDK 는 한글을 \uXXXX 로 저장하므로 JSON 으로 풀어서 본다
    recorded = json.loads(next(s for s in spans if s.name == "retrieve").attributes["langfuse.observation.output"])[0]
    assert recorded["page_content"] == "지문" and recorded["metadata"]["source"] == "a.pdf"  # 검색 지문은 그대로 남는다
    doc_info = recorded["metadata"]["metadata"]
    assert recorded["metadata"]["doc_type"] == "법률" and doc_info["pdf"]["producer"] == "가상 PDF 프로그램"  # 문서 정보도 남는다
    assert "parquet" not in doc_info
    assert not [s.name for s in spans if "parquet" in str(dict(s.attributes))]  # parquet 출처는 어느 기록에도 없다
    assert status == 200 and resp.status == "answered"  # 기록만 바뀌고 답변 흐름은 그대로


# ---------- HTTP API (router.py): POST /query, GET /health ----------

def _client(qa, health_info=None):
    """app/ 을 거치지 않고 이 패키지의 라우터만 붙인 앱. 예상 못 한 예외는 테스트에서 그대로 터지게 둔다."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from service import create_router

    api = FastAPI()
    api.include_router(create_router(qa, health_info or {}))
    return TestClient(api)


def test_health_returns_ok_with_info():
    r = _client(qa=None, health_info={"model_version": "mock", "tracing": False}).get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_version": "mock", "tracing": False}


def test_query_answered_returns_response_with_trace_id(memory_tracer):
    from common.types import QueryResponse
    from service import create_qa_service

    t, exporter = memory_tracer
    r = _client(create_qa_service(*_fake_parts(), t, "mock", 3)).post("/query", json={"question": "질문"})
    t.flush()

    body = QueryResponse.model_validate(r.json())  # 계약 형식 그대로
    root = next(s for s in exporter.get_finished_spans() if s.name == "answer-question")
    assert r.status_code == 200 and body.status == "answered" and body.answer == "답변"
    assert [s.chunk_id for s in body.sources] == ["c1"] and body.model_name == "mock-model"
    assert body.trace_id == format(root.context.trace_id, "032x")  # 응답의 trace_id 로 Langfuse 기록을 찾을 수 있다
    assert body.latency_ms is not None


def test_query_sources_have_all_pages_of_passage(memory_tracer):
    """출처 pages 는 지문이 걸친 쪽 전부(Passage.all_pages). pages 를 안 채운 지문(지정 원문 · 예전 파일)은 [page]."""
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever

    from common.types import Passage
    from service import create_qa_service

    passages = [Passage(chunk_id="c1", doc_id="d1", source="a.pdf", page=26, pages=[26, 27], text="두 쪽에 걸친 지문"),
                Passage(chunk_id="c2", doc_id="d2", source="b.pdf", page=5, text="한 쪽 지문")]

    class _Retriever(BaseRetriever):
        def _get_relevant_documents(self, query, *, run_manager):
            return [Document(page_content=p.text, metadata=p.model_dump(exclude={"text"})) for p in passages]

    class _MultiPage:
        def as_langchain(self, k):
            return _Retriever()

    _, generator = _fake_parts()
    t, exporter = memory_tracer
    r = _client(create_qa_service(_MultiPage(), generator, t, "mock", 3)).post("/query", json={"question": "질문"})
    t.flush()

    assert r.status_code == 200
    assert [(s["page"], s["pages"]) for s in r.json()["sources"]] == [(26, [26, 27]), (5, [5])]
    root = next(s for s in exporter.get_finished_spans() if s.name == "answer-question")
    assert json.loads(root.attributes["langfuse.observation.metadata.sources"])[0]["pages"] == [26, 27]  # trace 에도 남는다


def test_query_no_context_does_not_call_model(memory_tracer):
    from langchain_core.retrievers import BaseRetriever

    from service import create_qa_service

    class _Empty(BaseRetriever):
        def _get_relevant_documents(self, query, *, run_manager):
            return []

    class _EmptyRetriever:
        def as_langchain(self, k):
            return _Empty()

    class _MustNotCall:
        def generate(self, *a, **kw):
            raise AssertionError("검색 결과가 없으면 모델을 부르지 않는다")

    t, _ = memory_tracer
    r = _client(create_qa_service(_EmptyRetriever(), _MustNotCall(), t, "mock", 3)).post("/query", json={"question": "질문"})
    assert r.status_code == 200 and r.json()["status"] == "no_context" and r.json()["sources"] == []


def test_query_expected_failure_uses_error_http_status(memory_tracer):
    from common.errors import ModelNotReadyError
    from common.types import QueryResponse
    from service import create_qa_service

    retriever, _ = _fake_parts()

    class _NotReady:
        def generate(self, question, passages, version, *, callbacks=None):
            raise ModelNotReadyError("Endpoint 깨어나는 중")

    t, _ = memory_tracer
    r = _client(create_qa_service(retriever, _NotReady(), t, "mock", 3)).post("/query", json={"question": "질문"})
    body = QueryResponse.model_validate(r.json())  # 오류도 같은 형식
    assert r.status_code == 503 and body.status == "error" and body.error_code == "model_not_ready"
    assert "깨어나는" not in body.answer  # 내부 원인은 사용자 답변이 아닌 trace 에만 남긴다


def test_openapi_documents_error_statuses():
    spec = _client(qa=None).get("/openapi.json").json()
    assert set(spec["paths"]["/query"]["post"]["responses"]) >= {"200", "400", "422", "500", "502", "503", "504"}
