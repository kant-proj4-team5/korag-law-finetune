"""계약 적합성 테스트 (계약 관리자 관리). 각 모듈의 create_*() 가 돌려주는 구현이 common.interfaces 의 약속을 지키는지.

목업이든 실제 구현이든 같은 테스트를 통과해야 머지된다. 다른 모듈의 '내부 값'은 검사하지 않는다.
"""

from __future__ import annotations

import pytest

import data
import evaluation
import generation
import retrieval
import service
from common.checks import validate_split
from common.constants import MAX_INPUT_TOKENS
from common.errors import InputTooLongError, ModelTimeoutError, RetrievalError
from common.interfaces import DataProvider, Evaluator, Generator, QAService, Retriever, Tracer
from common.types import Page, Passage, QAItem, QueryRequest


# ---------- data ----------
# CI 는 목업으로만 돈다 (실제 데이터는 내려받기·준비가 필요). 실제 구현은 데이터 담당이 로컬에서:
#   uv run python -m app.cli prepare-data  →  uv run pytest -m real_data

def test_data_contract_mock():
    _check_data_contract(data.MockDataProvider())


@pytest.mark.real_data
def test_data_contract_real(real_artifacts):
    dp = data.create_data_provider()
    if isinstance(dp, data.MockDataProvider):
        pytest.fail("create_data_provider() 가 아직 목업입니다. 실제 구현으로 바꾼 뒤 실행하세요")
    _check_data_contract(dp)


def _check_data_contract(dp):
    assert isinstance(dp, DataProvider)
    corpus = dp.load_corpus()
    assert corpus and all(isinstance(p, Page) for p in corpus)
    docs = {}
    for p in corpus:  # 문서 정보는 문서마다 하나: 같은 문서의 쪽은 같은 doc_type·metadata
        assert docs.setdefault(p.doc_id, (p.doc_type, p.metadata)) == (p.doc_type, p.metadata), f"{p.source} 의 쪽마다 문서 정보가 다릅니다"
    items = {s: dp.load_items(s) for s in ("train", "dev", "final")}
    assert all(items.values()) and all(isinstance(i, QAItem) and i.split == s for s, its in items.items() for i in its)
    validate_split(items)
    for stage in ("dev", "final"):
        ev = dp.load_eval_items(stage)
        assert ev and [i.qid for i in ev] == [i.qid for i in dp.load_eval_items(stage)]  # 고정: 매번 같은 목록·순서
        assert {i.qid for i in ev} <= {i.qid for i in items[stage]}
    gold = dp.gold_passages(items["dev"][0])
    assert gold and all(isinstance(p, Passage) and p.text for p in gold)
    assert [p.page for p in gold] == [pg for sc in items["dev"][0].sources for pg in sc["pages"]]
    dp.load_preference_pairs()  # 내부에서 common.checks.validate_preference_pairs 를 통과해야 한다


# ---------- retrieval ----------

def test_retrieval_contract(mock_data):
    r = retrieval.create_retriever(mock_data.load_corpus())
    assert isinstance(r, Retriever)
    q = mock_data.load_items("dev")[0].question
    res = r.retrieve(q, 2)
    assert 0 < len(res) <= 2 and [p.rank for p in res] == list(range(1, len(res) + 1))
    assert [p.score for p in res] == sorted((p.score for p in res), reverse=True)
    assert [p.chunk_id for p in r.retrieve(q, 2)] == [p.chunk_id for p in res]  # 같은 입력이면 같은 지문
    assert r.retrieve("zzzz qqqq", 3) == []  # 근거가 없으면 빈 리스트 (실패 아님)
    with pytest.raises(RetrievalError):
        r.retrieve("   ", 3)
    docs = r.as_langchain(2).invoke(q)
    assert [Passage(text=d.page_content, **d.metadata).chunk_id for d in docs] == [p.chunk_id for p in res]


# ---------- generation ----------

def test_generation_contract(mock_data, count):
    g = generation.create_generator(count)
    assert isinstance(g, Generator)
    item = mock_data.load_items("dev")[0]
    passages = mock_data.gold_passages(item) + mock_data.gold_passages(mock_data.load_items("final")[0])
    msgs = g.build_messages(item.question, passages)
    assert [m["role"] for m in msgs] == ["system", "user"] and item.answer not in msgs[1]["content"]
    res = g.generate(item.question, passages, "mock")
    assert res.answer and res.input_tokens <= MAX_INPUT_TOKENS
    _assert_order_kept(res, passages)
    with pytest.raises(ValueError):
        g.generate(item.question, [], "mock")
    huge = [passages[0].model_copy(update={"text": "가" * (MAX_INPUT_TOKENS + 10)})]
    try:  # 긴 지문은 에러를 내거나(목업), 잘라 넣고 기록해야 한다(자르기를 구현한 경우)
        r2 = g.generate(item.question, huge, "mock")
    except InputTooLongError:
        pass
    else:
        assert r2.input_tokens <= MAX_INPUT_TOKENS and huge[0].chunk_id in r2.truncated_passages


def _assert_order_kept(res, passages):
    ids = [p.chunk_id for p in passages]
    used = [p.chunk_id for p in res.used_passages]
    assert used and used == [i for i in ids if i in set(used)], "지문 순서를 바꾸면 안 됩니다"
    assert set(used).isdisjoint(res.dropped_passages) and set(used) | set(res.dropped_passages) == set(ids)


# ---------- service ----------

class _TimeoutGenerator:
    def __init__(self, inner):
        self.inner = inner

    def build_messages(self, q, ps, **k):
        return self.inner.build_messages(q, ps, **k)

    def generate(self, *a, **k):
        raise ModelTimeoutError("timeout")

    def warmup(self, version):
        pass


def test_tracer_contract():
    t = service.create_tracer(False)
    assert isinstance(t, Tracer) and t.enabled is False
    with t.span("x") as root:
        assert root is None or hasattr(root, "update")
    assert isinstance(t.callbacks(), list)
    t.flush()


def test_service_contract(mock_data, count):
    r = retrieval.create_retriever(mock_data.load_corpus())
    g = generation.create_generator(count)
    qa = service.create_qa_service(r, g, service.create_tracer(False), "mock", 2)
    assert isinstance(qa, QAService)
    resp, status = qa.answer(QueryRequest(question=mock_data.load_items("dev")[0].question))
    assert status == 200 and resp.status == "answered" and resp.sources and resp.latency_ms is not None
    resp, status = qa.answer(QueryRequest(question="zzzz qqqq"))
    assert status == 200 and resp.status == "no_context" and not resp.sources
    qa_t = service.create_qa_service(r, _TimeoutGenerator(g), service.create_tracer(False), "mock", 2)
    resp, status = qa_t.answer(QueryRequest(question=mock_data.load_items("dev")[0].question))
    assert status == 504 and resp.status == "error" and resp.error_code == "model_timeout"


# ---------- evaluation ----------

def test_evaluation_contract(mock_data, count):
    r = retrieval.create_retriever(mock_data.load_corpus())
    g = generation.create_generator(count)
    ev = evaluation.create_evaluator(mock_data, r, g, 2)
    assert isinstance(ev, Evaluator)
    for stage in ("dev", "final"):
        s1 = ev.run(stage, "mock")
        assert s1["total"] == len(mock_data.load_eval_items(stage))  # 건너뛴 문항 없음
        ev.make_sheet(stage)
        assert isinstance(ev.compare(stage), str)
    assert len(evaluation.CRITERIA) >= 1


class _CountingRetriever:
    def __init__(self, inner):
        self.inner, self.calls = inner, 0

    def retrieve(self, q, k):
        self.calls += 1
        return self.inner.retrieve(q, k)

    def as_langchain(self, k):
        return self.inner.as_langchain(k)


def test_evaluation_final_retrieves_once_and_same_passages(mock_data, count):
    """final 은 검색을 한 번만 하고, 모든 버전이 같은 지문·순서를 받는다 (발제문 STEP 5)."""
    r = _CountingRetriever(retrieval.create_retriever(mock_data.load_corpus()))
    ev = evaluation.create_evaluator(mock_data, r, generation.create_generator(count), 2)
    ev.run("final", "mock")
    first_calls = r.calls
    ev.run("final", "mock")
    assert first_calls == len(mock_data.load_eval_items("final")) and r.calls == first_calls


def test_evaluation_counts_failures(mock_data, count):
    """실패한 문항도 결과에 남고 전체 수에 들어간다."""
    g = _TimeoutGenerator(generation.create_generator(count))
    ev = evaluation.create_evaluator(mock_data, retrieval.create_retriever(mock_data.load_corpus()), g, 2)
    s = ev.run("dev", "mock")
    assert s["total"] == len(mock_data.load_eval_items("dev")) and s.get("ok", 0) == 0


def test_evaluation_compare_rejects_different_inputs(mock_data, count, isolated_artifacts):
    """버전 간 실제 입력이 다르면 비교표를 만들지 않는다."""
    import json

    from common.errors import DataValidationError

    ev = evaluation.create_evaluator(mock_data, retrieval.create_retriever(mock_data.load_corpus()),
                                     generation.create_generator(count), 2)
    ev.run("dev", "mock")
    src = isolated_artifacts / "eval" / "dev_mock.jsonl"
    rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines()]
    rows[0]["messages"][0]["content"] += " (다른 지시문)"
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    (isolated_artifacts / "eval" / "dev_base.jsonl").write_text(text, encoding="utf-8")
    with pytest.raises(DataValidationError):
        ev.compare("dev")


def test_evaluation_refuses_stale_search_after_retriever_change(mock_data, count):
    """검색기를 바꾼 뒤에 예전 검색 지문(final_contexts)을 조용히 다시 쓰면 안 된다."""
    from common.errors import DataValidationError

    g = generation.create_generator(count)
    evaluation.create_evaluator(mock_data, retrieval.create_retriever(mock_data.load_corpus()), g, 2).run("final", "mock")

    class OtherRetriever(_CountingRetriever):
        pass

    other = OtherRetriever(retrieval.create_retriever(mock_data.load_corpus()))
    with pytest.raises(DataValidationError, match="검색"):
        evaluation.create_evaluator(mock_data, other, g, 2).run("final", "mock")
