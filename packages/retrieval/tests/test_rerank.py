"""리랭커 연결 테스트. 실제 모델 대신 가짜 리랭커를 써서 torch 없이 돈다 (CI 에는 torch 가 없다)."""

import sys

import pytest

from common.errors import IndexNotReadyError, RetrievalError
from common.types import Page
from retrieval import RERANK_ENV, VECTOR_ENV, CrossEncoderReranker, create_retriever
from retrieval.bm25 import BM25Retriever, row_chunk


def law_row(order, text, doc, n_tokens=50):
    return {"chunk_id": f"{doc}#{order:04d}", "doc_id": doc, "doc": f"{doc}.pdf", "kind": "hang",
            "group": f"{doc}|제{order}조|1", "art_no": f"제{order}조", "art_title": "제목", "page_start": order,
            "text": text, "n_tokens": n_tokens, "search_heading": f"{doc} 제{order}조"}


class KeywordReranker:
    """keyword 가 든 후보에 높은 점수. 받은 입력을 기록한다."""

    def __init__(self, keyword):
        self.keyword, self.calls = keyword, []

    def score(self, query, texts):
        self.calls.append((query, list(texts)))
        return [1.0 if self.keyword in t else 0.0 for t in texts]


ROWS = [law_row(1, "보증금 반환 보증금 반환 기한", "d_a"),  # BM25 1위
        law_row(2, "보증금 반환 신청", "d_b"),  # BM25 2위
        law_row(3, "보증금 반환 예외 사유", "d_c")]  # BM25 3위, 리랭커 1위


def test_reranker_reorders_bm25_candidates():
    bm25 = BM25Retriever([row_chunk(r) for r in ROWS]).retrieve("보증금 반환", 3)
    assert [p.doc_id for p in bm25] == ["d_a", "d_b", "d_c"]
    reranker = KeywordReranker("예외")
    res = BM25Retriever([row_chunk(r) for r in ROWS], reranker=reranker).retrieve("보증금 반환", 3)
    assert [p.doc_id for p in res] == ["d_c", "d_a", "d_b"]  # 같은 점수는 BM25 순서
    assert [p.score for p in res] == [1.0, 0.0, 0.0] and [p.rank for p in res] == [1, 2, 3]  # 지문 점수 = 리랭커 점수
    [(query, texts)] = reranker.calls
    assert query == "보증금 반환" and texts[0].startswith("d_a 제1조")  # 입력은 색인 본문 (검색 머리말 + 본문)


def test_reranker_sees_only_bm25_hits_and_keeps_contract():
    reranker = KeywordReranker("예외")
    r = BM25Retriever([row_chunk(r) for r in ROWS] + [row_chunk(law_row(4, "출장 여비 정산 예외", "d_d"))], reranker=reranker)
    res = r.retrieve("보증금 반환", 5)
    assert "d_d" not in {p.doc_id for p in res}  # BM25 점수 0 인 청크는 리랭커가 올리지 못한다
    assert r.retrieve("zzzz", 3) == [] and len(reranker.calls) == 1  # 후보가 없으면 리랭커를 부르지 않는다
    with pytest.raises(RetrievalError):
        r.retrieve("  ", 3)


def test_reranker_input_has_no_doc_metadata(tmp_path):
    """규칙 3: metadata.parquet(파일 이름에 train · validation) 은 리랭커 입력에도 넣지 않는다."""
    metadata = {"parquet": {"repo": "LDCC/korag", "file": "sources/validation-00000-of-00001.parquet", "file_size": 1,
                            "file_rows": 1, "category": "law"}}
    pages = [Page(doc_id="a", source="a.pdf", page=1, text="보증금 반환 기한", doc_type="법률", metadata=metadata)]
    reranker = KeywordReranker("반환")
    [passage] = BM25Retriever.from_corpus(pages, tmp_path, reranker=reranker).retrieve("보증금 반환", 3)
    assert passage.metadata is not None and passage.doc_type == "법률"  # 지문에는 그대로 옮긴다
    assert all("parquet" not in t and "validation" not in t and "법률" not in t for t in reranker.calls[0][1])


class FixedReranker:
    """색인 본문에 든 단어로 점수를 정한다 (단어 → 점수)."""

    def __init__(self, table, default):
        self.table, self.default = table, default

    def score(self, query, texts):
        return [next((v for k, v in self.table.items() if k in t), self.default) for t in texts]


def test_candidates_below_min_score_are_dropped():
    """근거 없음 기준(B): 리랭커 점수가 RERANK_MIN_SCORE(-4) 보다 낮은 후보는 지문으로 쓰지 않는다."""
    from retrieval.rerank import RERANK_MIN_SCORE

    assert RERANK_MIN_SCORE == -4.0
    reranker = FixedReranker({"예외": 5.0, "신청": -4.0}, default=-4.5)  # d_c 5.0, d_b -4.0(경계, 남김), d_a -4.5(버림)
    res = BM25Retriever([row_chunk(r) for r in ROWS], reranker=reranker).retrieve("보증금 반환", 3)
    assert [(p.doc_id, p.score, p.rank) for p in res] == [("d_c", 5.0, 1), ("d_b", -4.0, 2)]


def test_all_candidates_below_min_score_is_no_context():
    """남는 후보가 없으면 빈 리스트 = 근거 없음 (서비스는 모델을 부르지 않고 no_context)."""
    reranker = FixedReranker({}, default=-9.0)
    r = BM25Retriever([row_chunk(r) for r in ROWS], reranker=reranker)
    assert r.retrieve("보증금 반환", 3) == []
    unfiltered = BM25Retriever([row_chunk(r) for r in ROWS], reranker=reranker, rerank_min_score=None)
    assert [p.doc_id for p in unfiltered.retrieve("보증금 반환", 3)] == ["d_a", "d_b", "d_c"]  # 기준을 끄면 BM25 순서 그대로


def test_reranker_failure_is_retrieval_error():
    class Broken:
        def score(self, query, texts):
            raise RuntimeError("CUDA out of memory")

    class Short:
        def score(self, query, texts):
            return [1.0]

    for reranker in (Broken(), Short()):
        with pytest.raises(RetrievalError):
            BM25Retriever([row_chunk(r) for r in ROWS], reranker=reranker).retrieve("보증금 반환", 3)


def test_create_retriever_rerank_is_off_by_default(monkeypatch):
    for name in (VECTOR_ENV, RERANK_ENV, "RETRIEVAL_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # 켜면 불러오다 실패할 상태
    r = create_retriever([Page(doc_id="a", source="a.pdf", page=1, text="보증금 반환")])
    assert r._reranker is None and r.retrieve("보증금", 1)


def test_rerank_on_without_packages_is_index_not_ready(monkeypatch):
    for name in (VECTOR_ENV, "RETRIEVAL_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(RERANK_ENV, "true")
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(IndexNotReadyError):
        create_retriever([Page(doc_id="a", source="a.pdf", page=1, text="보증금 반환")])
    with pytest.raises(IndexNotReadyError):
        CrossEncoderReranker()
