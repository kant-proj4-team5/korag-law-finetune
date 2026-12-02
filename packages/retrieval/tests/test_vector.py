"""벡터 후보(hybrid) 테스트. 가짜 벡터 색인 · 가짜 리랭커를 써서 torch · Qdrant 없이 돈다 (CI 에는 둘 다 없다)."""

import sys
import types

import pytest

from common.errors import IndexNotReadyError, RetrievalError
from common.types import Page
from retrieval import MODE_ENV, create_retriever, retrieval_mode
from retrieval.bm25 import BM25Retriever, row_chunk
from retrieval.vector import QdrantVectorIndex, text_sha1


def row(order, text, doc, **extra):
    return {"chunk_id": f"{doc}#{order:04d}", "doc_id": doc, "doc": f"{doc}.pdf", "kind": "hang",
            "group": f"{doc}|제{order}조|1", "art_no": f"제{order}조", "art_title": "제목", "page_start": order,
            "text": text, "n_tokens": 50, "search_heading": f"{doc} 제{order}조", **extra}


ROWS = [row(1, "보증금 반환 기한", "d_a"),
        row(2, "보증금 반환 신청", "d_b"),
        row(3, "임대차 계약 종료 후 돌려받는 돈", "d_c")]  # 질문 낱말이 없어 BM25 로는 못 찾는다


class FakeVector:
    def __init__(self, ids):
        self.ids, self.synced, self.queries = ids, None, []

    def sync(self, items):
        self.synced = list(items)

    def search(self, query, limit):
        self.queries.append((query, limit))
        return self.ids[:limit]


class KeywordReranker:
    def __init__(self, keyword):
        self.keyword, self.calls = keyword, []

    def score(self, query, texts):
        self.calls.append(list(texts))
        return [1.0 if self.keyword in t else 0.0 for t in texts]


def chunks(rows=ROWS, page=None):
    return [row_chunk(r, page) for r in rows]


def test_vector_adds_candidates_bm25_missed():
    vector = FakeVector(["d_c#0003", "d_a#0001"])
    reranker = KeywordReranker("돌려받는")
    res = BM25Retriever(chunks(), reranker=reranker, vector=vector, vector_k=10).retrieve("보증금 반환", 3)
    assert vector.queries == [("보증금 반환", 10)]
    # 리랭커 입력: BM25 후보 2개 뒤에 BM25 에 없던 벡터 후보 1개 (이미 있는 d_a 는 다시 넣지 않는다)
    assert [t.split()[0] for t in reranker.calls[0]] == ["d_a", "d_b", "d_c"]
    assert [p.doc_id for p in res] == ["d_c", "d_a", "d_b"]
    assert [p.rank for p in res] == [1, 2, 3]


def test_vector_respects_vector_k():
    vector = FakeVector(["d_c#0003"])
    res = BM25Retriever(chunks(), reranker=KeywordReranker("돌려받는"), vector=vector, vector_k=0).retrieve("보증금 반환", 3)
    assert "d_c" not in [p.doc_id for p in res]


def test_vector_requires_reranker():
    with pytest.raises(ValueError):
        BM25Retriever(chunks(), vector=FakeVector([]))


def test_unknown_vector_chunk_is_retrieval_error():
    r = BM25Retriever(chunks(), reranker=KeywordReranker("x"), vector=FakeVector(["d_z#0001"]))
    with pytest.raises(RetrievalError):
        r.retrieve("보증금 반환", 3)


def test_vector_sync_gets_index_text_and_source_only():
    metadata = {"parquet": {"repo": "LDCC/korag", "file": "sources/validation-00000-of-00001.parquet", "file_size": 1,
                            "file_rows": 1, "row_index": None, "category": "law"},
                "pdf": {"producer": "프로듀서X", "creation_date": "2024-06-29T00:27:23+09:00"}}
    page = Page(doc_id="d_a", source="d_a.pdf", page=1, text="보증금", doc_type="법률", metadata=metadata)
    vector = FakeVector([])
    BM25Retriever(chunks([ROWS[0]], page), reranker=KeywordReranker("x"), vector=vector)
    [(chunk_id, text, payload)] = vector.synced
    assert chunk_id == "d_a#0001"
    assert payload == {"doc_id": "d_a", "source": "d_a.pdf", "page": 1}
    # 문서 정보(metadata)는 벡터 본문 · payload 어디에도 넣지 않는다 (PR #19 계약, 규칙 3)
    assert "validation" not in text and "프로듀서X" not in text and "법률" not in text


class FakeClient:
    """qdrant_client.QdrantClient 의 쓰는 부분만 흉내 낸다."""

    def __init__(self):
        self.points, self.created = None, 0

    def collection_exists(self, name):
        return self.points is not None

    def scroll(self, name, limit, offset, with_payload, with_vectors):
        return [type("P", (), {"payload": p.payload}) for p in self.points], None

    def delete_collection(self, name):
        self.points = None

    def create_collection(self, name, vectors_config):
        self.points, self.created = [], self.created + 1

    def upsert(self, name, points):
        self.points.extend(points)

    def query_points(self, name, query, limit, with_payload, search_params=None):
        self.search_params = search_params
        return types.SimpleNamespace(points=self.points[:limit])


class FakeEmbedder:
    def __init__(self):
        self.encoded = 0

    def encode(self, texts):
        self.encoded += len(texts)
        return [[1.0, 0.0] for _ in texts]


def fake_qdrant_models():
    """CI 에는 qdrant-client 가 없어서 쓰는 이름만 담은 가짜 모듈을 넣는다."""
    models = types.ModuleType("qdrant_client.models")
    models.VectorParams = lambda size, distance: {"size": size, "distance": distance}
    models.Distance = types.SimpleNamespace(COSINE="Cosine")
    models.PointStruct = lambda id, vector, payload: types.SimpleNamespace(id=id, vector=vector, payload=payload)
    models.SearchParams = lambda exact: {"exact": exact}
    package = types.ModuleType("qdrant_client")
    package.models = models
    return package


def test_qdrant_sync_reuses_same_collection_and_rebuilds_on_change(monkeypatch):
    monkeypatch.setitem(sys.modules, "qdrant_client", fake_qdrant_models())
    client, embedder = FakeClient(), FakeEmbedder()
    index = QdrantVectorIndex(client, embedder)
    items = [("d_a#0001", "보증금", {"doc_id": "d_a"}), ("d_b#0002", "반환", {"doc_id": "d_b"})]
    index.sync(items)
    assert client.created == 1 and embedder.encoded == 2
    assert client.points[0].payload == {"chunk_id": "d_a#0001", "text_sha1": text_sha1("보증금"), "doc_id": "d_a"}
    index.sync(items)  # 같으면 다시 만들지 않는다
    assert client.created == 1 and embedder.encoded == 2
    index.sync([("d_a#0001", "보증금 바뀜", {"doc_id": "d_a"}), items[1]])  # 본문이 바뀌면 다시 만든다
    assert client.created == 2 and embedder.encoded == 4


def test_mode_default_is_bm25_without_torch_or_qdrant(monkeypatch):
    monkeypatch.delenv(MODE_ENV, raising=False)
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    monkeypatch.setitem(sys.modules, "qdrant_client", None)
    assert retrieval_mode() == "bm25"
    r = create_retriever([Page(doc_id="a", source="a.pdf", page=1, text="보증금 반환")])
    assert r._reranker is None and r._vector is None and r.retrieve("보증금", 1)


def test_unknown_mode_is_index_not_ready(monkeypatch):
    monkeypatch.setenv(MODE_ENV, "vector")
    with pytest.raises(IndexNotReadyError):
        create_retriever([Page(doc_id="a", source="a.pdf", page=1, text="보증금 반환")])


def test_hybrid_without_packages_is_index_not_ready(monkeypatch):
    monkeypatch.setenv(MODE_ENV, "hybrid")
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    monkeypatch.setitem(sys.modules, "qdrant_client", None)
    with pytest.raises(IndexNotReadyError):
        create_retriever([Page(doc_id="a", source="a.pdf", page=1, text="보증금 반환")])


def test_qdrant_search_is_exact(monkeypatch):
    """서버의 기본 근사 검색(HNSW)은 로컬 정확 검색과 후보가 달라서 정확 검색을 쓴다."""
    monkeypatch.setitem(sys.modules, "qdrant_client", fake_qdrant_models())
    client = FakeClient()
    index = QdrantVectorIndex(client, FakeEmbedder())
    index.sync([("d_a#0001", "보증금", {}), ("d_b#0002", "반환", {})])
    assert index.search("보증금", 1) == ["d_a#0001"]
    assert client.search_params == {"exact": True}
