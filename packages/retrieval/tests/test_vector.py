"""벡터 후보 · .env 검색 옵션 테스트. 가짜 벡터 색인 · 가짜 리랭커를 써서 torch · Qdrant 없이 돈다 (CI 에는 둘 다 없다)."""

import json
import sys
import types

import pytest

from common.errors import IndexNotReadyError, RetrievalError
from common.types import Page
from retrieval import RERANK_ENV, VECTOR_ENV, create_retriever, env_option
from retrieval.bm25 import BM25Retriever, row_chunk
from retrieval.vector import FORBIDDEN_PAYLOAD, QdrantVectorIndex, loopback_url, payload_sha1, qdrant_client, text_sha1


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


def test_vector_without_reranker_mixes_ranks_with_rrf():
    # BM25 순위: d_a, d_b (d_c 는 BM25 점수 0) / 벡터 순위: d_c, d_a
    # RRF 1:1 → d_a = 1/61 + 1/62, d_c = 1/61, d_b = 1/62
    res = BM25Retriever(chunks(), vector=FakeVector(["d_c#0003", "d_a#0001"])).retrieve("보증금 반환", 3)
    assert [p.doc_id for p in res] == ["d_a", "d_c", "d_b"]
    assert res[0].score == pytest.approx(1 / 61 + 1 / 62) and res[1].score == pytest.approx(1 / 61)


@pytest.mark.parametrize(("weights", "order"), [((1.0, 0.0), ["d_a", "d_b", "d_c"]), ((0.0, 1.0), ["d_c", "d_a", "d_b"])])
def test_rrf_weights_set_bm25_and_vector_share(weights, order):
    r = BM25Retriever(chunks(), vector=FakeVector(["d_c#0003", "d_a#0001"]), rrf_weights=weights)
    assert [p.doc_id for p in r.retrieve("보증금 반환", 3)] == order


def test_unknown_vector_chunk_is_retrieval_error():
    r = BM25Retriever(chunks(), reranker=KeywordReranker("x"), vector=FakeVector(["d_z#0001"]))
    with pytest.raises(RetrievalError):
        r.retrieve("보증금 반환", 3)


def test_vector_sync_gets_chunk_fields_but_never_split_or_metadata():
    metadata = {"parquet": {"repo": "LDCC/korag", "file": "sources/validation-00000-of-00001.parquet", "file_size": 1,
                            "file_rows": 1, "row_index": None, "category": "law"},
                "pdf": {"producer": "프로듀서X", "creation_date": "2024-06-29T00:27:23+09:00"}}
    page = Page(doc_id="d_a", source="d_a.pdf", page=1, text="보증금", doc_type="법률", metadata=metadata)
    # 청크 파일 행에는 split · doc_type 도 있다 (chunking.py). payload 로 옮기지 않아야 한다
    full_row = row(1, "보증금 반환 기한", "d_a", split="val", doc_type="사례집", page_end=2, pages=[1, 2], case_ids=None)
    vector = FakeVector([])
    BM25Retriever(chunks([full_row], page), reranker=KeywordReranker("x"), vector=vector)
    [(chunk_id, text, payload)] = vector.synced
    assert chunk_id == "d_a#0001"
    assert payload == {"doc_id": "d_a", "source": "d_a.pdf", "page": 1, "text": "보증금 반환 기한", "doc": "d_a.pdf",
                       "kind": "hang", "group": "d_a|제1조|1", "art_no": "제1조", "art_title": "제목", "search_heading": "d_a 제1조",
                       "page_start": 1, "page_end": 2, "pages": [1, 2], "n_tokens": 50}
    # split · 문서 정보(doc_type · metadata)는 벡터 본문 · payload 어디에도 넣지 않는다 (PR #19 계약, 규칙 3)
    dumped = json.dumps(payload, ensure_ascii=False) + text
    for leak in ("split", "val", "validation", "parquet", "프로듀서X", "법률", "사례집", "doc_type", "metadata"):
        assert leak not in dumped, leak


@pytest.mark.parametrize("key", FORBIDDEN_PAYLOAD)
def test_qdrant_sync_rejects_split_and_metadata(monkeypatch, key):
    monkeypatch.setitem(sys.modules, "qdrant_client", fake_qdrant_models())
    client, embedder = FakeClient(), FakeEmbedder()
    with pytest.raises(ValueError):
        QdrantVectorIndex(client, embedder).sync([("d_a#0001", "보증금", {"doc_id": "d_a", key: "val"})])
    assert client.points is None and embedder.encoded == 0  # 아무것도 올리지 않는다


class FakeClient:
    """qdrant_client.QdrantClient 의 쓰는 부분만 흉내 낸다."""

    def __init__(self):
        self.points, self.created, self.overwritten = None, 0, 0

    def collection_exists(self, name):
        return self.points is not None

    def scroll(self, name, limit, offset, with_payload, with_vectors):
        return [types.SimpleNamespace(id=p.id, payload={k: p.payload[k] for k in with_payload if k in p.payload})
                for p in self.points], None

    def batch_update_points(self, name, update_operations):
        by_id = {p.id: p for p in self.points}
        for op in update_operations:
            for point_id in op["points"]:
                by_id[point_id].payload = dict(op["payload"])
                self.overwritten += 1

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
    models.SetPayload = lambda payload, points: {"payload": payload, "points": points}
    models.OverwritePayloadOperation = lambda overwrite_payload: overwrite_payload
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
    first = {"chunk_id": "d_a#0001", "text_sha1": text_sha1("보증금"), "doc_id": "d_a"}
    assert client.points[0].payload == {**first, "payload_sha1": payload_sha1(first)}
    index.sync(items)  # 같으면 다시 만들지 않는다
    assert client.created == 1 and embedder.encoded == 2 and client.overwritten == 0
    index.sync([("d_a#0001", "보증금 바뀜", {"doc_id": "d_a"}), items[1]])  # 본문이 바뀌면 다시 만든다
    assert client.created == 2 and embedder.encoded == 4


def test_qdrant_sync_updates_payload_only_without_reembedding(monkeypatch):
    monkeypatch.setitem(sys.modules, "qdrant_client", fake_qdrant_models())
    client, embedder = FakeClient(), FakeEmbedder()
    index = QdrantVectorIndex(client, embedder)
    index.sync([("d_a#0001", "보증금", {"doc_id": "d_a", "old": 1}), ("d_b#0002", "반환", {"doc_id": "d_b"})])
    vectors = [p.vector for p in client.points]
    # 본문은 같고 payload 만 바뀜: 벡터는 그대로, 바뀐 점의 payload 만 통째로 바꾼다 (예전 필드는 남지 않는다)
    index.sync([("d_a#0001", "보증금", {"doc_id": "d_a", "text": "보증금"}), ("d_b#0002", "반환", {"doc_id": "d_b"})])
    assert client.created == 1 and embedder.encoded == 2 and client.overwritten == 1
    assert [p.vector for p in client.points] == vectors
    payload = client.points[0].payload
    assert payload["text"] == "보증금" and "old" not in payload
    assert payload["payload_sha1"] == payload_sha1({k: v for k, v in payload.items() if k != "payload_sha1"})


def test_qdrant_sync_fills_payload_of_old_collection(monkeypatch):
    """payload_sha1 이 없던 예전 컬렉션(벡터는 같음)도 다시 임베딩하지 않고 payload 만 채운다."""
    monkeypatch.setitem(sys.modules, "qdrant_client", fake_qdrant_models())
    client, embedder = FakeClient(), FakeEmbedder()
    client.points = [types.SimpleNamespace(id=0, vector=[1.0, 0.0], payload={"chunk_id": "d_a#0001", "text_sha1": text_sha1("보증금")})]
    QdrantVectorIndex(client, embedder).sync([("d_a#0001", "보증금", {"doc_id": "d_a", "text": "보증금"})])
    assert embedder.encoded == 0 and client.created == 0 and client.overwritten == 1
    assert client.points[0].payload["text"] == "보증금"


PAGE = Page(doc_id="a", source="a.pdf", page=1, text="보증금 반환")


@pytest.fixture
def options(monkeypatch):
    """.env 검색 옵션을 비운 상태에서 시작한다 (내 .env 값이 테스트에 섞이지 않게)."""
    for name in (VECTOR_ENV, RERANK_ENV, "RETRIEVAL_MODE"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_options_default_is_bm25_without_torch_or_qdrant(options):
    options.setitem(sys.modules, "sentence_transformers", None)
    options.setitem(sys.modules, "qdrant_client", None)
    r = create_retriever([PAGE])
    assert r._reranker is None and r._vector is None and r.retrieve("보증금", 1)


def test_vector_on_rerank_off_loads_vector_only(options):
    fake = FakeVector([])
    options.setattr(QdrantVectorIndex, "from_env", classmethod(lambda cls, path=None: fake))
    options.setitem(sys.modules, "sentence_transformers", None)  # 리랭커를 불러오면 실패할 상태
    options.setenv(VECTOR_ENV, "true")
    options.setenv(RERANK_ENV, "false")
    r = create_retriever([PAGE])
    assert r._vector is fake and r._reranker is None and r.retrieve("보증금", 1)


@pytest.mark.parametrize("value", ["TRUE", " true ", "1", "on"])
def test_option_accepts_true_spellings(options, value):
    options.setenv(RERANK_ENV, value)
    assert env_option(RERANK_ENV) is True


def test_unknown_option_value_is_index_not_ready(options):
    options.setenv(RERANK_ENV, "hybrid")
    with pytest.raises(IndexNotReadyError):
        create_retriever([PAGE])


@pytest.mark.parametrize("old", ["hybrid", "rerank"])
def test_old_mode_option_is_index_not_ready(options, old):
    """예전 RETRIEVAL_MODE 로 벡터 · 리랭커를 켰던 사람은 조용히 BM25 로 돌지 않고 바꾸라고 알린다."""
    options.setenv("RETRIEVAL_MODE", old)
    with pytest.raises(IndexNotReadyError, match="RETRIEVAL_VECTOR"):
        create_retriever([PAGE])


def test_old_mode_bm25_from_env_example_still_runs(options):
    """팀 .env.example 의 RETRIEVAL_MODE=bm25 를 복사해 둔 사람도 서버가 뜬다 (기본과 같은 BM25)."""
    options.setenv("RETRIEVAL_MODE", "bm25")
    options.setitem(sys.modules, "sentence_transformers", None)
    options.setitem(sys.modules, "qdrant_client", None)
    r = create_retriever([PAGE])
    assert r._reranker is None and r._vector is None and r.retrieve("보증금", 1)


def test_vector_on_without_packages_is_index_not_ready(options):
    options.setenv(VECTOR_ENV, "true")
    options.setitem(sys.modules, "sentence_transformers", None)
    options.setitem(sys.modules, "qdrant_client", None)
    with pytest.raises(IndexNotReadyError):
        create_retriever([PAGE])


def test_qdrant_search_is_exact(monkeypatch):
    """서버의 기본 근사 검색(HNSW)은 로컬 정확 검색과 후보가 달라서 정확 검색을 쓴다."""
    monkeypatch.setitem(sys.modules, "qdrant_client", fake_qdrant_models())
    client = FakeClient()
    index = QdrantVectorIndex(client, FakeEmbedder())
    index.sync([("d_a#0001", "보증금", {}), ("d_b#0002", "반환", {})])
    assert index.search("보증금", 1) == ["d_a#0001"]
    assert client.search_params == {"exact": True}


@pytest.mark.parametrize("url, expected", [
    ("http://localhost:6333", "http://127.0.0.1:6333"),
    ("http://LOCALHOST:6333/", "http://127.0.0.1:6333/"),
    ("http://localhost", "http://127.0.0.1"),
    ("http://qdrant:6333", "http://qdrant:6333"),
    ("http://127.0.0.1:6333", "http://127.0.0.1:6333"),
    ("https://abc.cloud.qdrant.io:6333", "https://abc.cloud.qdrant.io:6333"),
    ("http://mylocalhost.com:6333", "http://mylocalhost.com:6333"),
])
def test_loopback_url_replaces_only_localhost(url, expected):
    """Windows 는 localhost 를 ::1 부터 시도해, 127.0.0.1 에만 열린 Docker Qdrant 에 검색마다 약 2초 늦게 붙는다."""
    assert loopback_url(url) == expected


def test_qdrant_client_connects_localhost_as_127(monkeypatch):
    seen = {}

    class FakeQdrantClient:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setitem(sys.modules, "qdrant_client", types.SimpleNamespace(QdrantClient=FakeQdrantClient))
    monkeypatch.setenv("QDRANT_URL", "http://localhost:6333")
    monkeypatch.delenv("QDRANT_API_KEY", raising=False)
    qdrant_client()
    assert seen == {"url": "http://127.0.0.1:6333", "api_key": None}
