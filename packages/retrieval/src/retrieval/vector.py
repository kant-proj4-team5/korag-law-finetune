"""벡터 후보 (Qdrant): BM25 후보에 의미가 가까운 청크를 더해 리랭커에 넘긴다 (hybrid 모드, 2026-12-03).

- 임베딩: nlpai-lab/KURE-v3 로 색인 본문(검색 머리말 + 관계법령 설명 + 본문)을 벡터로 바꾼다. 문서 정보(metadata)는 넣지 않는다.
- 저장: Qdrant. QDRANT_URL 이 있으면 그 서버(QDRANT_API_KEY), 없으면 ARTIFACTS_DIR/retrieval/qdrant 로컬 폴더.
  payload 는 chunk_id · text_sha1 · doc_id · source · page 뿐이다. metadata.parquet 은 넣지 않는다 (PR #19 계약, 규칙 3).
- 동기화: 시작할 때 컬렉션의 (chunk_id, text_sha1) 이 지금 청크와 모두 같으면 그대로 쓰고, 하나라도 다르면 다시 만든다.
  chunk_id 는 청킹을 다시 돌리면 다른 본문을 가리킬 수 있어서 본문 해시까지 비교한다.
- 검색은 정확 검색(exact)이다. Qdrant 서버의 기본 근사 검색(HNSW)은 2026-12-03 dev 154문항 중 48문항에서 상위 10개가
  로컬(정확 검색)과 달랐다. 청크가 1만 2천 개 정도라 정확 검색도 질문당 16ms(근사 14ms)였다.
- 벡터 후보만으로는 순서를 정하지 않는다. 리랭커가 BM25 후보와 함께 점수를 매긴다 (bm25.py).
torch · sentence-transformers · qdrant-client 는 hybrid 모드에서만 불러온다.
"""

from __future__ import annotations

import hashlib
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from common.errors import IndexNotReadyError, RetrievalError
from common.io import artifacts_dir

log = logging.getLogger(__name__)

EMBED_MODEL = "nlpai-lab/KURE-v3"
EMBED_REVISION = "73d5e710bc0b1f324a60746922cbad6d38f480d4"  # 2026-12-03 비교 실험에 쓴 리비전. 최종 평가 전에 바꾸지 않는다
EMBED_MAX_LENGTH = 1024
EMBED_BATCH_SIZE = 16
VECTOR_K = 10  # BM25 후보 20개에 더할 벡터 후보 수 (2026-12-03 비교: 5 · 10 · 20 모두 리랭커 단독 대비 잃은 문항 0)
COLLECTION = "korag_law_chunks"
URL_ENV, API_KEY_ENV = "QDRANT_URL", "QDRANT_API_KEY"
UPSERT_BATCH = 256


class Embedder(Protocol):
    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """정규화한 벡터 (코사인 유사도용)."""
        ...


class VectorIndex(Protocol):
    def sync(self, items: Sequence[tuple[str, str, dict]]) -> None:
        """(chunk_id, 색인 본문, payload) 목록과 저장된 벡터를 맞춘다."""
        ...

    def search(self, query: str, limit: int) -> list[str]:
        """질문과 가까운 순서의 chunk_id."""
        ...


def text_sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class SentenceTransformerEmbedder:
    """sentence-transformers 임베딩 모델. GPU 가 있으면 fp16, 없으면 CPU."""

    def __init__(self, model: str = EMBED_MODEL, revision: str | None = EMBED_REVISION, *, device: str | None = None,
                 max_length: int = EMBED_MAX_LENGTH, batch_size: int = EMBED_BATCH_SIZE) -> None:
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise IndexNotReadyError(f"벡터 검색에 필요한 torch · sentence-transformers 가 설치되어 있지 않습니다: {e}") from e
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model_kwargs = {"torch_dtype": torch.float16} if device.startswith("cuda") else None
        try:
            self._model = SentenceTransformer(model, revision=revision, device=device, model_kwargs=model_kwargs)
        except OSError as e:
            raise IndexNotReadyError(f"임베딩 모델을 불러오지 못했습니다 ({model}@{revision}): {e}") from e
        self._model.max_seq_length = max_length
        self._batch_size = batch_size
        self.name = f"{model}@{revision}"
        log.info("임베딩: %s (device=%s, max_length=%d)", self.name, device, max_length)

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # 길이가 비슷한 것끼리 배치 (속도)
        vecs = self._model.encode([texts[i] for i in order], batch_size=self._batch_size,
                                  normalize_embeddings=True, show_progress_bar=False)
        out: list[list[float]] = [[] for _ in texts]
        for j, i in enumerate(order):
            out[i] = [float(x) for x in vecs[j]]
        return out


def qdrant_client(path: Path | None = None) -> Any:
    """QDRANT_URL 이 있으면 원격 서버, 없으면 로컬 폴더(path, 기본 ARTIFACTS_DIR/retrieval/qdrant)."""
    try:
        from qdrant_client import QdrantClient
    except ImportError as e:
        raise IndexNotReadyError(f"벡터 검색에 필요한 qdrant-client 가 설치되어 있지 않습니다: {e}") from e
    url = os.environ.get(URL_ENV, "").strip()
    if url:
        log.info("Qdrant: 원격 서버 (%s)", URL_ENV)
        return QdrantClient(url=url, api_key=os.environ.get(API_KEY_ENV, "").strip() or None)
    path = path or artifacts_dir("retrieval", "qdrant")
    log.info("Qdrant: 로컬 폴더 %s", path)
    return QdrantClient(path=str(path))


class QdrantVectorIndex:
    def __init__(self, client: Any, embedder: Embedder, collection: str = COLLECTION) -> None:
        self._client, self._embedder, self._collection = client, embedder, collection

    @classmethod
    def from_env(cls, path: Path | None = None) -> QdrantVectorIndex:
        return cls(qdrant_client(path), SentenceTransformerEmbedder())

    def _stored(self) -> dict[str, str]:
        if not self._client.collection_exists(self._collection):
            return {}
        stored: dict[str, str] = {}
        offset = None
        while True:
            points, offset = self._client.scroll(self._collection, limit=2048, offset=offset,
                                                 with_payload=["chunk_id", "text_sha1"], with_vectors=False)
            stored.update({p.payload["chunk_id"]: p.payload["text_sha1"] for p in points})
            if offset is None:
                return stored

    def sync(self, items: Sequence[tuple[str, str, dict]]) -> None:
        from qdrant_client import models

        want = {chunk_id: text_sha1(text) for chunk_id, text, _ in items}
        try:
            if self._stored() == want:
                log.info("Qdrant 컬렉션 %s 그대로 씀 (%d개)", self._collection, len(want))
                return
            log.info("Qdrant 컬렉션 %s 을 다시 만든다 (%d개)", self._collection, len(want))
            vecs = self._embedder.encode([text for _, text, _ in items])
            if self._client.collection_exists(self._collection):
                self._client.delete_collection(self._collection)
            self._client.create_collection(self._collection, vectors_config=models.VectorParams(
                size=len(vecs[0]), distance=models.Distance.COSINE))
            for start in range(0, len(items), UPSERT_BATCH):
                self._client.upsert(self._collection, points=[
                    models.PointStruct(id=i, vector=vecs[i], payload={"chunk_id": items[i][0], "text_sha1": want[items[i][0]], **items[i][2]})
                    for i in range(start, min(start + UPSERT_BATCH, len(items)))])
        except IndexNotReadyError:
            raise
        except Exception as e:  # 연결 실패 · 인증 실패 등
            raise IndexNotReadyError(f"Qdrant 컬렉션을 준비하지 못했습니다: {type(e).__name__}: {e}") from e

    def search(self, query: str, limit: int) -> list[str]:
        from qdrant_client import models

        try:
            vec = self._embedder.encode([query])[0]
            points = self._client.query_points(self._collection, query=vec, limit=limit, with_payload=["chunk_id"],
                                               search_params=models.SearchParams(exact=True)).points
        except Exception as e:
            raise RetrievalError(f"벡터 검색에 실패했습니다: {type(e).__name__}: {e}") from e
        return [p.payload["chunk_id"] for p in points]
