"""벡터 후보 (Qdrant): BM25 후보에 의미가 가까운 청크를 더한다 (.env RETRIEVAL_VECTOR=true, 2026-12-03).

- 임베딩: nlpai-lab/KURE-v3 로 색인 본문(검색 머리말 + 관계법령 설명 + 본문)을 벡터로 바꾼다. 문서 정보(metadata)는 넣지 않는다.
- 저장: Qdrant. QDRANT_URL 이 있으면 그 서버(QDRANT_API_KEY), 없으면 ARTIFACTS_DIR/retrieval/qdrant 로컬 폴더.
  payload 는 chunk_id · text_sha1 · payload_sha1 · doc_id · source · page · text 와 청크 파일의 필드(PAYLOAD_FIELDS)다.
  split · metadata(parquet) · doc_type 은 넣지 않는다 (FORBIDDEN_PAYLOAD). split 과 parquet 파일 이름은 평가 문서를 드러내고
  (PR #19 계약, 규칙 3), 청크 파일의 doc_type 은 데이터 파트 매니페스트 값과 달라서다. 검색은 payload 중 chunk_id 만 읽는다.
- 동기화: 시작할 때 컬렉션의 (chunk_id, text_sha1) 이 지금 청크와 모두 같으면 벡터를 그대로 쓰고, 하나라도 다르면 다시 만든다.
  chunk_id 는 청킹을 다시 돌리면 다른 본문을 가리킬 수 있어서 본문 해시까지 비교한다. 벡터는 같고 payload 만 다르면
  (payload_sha1 비교) 그 점의 payload 만 바꾼다 (다시 임베딩하지 않는다).
- 검색은 정확 검색(exact)이다. Qdrant 서버의 기본 근사 검색(HNSW)은 2026-12-03 dev 154문항 중 48문항에서 상위 10개가
  로컬(정확 검색)과 달랐다. 청크가 1만 2천 개 정도라 정확 검색도 질문당 16ms(근사 14ms)였다.
- 순서는 bm25.py 가 정한다: 리랭커를 켜면 리랭커가 BM25 후보와 함께 점수를 매기고, 끄면 RRF 로 BM25 순위와 섞는다.
torch · sentence-transformers · qdrant-client 는 RETRIEVAL_VECTOR=true 일 때만 불러온다.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit, urlunsplit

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
# 청크 파일(chunking.py)에서 payload 로 옮기는 필드. 대시보드에서 내용을 보려고 넣는다 (검색에는 쓰지 않는다)
PAYLOAD_FIELDS = ("doc", "kind", "group", "art_no", "art_title", "case_ids", "case_title", "dup_of", "description",
                  "search_heading", "page_start", "page_end", "pages", "n_lines", "n_tokens", "n_chars", "n_tokens_indexed",
                  "has_image")
FORBIDDEN_PAYLOAD = ("split", "metadata", "doc_type")


def payload_sha1(payload: dict) -> str:
    return text_sha1(json.dumps(payload, ensure_ascii=False, sort_keys=True))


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
    """sentence-transformers 임베딩 모델. GPU 가 있으면 fp16, 없으면 CPU float32."""

    def __init__(self, model: str = EMBED_MODEL, revision: str | None = EMBED_REVISION, *, device: str | None = None,
                 max_length: int = EMBED_MAX_LENGTH, batch_size: int = EMBED_BATCH_SIZE) -> None:
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise IndexNotReadyError(f"벡터 검색에 필요한 torch · sentence-transformers 가 설치되어 있지 않습니다: {e}") from e
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # CPU 는 float32 로 정한다. 정하지 않으면 transformers 5 가 모델 config 의 dtype(KURE-v3 는 bfloat16)을 따라
        # CPU 에서 bfloat16 으로 돌았다 (2026-12-03 확인)
        model_kwargs = {"torch_dtype": torch.float16 if device.startswith("cuda") else torch.float32}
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


def loopback_url(url: str) -> str:
    """주소의 localhost 를 127.0.0.1 로 바꾼다. Windows 는 localhost 를 ::1 부터 시도하는데 Docker Qdrant 포트는
    127.0.0.1 에만 열려 있어, 거부된 연결을 약 2초 기다린 뒤에야 IPv4 로 넘어간다. qdrant-client 는 요청마다 새로
    연결해서 검색마다 2초씩 늦었다 (2026-12-04 확인: localhost 질문당 약 2,070ms, 127.0.0.1 11~29ms)."""
    parts = urlsplit(url)
    if parts.hostname != "localhost":
        return url
    netloc = "127.0.0.1" + (f":{parts.port}" if parts.port else "")
    if "@" in parts.netloc:
        netloc = parts.netloc.rsplit("@", 1)[0] + "@" + netloc
    return urlunsplit(parts._replace(netloc=netloc))


def qdrant_client(path: Path | None = None) -> Any:
    """QDRANT_URL 이 있으면 원격 서버, 없으면 로컬 폴더(path, 기본 ARTIFACTS_DIR/retrieval/qdrant)."""
    try:
        from qdrant_client import QdrantClient
    except ImportError as e:
        raise IndexNotReadyError(f"벡터 검색에 필요한 qdrant-client 가 설치되어 있지 않습니다: {e}") from e
    url = os.environ.get(URL_ENV, "").strip()
    if url:
        if (fixed := loopback_url(url)) != url:
            log.info("Qdrant: %s 의 localhost 를 127.0.0.1 로 바꿔 연결한다 (Windows 에서 검색마다 2초 늦어지는 것 방지)", URL_ENV)
            url = fixed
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

    def _stored(self) -> dict[str, tuple[Any, str, str | None]]:
        """저장된 점: chunk_id → (점 id, text_sha1, payload_sha1). payload_sha1 이 없던 예전 컬렉션은 None."""
        if not self._client.collection_exists(self._collection):
            return {}
        stored: dict[str, tuple[Any, str, str | None]] = {}
        offset = None
        while True:
            points, offset = self._client.scroll(self._collection, limit=2048, offset=offset,
                                                 with_payload=["chunk_id", "text_sha1", "payload_sha1"], with_vectors=False)
            stored.update({p.payload["chunk_id"]: (p.id, p.payload["text_sha1"], p.payload.get("payload_sha1")) for p in points})
            if offset is None:
                return stored

    def sync(self, items: Sequence[tuple[str, str, dict]]) -> None:
        from qdrant_client import models

        for chunk_id, _, payload in items:
            bad = [key for key in FORBIDDEN_PAYLOAD if key in payload]
            if bad:
                raise ValueError(f"벡터 DB payload 에 넣지 않는 필드가 있습니다: {bad} ({chunk_id})")
        want = {chunk_id: text_sha1(text) for chunk_id, text, _ in items}
        full = {chunk_id: {"chunk_id": chunk_id, "text_sha1": want[chunk_id], **payload} for chunk_id, _, payload in items}
        for p in full.values():
            p["payload_sha1"] = payload_sha1(p)
        try:
            stored = self._stored()
            if {chunk_id: s[1] for chunk_id, s in stored.items()} == want:
                stale = [(s[0], full[chunk_id]) for chunk_id, s in stored.items() if s[2] != full[chunk_id]["payload_sha1"]]
                for start in range(0, len(stale), UPSERT_BATCH):
                    self._client.batch_update_points(self._collection, update_operations=[
                        models.OverwritePayloadOperation(overwrite_payload=models.SetPayload(payload=payload, points=[point_id]))
                        for point_id, payload in stale[start:start + UPSERT_BATCH]])
                log.info("Qdrant 컬렉션 %s 벡터 그대로 씀 (%d개, payload 바꿈 %d개)", self._collection, len(want), len(stale))
                return
            log.info("Qdrant 컬렉션 %s 을 다시 만든다 (%d개)", self._collection, len(want))
            vecs = self._embedder.encode([text for _, text, _ in items])
            if self._client.collection_exists(self._collection):
                self._client.delete_collection(self._collection)
            self._client.create_collection(self._collection, vectors_config=models.VectorParams(
                size=len(vecs[0]), distance=models.Distance.COSINE))
            for start in range(0, len(items), UPSERT_BATCH):
                self._client.upsert(self._collection, points=[
                    models.PointStruct(id=i, vector=vecs[i], payload=full[items[i][0]])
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
