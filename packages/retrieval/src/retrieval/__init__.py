"""검색 모듈 진입점. app/ 만 이 함수를 부른다."""

import os

from common.errors import IndexNotReadyError
from common.interfaces import Retriever
from common.types import Page

from .bm25 import BM25Retriever
from .langchain_adapter import LangChainRetriever, documents_to_passages
from .mock.retriever import MockKeywordRetriever
from .rerank import CrossEncoderReranker
from .vector import QdrantVectorIndex

DEFAULT_TOP_K = 3  # 지문 예산 가드(1,200토큰)와 함께 쓴다. 근거는 이 패키지 CLAUDE.md '검색 · 지문 조립'
MODE_ENV = "RETRIEVAL_MODE"
MODES = ("bm25", "rerank", "hybrid")


def retrieval_mode() -> str:
    mode = os.environ.get(MODE_ENV, "").strip().lower() or "bm25"
    if mode not in MODES:
        raise IndexNotReadyError(f"{MODE_ENV}={mode!r} 는 지원하지 않습니다 ({' · '.join(MODES)} 중 하나).")
    return mode


def create_retriever(corpus: list[Page]) -> Retriever:
    """코퍼스 문서를 색인한다. ARTIFACTS_DIR/retrieval 에 chunking.py 청크가 있는 문서는 청크로 색인한다.
    환경변수 RETRIEVAL_MODE 로 방식을 고른다.
    - bm25 (기본): BM25 만. torch · Qdrant 없이 돈다.
    - rerank: BM25 후보 20개를 리랭커(KURE-Reranker-nano)로 다시 정렬한다.
    - hybrid: BM25 후보 20개 + Qdrant 벡터 후보 10개(KURE-v3)를 리랭커로 정렬한다.
      QDRANT_URL 이 있으면 그 서버, 없으면 ARTIFACTS_DIR/retrieval/qdrant 로컬 폴더를 쓴다."""
    mode = retrieval_mode()
    reranker = CrossEncoderReranker() if mode in ("rerank", "hybrid") else None
    vector = QdrantVectorIndex.from_env() if mode == "hybrid" else None
    return BM25Retriever.from_corpus(corpus, reranker=reranker, vector=vector)


__all__ = [
    "DEFAULT_TOP_K",
    "MODE_ENV",
    "BM25Retriever",
    "CrossEncoderReranker",
    "LangChainRetriever",
    "MockKeywordRetriever",
    "QdrantVectorIndex",
    "create_retriever",
    "documents_to_passages",
    "retrieval_mode",
]
