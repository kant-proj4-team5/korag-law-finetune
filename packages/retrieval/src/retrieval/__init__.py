"""검색 모듈 진입점. app/ 만 이 함수를 부른다."""

import logging
import os

from common.errors import IndexNotReadyError
from common.interfaces import Retriever
from common.types import Page

from .bm25 import BM25Retriever
from .langchain_adapter import LangChainRetriever, documents_to_passages
from .mock.retriever import MockKeywordRetriever
from .rerank import CrossEncoderReranker
from .vector import QdrantVectorIndex

log = logging.getLogger(__name__)

DEFAULT_TOP_K = 3  # 지문 예산 가드(1,600토큰)와 함께 쓴다. 근거는 이 패키지 CLAUDE.md '검색 · 지문 조립'

# .env 옵션 (true / false, 비우면 false)
VECTOR_ENV = "RETRIEVAL_VECTOR"  # true: BM25 + 벡터(Qdrant) 후보 / false: BM25 후보만 (CI · 목업은 false)
RERANK_ENV = "RETRIEVAL_RERANK"  # true: 리랭커로 순서를 정한다 (비교 · 평가) / false: 리랭커 없이 (시연, 빠름)
# 2026-12-03 위 두 옵션으로 바꿨다. 팀 .env.example 에 RETRIEVAL_MODE=bm25 가 남아 있어서 bm25 는 경고만 하고,
# rerank · hybrid 는 조용히 BM25 로 돌지 않게 오류를 낸다.
OLD_MODE_ENV = "RETRIEVAL_MODE"
TRUE, FALSE = ("true", "1", "on", "yes"), ("false", "0", "off", "no", "")


def env_option(name: str) -> bool:
    value = os.environ.get(name, "").strip().lower()
    if value in TRUE:
        return True
    if value in FALSE:
        return False
    raise IndexNotReadyError(f"{name}={value!r} 는 true 또는 false 로 적어 주세요.")


def create_retriever(corpus: list[Page]) -> Retriever:
    """코퍼스 문서를 색인한다. ARTIFACTS_DIR/retrieval 에 chunking.py 청크가 있는 문서는 청크로 색인한다.

    .env 옵션 두 개로 방식을 고른다.
    | RETRIEVAL_VECTOR | RETRIEVAL_RERANK | 후보                          | 순서                        |
    | false (기본)     | false (기본)     | BM25 20개                     | BM25 점수                   |
    | true             | true             | BM25 20개 + 벡터 10개         | 리랭커 (지금 정한 방식)     |
    | true             | false            | BM25 20개 + 벡터 10개         | RRF (BM25 · 벡터 순위 섞기) |
    | false            | true             | BM25 20개                     | 리랭커                      |
    벡터를 켜면 QDRANT_URL 이 있으면 그 서버, 없으면 ARTIFACTS_DIR/retrieval/qdrant 로컬 폴더를 쓴다."""
    old_mode = os.environ.get(OLD_MODE_ENV, "").strip().lower()
    if old_mode == "bm25":
        log.warning("%s 는 없어졌습니다 (bm25 는 기본과 같아 그대로 둡니다). %s · %s 로 바꿔 주세요.", OLD_MODE_ENV, VECTOR_ENV, RERANK_ENV)
    elif old_mode:
        raise IndexNotReadyError(f"{OLD_MODE_ENV} 는 없어졌습니다. {VECTOR_ENV} · {RERANK_ENV} (true / false) 로 바꿔 주세요.")
    use_vector, use_reranker = env_option(VECTOR_ENV), env_option(RERANK_ENV)
    vector = QdrantVectorIndex.from_env() if use_vector else None
    reranker = CrossEncoderReranker() if use_reranker else None
    return BM25Retriever.from_corpus(corpus, reranker=reranker, vector=vector)


__all__ = [
    "DEFAULT_TOP_K",
    "RERANK_ENV",
    "VECTOR_ENV",
    "BM25Retriever",
    "CrossEncoderReranker",
    "LangChainRetriever",
    "MockKeywordRetriever",
    "QdrantVectorIndex",
    "create_retriever",
    "documents_to_passages",
    "env_option",
]
