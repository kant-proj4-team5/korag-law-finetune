"""검색 모듈 진입점. app/ 만 이 함수를 부른다."""

from common.interfaces import Retriever
from common.types import Page

from .bm25 import BM25Retriever
from .langchain_adapter import LangChainRetriever, documents_to_passages
from .mock.retriever import MockKeywordRetriever
from .rerank import RERANK_ENV, CrossEncoderReranker, rerank_enabled

DEFAULT_TOP_K = 3  # 지문 예산 가드(1,200토큰)와 함께 쓴다. 근거는 이 패키지 CLAUDE.md '검색 · 지문 조립'


def create_retriever(corpus: list[Page]) -> Retriever:
    """코퍼스 문서를 BM25 로 색인한다. ARTIFACTS_DIR/retrieval 에 chunking.py 청크가 있는 문서는 청크로 색인한다.
    환경변수 RETRIEVAL_RERANK=1 이면 리랭커(KURE-Reranker-nano)로 BM25 후보 순서를 다시 매긴다 (기본은 끔)."""
    reranker = CrossEncoderReranker() if rerank_enabled() else None
    return BM25Retriever.from_corpus(corpus, reranker=reranker)


__all__ = [
    "DEFAULT_TOP_K",
    "RERANK_ENV",
    "BM25Retriever",
    "CrossEncoderReranker",
    "LangChainRetriever",
    "MockKeywordRetriever",
    "create_retriever",
    "documents_to_passages",
]
