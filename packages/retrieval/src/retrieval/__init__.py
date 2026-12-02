"""검색 모듈 진입점. app/ 만 이 함수를 부른다."""

from common.interfaces import Retriever
from common.types import Page

from .bm25 import BM25Retriever
from .langchain_adapter import LangChainRetriever, documents_to_passages
from .mock.retriever import MockKeywordRetriever

DEFAULT_TOP_K = 3  # 지문 예산 가드(1,200토큰)와 함께 쓴다. 근거는 이 패키지 CLAUDE.md '검색 · 지문 조립'


def create_retriever(corpus: list[Page]) -> Retriever:
    """코퍼스 문서를 BM25 로 색인한다. ARTIFACTS_DIR/retrieval 에 chunking.py 청크가 있는 문서는 청크로 색인한다."""
    return BM25Retriever.from_corpus(corpus)


__all__ = ["DEFAULT_TOP_K", "BM25Retriever", "LangChainRetriever", "MockKeywordRetriever", "create_retriever", "documents_to_passages"]
