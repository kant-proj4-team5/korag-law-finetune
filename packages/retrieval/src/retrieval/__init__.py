"""검색 모듈 진입점. app/ 만 이 함수를 부른다."""

from common.interfaces import Retriever
from common.types import Page

from .bm25 import BM25Retriever
from .langchain_adapter import LangChainRetriever, documents_to_passages
from .mock.retriever import MockKeywordRetriever

DEFAULT_TOP_K = 4  # TODO(retrieval): 실험으로 정한다


def create_retriever(corpus: list[Page]) -> Retriever:
    # TODO(retrieval): 실제 구현이 완성되면 BM25Retriever(corpus) 를 돌려준다
    return MockKeywordRetriever(corpus)


__all__ = ["DEFAULT_TOP_K", "BM25Retriever", "LangChainRetriever", "MockKeywordRetriever", "create_retriever", "documents_to_passages"]
