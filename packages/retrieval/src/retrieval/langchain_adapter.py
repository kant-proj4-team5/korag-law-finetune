"""어떤 Retriever 든 LangChain BaseRetriever 로 감싼다 (발제문: FastAPI 가 LangChain 검색기로 지문을 찾는다)."""

from __future__ import annotations

from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from common.types import Passage


class LangChainRetriever(BaseRetriever):
    search: Any  # retrieve(query, k) 를 가진 객체
    k: int

    model_config = {"arbitrary_types_allowed": True}

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return [Document(page_content=p.text, metadata=p.model_dump(exclude={"text"})) for p in self.search.retrieve(query, self.k)]


def documents_to_passages(docs: list[Document]) -> list[Passage]:
    """LangChain Document → Passage (서비스가 쓴다)."""
    return [Passage(text=d.page_content, **d.metadata) for d in docs]
