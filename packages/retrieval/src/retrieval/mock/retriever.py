"""목업 Retriever: 페이지 단위, 질문과 겹치는 어절 수로 순위를 매긴다. 계약만 지키는 가장 단순한 검색."""

from __future__ import annotations

import logging
import re

from common.errors import IndexNotReadyError, RetrievalError
from common.types import Page, Passage

from ..langchain_adapter import LangChainRetriever

log = logging.getLogger(__name__)
_WORD = re.compile(r"[0-9A-Za-z가-힣]{2,}")


class MockKeywordRetriever:
    def __init__(self, corpus: list[Page]) -> None:
        if not corpus:
            raise IndexNotReadyError("검색할 코퍼스가 비어 있습니다")
        self._pages = corpus

    def retrieve(self, query: str, k: int) -> list[Passage]:
        if not query.strip():
            raise RetrievalError("빈 질문으로는 검색할 수 없습니다")
        words = set(_WORD.findall(query))
        scored = []
        for p in self._pages:
            score = sum(w[:2] in p.text for w in words)  # 앞 두 글자로 조사 차이를 대충 무시
            if score > 0:
                scored.append((score, p))
        scored.sort(key=lambda x: -x[0])
        out = [Passage(chunk_id=f"{p.doc_id}-p{p.page}", doc_id=p.doc_id, source=p.source, page=p.page, pages=[p.page], text=p.text,
                       score=float(s), rank=r, doc_type=p.doc_type, metadata=p.metadata)
               for r, (s, p) in enumerate(scored[:k], start=1)]
        if not out:
            log.warning("검색 결과 0건: %r", query)
        return out

    def as_langchain(self, k: int) -> LangChainRetriever:
        return LangChainRetriever(search=self, k=k)
