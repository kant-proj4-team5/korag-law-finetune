"""실제 검색 (담당: 검색). 이 파일과 retrieval 패키지 안은 자유롭게 바꿔도 된다.

지켜야 할 것: common.interfaces.Retriever (retrieve, as_langchain) 의 입출력.
완성되면 retrieval/__init__.py 의 create_retriever() 가 BM25Retriever 를 돌려주게 바꾼다.

할 일
- 청크: 페이지를 나눌 단위·크기·겹침. 지문 여러 개가 입력 1,792토큰 안에 들어가는지 생성 담당과 함께 확인
- 인덱스: rank-bm25 (pyproject 에 이미 있음). 한국어 토큰화(조사 처리) 방식을 정한다
- chunk_id 는 같은 입력이면 항상 같아야 한다 (평가에서 버전 간 같은 지문인지 비교한다)
- 근거가 없으면(점수 0) 빈 리스트, 빈 질문은 RetrievalError, 코퍼스가 비면 IndexNotReadyError
- (선택) 벡터 검색·리랭킹·검색 방식 비교
"""

from __future__ import annotations

from common.types import Page, Passage

from .langchain_adapter import LangChainRetriever


class BM25Retriever:
    def __init__(self, corpus: list[Page]) -> None:
        # TODO(retrieval): 청크를 만들고 BM25 인덱스를 만든다
        raise NotImplementedError("TODO(retrieval): BM25Retriever")

    def retrieve(self, query: str, k: int) -> list[Passage]:
        raise NotImplementedError("TODO(retrieval): retrieve")

    def as_langchain(self, k: int) -> LangChainRetriever:
        return LangChainRetriever(search=self, k=k)
