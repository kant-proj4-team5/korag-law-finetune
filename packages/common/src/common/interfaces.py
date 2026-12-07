"""모듈 인터페이스 (계약). 각 모듈의 목업과 실제 구현은 이 약속을 그대로 지킨다.

- 모듈은 common 만 import 한다. 다른 모듈은 app/ 이 create_*() 로 만들어 넘겨준다.
- 실패는 common.errors 의 예외로만 알린다.
- app/tests/test_contracts.py 가 목업·실제 구현 모두에 같은 검사를 돌린다.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from .types import GenerationResult, Page, Passage, PreferencePair, QAItem, QueryRequest, QueryResponse, Split, Stage


@runtime_checkable
class DataProvider(Protocol):
    """데이터 모듈. 진입점: data.create_data_provider()"""

    def prepare(self) -> dict:
        """다운로드 → 추출 → 정제 → 문서 단위 분할 → 파일 저장. 요약(문항 수·제외 수 등)을 돌려준다."""

    def load_corpus(self) -> list[Page]:
        """검색 코퍼스. 질문·정답은 들어가지 않는다. 문서 정보(doc_type·metadata)는 채워도 된다(같은 문서의 쪽은 같은 값). 비어 있으면 IndexNotReadyError."""

    def load_items(self, split: Split) -> list[QAItem]:
        """split 의 문항 전체. 같은 문서의 문항은 한 split 에만 있다."""

    def load_eval_items(self, stage: Stage) -> list[QAItem]:
        """학습 전에 고정한 평가 문항 (dev: 개발 비교, final: 최종 평가). 매번 같은 목록·순서."""

    def gold_passages(self, item: QAItem) -> list[Passage]:
        """문항의 지정 원문(근거 페이지). 개발 비교(평가 1단계)와 누수 검사에 쓴다. 학습(SFT · DPO) 입력은 QAItem.gold_chunks 다."""

    def load_preference_pairs(self) -> list[PreferencePair]:
        """선호쌍. common.checks.validate_preference_pairs 를 통과한 것만 돌려준다."""


@runtime_checkable
class Retriever(Protocol):
    """검색 모듈. 진입점: retrieval.create_retriever(corpus)"""

    def retrieve(self, query: str, k: int) -> list[Passage]:
        """점수 내림차순, rank 1부터, 최대 k개. 근거가 없으면 빈 리스트(실패 아님). 빈 질문은 RetrievalError.
        Page 의 doc_type·metadata 가 있으면 Passage 에 그대로 옮긴다."""

    def as_langchain(self, k: int) -> Any:
        """같은 검색을 LangChain BaseRetriever 로 (발제문: LangChain 검색기). Document.metadata 는 Passage 필드."""


@runtime_checkable
class Generator(Protocol):
    """생성 모듈. 진입점: generation.create_generator(token_counter)"""

    def build_messages(self, question: str, passages: list[Passage], *, gold: bool = False) -> list[dict]:
        """모델 입력 [system, user]. SFT 학습 데이터도 이 함수로 만든다 (학습·추론 같은 형식).
        gold=True 면 프롬프트 A(지정 원문 쪽: DataProvider.gold_passages), 기본 False 는 B(검색 지문 · SFT gold_chunks).
        A/B 는 이 인자로만 고르고 지문의 score·rank 로 추측하지 않는다."""

    def generate(self, question: str, passages: list[Passage], version: str, *, gold: bool = False,
                 callbacks: list | None = None) -> GenerationResult:
        """지문 순서를 바꾸지 않는다(빼거나 자를 수는 있음: dropped_passages·truncated_passages 에 기록).
        입력 ≤ constants.MAX_INPUT_TOKENS. 같은 version 이면 같은 생성 설정. 빈 passages 는 ValueError, 근거를 하나도 못 넣으면 InputTooLongError.
        gold 는 build_messages 와 같고 자르기도 따른다 (A = 쪽 안에서 질문과 가까운 줄 구간만 남김, B = 넘치면 뒤 지문부터 뺌)."""

    def warmup(self, version: str) -> None:
        """잠든 Endpoint 를 깨운다 (mock 은 아무것도 하지 않음)."""


@runtime_checkable
class Tracer(Protocol):
    """요청 기록 (Langfuse). 진입점: service.create_tracer(enabled)"""

    enabled: bool

    def span(self, name: str, **kwargs: Any) -> Any:
        """컨텍스트 매니저. 기록 중이면 update(**kwargs) 를 가진 객체, 기록을 끄면 None 을 내준다."""

    def callbacks(self) -> list:
        """LangChain 호출에 넘길 콜백 목록."""

    def current_trace_id(self) -> str | None: ...

    def flush(self) -> None: ...


@runtime_checkable
class QAService(Protocol):
    """서비스 모듈. 진입점: service.create_qa_service(retriever, generator, tracer, version, top_k)"""

    def answer(self, request: QueryRequest) -> tuple[QueryResponse, int]:
        """(응답, HTTP 상태코드). 예상한 실패는 status=error + error_code 로 돌려준다."""


@runtime_checkable
class Evaluator(Protocol):
    """평가 모듈. 진입점: evaluation.create_evaluator(data, retriever, generator, top_k)"""

    def run(self, stage: Stage, version: str) -> dict:
        """고정 평가 문항 전체를 실행해 저장. 실패 문항도 status=error 로 남긴다. 요약을 돌려준다."""

    def make_sheet(self, stage: Stage) -> None:
        """사람이 Y/N 을 채울 판정 시트(CSV)를 만든다."""

    def compare(self, stage: Stage) -> str:
        """비교표(markdown). 버전 간 입력이 다르면 DataValidationError."""
