"""모듈 사이에 오가는 데이터 형식 (계약). 바꾸려면 계약 변경 PR (CLAUDE.md '브랜치와 PR').

규칙: 필드는 '기본값이 있는 선택 필드'로만 추가한다. 이름 변경·삭제·타입 변경은 팀 합의 없이는 하지 않는다.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .constants import MAX_INPUT_TOKENS

Split = Literal["train", "dev", "final"]
Stage = Literal["dev", "final"]  # dev: 지정 원문 비교 (STEP 1·4), final: 검색 지문 최종 평가 (STEP 5)
ModelVersion = Literal["base", "sft", "dpo", "mock"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------- data → retrieval / evaluation / finetuning ----------


class ParquetInfo(_Strict):
    """이 PDF 를 꺼낸 parquet 의 정보 (출처 추적용). 파일 이름에 train·validation 이 들어 있어 평가 문서가 드러나므로
    검색 인덱스와 프롬프트에는 쓰지 않는다 (CLAUDE.md 규칙 3)."""

    repo: str = Field(min_length=1)  # 허깅페이스 저장소 (LDCC/korag)
    file: str = Field(min_length=1)  # 저장소 안의 parquet 경로
    file_size: int = Field(ge=0)  # parquet 파일 크기 (바이트)
    file_rows: int = Field(ge=0)  # parquet 의 전체 행 수
    row_index: int | None = Field(default=None, ge=0)  # 이 PDF 가 들어 있는 행 번호. 모르면 None
    category: str = Field(min_length=1)  # 분야 (law)


class PdfInfo(_Strict):
    """PDF 파일 안에 적힌 정보. 값이 없으면 빈 문자열이 아니라 None (저작권·라이선스 항목은 PDF 안에 없다)."""

    producer: str | None = None  # PDF 를 만든 프로그램
    creator: str | None = None  # 원본 문서를 만든 프로그램
    creation_date: str | None = None  # 생성 시각. ISO 8601 (시간대는 PDF 에 적힌 그대로)
    mod_date: str | None = None  # 수정 시각. ISO 8601

    @field_validator("producer", "creator", "creation_date", "mod_date")
    @classmethod
    def _not_blank(cls, v: str | None) -> str | None:
        if v is not None and not v.strip():
            raise ValueError("값이 없으면 빈 문자열이 아니라 None 이어야 합니다")
        return v

    @field_validator("creation_date", "mod_date")
    @classmethod
    def _iso_8601(cls, v: str | None) -> str | None:
        if v is not None:
            try:
                datetime.fromisoformat(v)
            except ValueError:
                raise ValueError(f"ISO 8601 날짜여야 합니다 (예: 2024-06-29T00:27:23+09:00): {v!r}") from None
        return v


class DocMetadata(_Strict):
    """문서(PDF) 한 개의 출처·파일 정보. 문서 목록(law_doc_manifest.jsonl)의 metadata 와 같은 구조."""

    parquet: ParquetInfo | None = None  # parquet 쪽 정보. 모르면 None
    pdf: PdfInfo | None = None  # PDF 안의 정보. 모르면 None


class Page(_Strict):
    """정제된 PDF 한 페이지 (검색 코퍼스 단위)."""

    doc_id: str = Field(min_length=1)  # 문서 id. 내용이 같은 PDF 는 같은 doc_id
    source: str = Field(min_length=1)  # PDF 파일명 (출처 표시용)
    page: int = Field(ge=1)  # 1부터
    text: str  # 정제된 본문
    doc_type: str | None = Field(default=None, min_length=1)  # 문서 종류 (법률·대통령령·부령·대법원규칙·사례집). 같은 문서의 쪽은 같은 값, 모르면 None
    metadata: DocMetadata | None = None  # 문서 정보 (문서 목록의 metadata 와 같은 구조). 같은 문서의 쪽은 같은 값, 모르면 None


class QAItem(_Strict):
    """질문 한 건. answer 는 채점·SFT 정답 전용이며 검색·생성 입력에 넣지 않는다.

    근거는 sources 목록이다 (골든데이터셋의 sources 와 같은 형식). 문서가 여러 개일 수 있고 문서마다 쪽이 여러 개일 수 있다.
    """

    qid: str = Field(min_length=1)  # 문항 id (전체에서 유일)
    split: Split  # 문서 단위 분할
    sources: list[dict] = Field(min_length=1)  # 근거 [{doc_id: 문서 id, doc: PDF 파일명, pages: 근거 페이지 (1부터)}]
    question: str = Field(min_length=1)  # 질문
    answer: str = Field(min_length=1)  # 참고 답변 (모델 입력 금지)

    @field_validator("sources")
    @classmethod
    def _check_sources(cls, v: list[dict]) -> list[dict]:
        for s in v:
            if set(s) != {"doc_id", "doc", "pages"}:
                raise ValueError(f"sources 항목은 doc_id, doc, pages 키만 가져야 합니다: {sorted(map(str, s))}")
            if not all(isinstance(s[k], str) and s[k] for k in ("doc_id", "doc")):
                raise ValueError(f"sources 의 doc_id 와 doc 은 빈 문자열이 아니어야 합니다: {s}")
            pages = s["pages"]
            if not (isinstance(pages, list) and pages and all(type(p) is int and p >= 1 for p in pages)):
                raise ValueError(f"sources 의 pages 는 1 이상 정수 목록(비어 있지 않음)이어야 합니다: {pages!r}")
        return v


class PreferencePair(_Strict):
    """선호쌍 한 건 (팀당 3쌍 이상 필수, 학습 문항으로만)."""

    qid: str = Field(min_length=1)  # train 문항 id
    question: str = Field(min_length=1)  # 그 문항의 질문과 같아야 함
    chosen: str = Field(min_length=1)  # 원문에 더 충실한 답변
    rejected: str = Field(min_length=1)  # 조건을 틀리거나 빠뜨린 답변
    reason: str = Field(min_length=1)  # 어느 조건에서 갈리는지
    evidence: str = Field(min_length=1)  # 판단 근거가 된 원문 문장 (PDF 에 실제로 있는 문장)


# ---------- retrieval → generation / service / evaluation ----------


def _sorted_pages(v: list[int]) -> list[int]:
    """Passage · Source 의 pages 정리: 1 이상만 받고 오름차순 · 중복 없이 돌려준다."""
    if any(p < 1 for p in v):
        raise ValueError(f"pages 는 1 이상 정수 목록이어야 합니다 (1부터): {v!r}")
    return sorted(set(v))


class Passage(_Strict):
    """모델에 줄 지문 한 건 (검색 청크 또는 지정 원문 페이지)."""

    chunk_id: str = Field(min_length=1)  # 지문 id (같은 입력이면 버전 간 같아야 함)
    doc_id: str  # 출처 문서 id
    source: str  # PDF 파일명
    page: int = Field(ge=1)  # 1부터. 여러 쪽에 걸친 지문은 첫 쪽
    pages: list[int] = []  # 지문이 걸친 쪽 전부 (1부터, 오름차순). 합친 지문은 모든 조각의 쪽. 비어 있으면 page 한 쪽으로 본다 (읽을 때는 all_pages)
    text: str  # 지문 본문
    score: float | None = None  # 검색 점수 (지정 원문은 None)
    rank: int | None = None  # 1부터, 점수 내림차순
    doc_type: str | None = Field(default=None, min_length=1)  # 문서 종류 (Page 에서 그대로 옮김)
    metadata: DocMetadata | None = None  # 문서 정보 (Page 에서 그대로 옮김)

    @field_validator("pages")
    @classmethod
    def _check_pages(cls, v: list[int]) -> list[int]:
        return _sorted_pages(v)

    @property
    def all_pages(self) -> list[int]:
        """지문이 걸친 쪽 전부 (page 포함, 오름차순). pages 를 채우지 않은 지문(지정 원문 · 예전 파일)은 [page]."""
        return sorted({self.page, *self.pages})


# ---------- generation → service / evaluation ----------


class GenerationResult(_Strict):
    """generate() 결과."""

    answer: str = Field(min_length=1)  # 검증을 통과한 답변 (빈 답 금지)
    model_version: ModelVersion  # base | sft | dpo | mock
    model_name: str  # 실제 호출한 모델명
    used_passages: list[Passage]  # 실제로 모델 입력에 들어간 지문 (순서 그대로)
    dropped_passages: list[str] = []  # 입력 한도 때문에 빠진 chunk_id
    truncated_passages: list[str] = []  # 입력 한도에 맞추려고 앞부분만 넣은 지문의 chunk_id
    messages: list[dict]  # 모델에 보낸 실제 입력 (system, user)
    input_tokens: int = Field(le=MAX_INPUT_TOKENS)  # 채팅 템플릿 포함 실제 입력 토큰 수 (≤ MAX_INPUT_TOKENS)
    latency_ms: float  # 모델 호출 시간


# ---------- service ↔ 사용자 (HTTP) ----------


class QueryRequest(_Strict):
    """POST /query 본문. 사용자는 질문만 보낸다."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=500)  # 사용자 질문 (앞뒤 공백 제거 후 1~500자)


class Source(_Strict):
    """답변 근거 출처 (실제로 모델 입력에 들어간 지문만)."""

    source: str  # PDF 파일명
    page: int  # 1부터. 여러 쪽에 걸친 지문은 첫 쪽
    pages: list[int] = []  # 지문이 걸친 쪽 전부 (Passage.all_pages 를 그대로). 비어 있으면 page 한 쪽으로 본다
    chunk_id: str  # 지문 id

    @field_validator("pages")
    @classmethod
    def _check_pages(cls, v: list[int]) -> list[int]:
        return _sorted_pages(v)


class QueryResponse(_Strict):
    """POST /query 응답. 오류(4xx/5xx)도 같은 형식이다."""

    request_id: str  # 요청 id
    status: Literal["answered", "no_context", "error"]  # 답변 / 검색 결과 없음(모델 미호출) / 오류
    answer: str  # 답변 또는 사용자 안내 문구
    sources: list[Source] = []  # answered 일 때만
    model_version: str | None = None  # base | sft | dpo | mock
    model_name: str | None = None  # 실제 호출한 모델명
    latency_ms: float | None = None  # 요청 전체 처리 시간
    trace_id: str | None = None  # Langfuse trace id (기록을 끄면 None)
    error_code: str | None = None  # status=error 일 때 common.errors 의 code
