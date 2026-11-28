"""모듈 사이에 오가는 데이터 형식 (계약). 바꾸려면 계약 변경 PR (CLAUDE.md '브랜치와 PR').

규칙: 필드는 '기본값이 있는 선택 필드'로만 추가한다. 이름 변경·삭제·타입 변경은 팀 합의 없이는 하지 않는다.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .constants import MAX_INPUT_TOKENS

Split = Literal["train", "dev", "final"]
Stage = Literal["dev", "final"]  # dev: 지정 원문 비교 (STEP 1·4), final: 검색 지문 최종 평가 (STEP 5)
ModelVersion = Literal["base", "sft", "dpo", "mock"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------- data → retrieval / evaluation / finetuning ----------


class Page(_Strict):
    """정제된 PDF 한 페이지 (검색 코퍼스 단위)."""

    doc_id: str = Field(min_length=1)  # 문서 id. 내용이 같은 PDF 는 같은 doc_id
    source: str = Field(min_length=1)  # PDF 파일명 (출처 표시용)
    page: int = Field(ge=1)  # 1부터
    text: str  # 정제된 본문


class QAItem(_Strict):
    """질문 한 건. answer 는 채점·SFT 정답 전용이며 검색·생성 입력에 넣지 않는다."""

    qid: str = Field(min_length=1)  # 문항 id (전체에서 유일)
    split: Split  # 문서 단위 분할
    doc_id: str = Field(min_length=1)  # 출처 문서 id
    source: str = Field(min_length=1)  # 출처 PDF 파일명
    pages: list[int] = Field(min_length=1)  # 근거 페이지 (1부터)
    question: str = Field(min_length=1)  # 질문
    answer: str = Field(min_length=1)  # 참고 답변 (모델 입력 금지)


class PreferencePair(_Strict):
    """선호쌍 한 건 (팀당 3쌍 이상 필수, 학습 문항으로만)."""

    qid: str = Field(min_length=1)  # train 문항 id
    question: str = Field(min_length=1)  # 그 문항의 질문과 같아야 함
    chosen: str = Field(min_length=1)  # 원문에 더 충실한 답변
    rejected: str = Field(min_length=1)  # 조건을 틀리거나 빠뜨린 답변
    reason: str = Field(min_length=1)  # 어느 조건에서 갈리는지
    evidence: str = Field(min_length=1)  # 판단 근거가 된 원문 문장 (PDF 에 실제로 있는 문장)


# ---------- retrieval → generation / service / evaluation ----------


class Passage(_Strict):
    """모델에 줄 지문 한 건 (검색 청크 또는 지정 원문 페이지)."""

    chunk_id: str = Field(min_length=1)  # 지문 id (같은 입력이면 버전 간 같아야 함)
    doc_id: str  # 출처 문서 id
    source: str  # PDF 파일명
    page: int = Field(ge=1)  # 1부터
    text: str  # 지문 본문
    score: float | None = None  # 검색 점수 (지정 원문은 None)
    rank: int | None = None  # 1부터, 점수 내림차순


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
    input_tokens: int = Field(le=MAX_INPUT_TOKENS)  # 채팅 템플릿 포함 실제 입력 토큰 수 (≤ 1,792)
    latency_ms: float  # 모델 호출 시간


# ---------- service ↔ 사용자 (HTTP) ----------


class QueryRequest(_Strict):
    """POST /query 본문. 사용자는 질문만 보낸다."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=500)  # 사용자 질문 (앞뒤 공백 제거 후 1~500자)


class Source(_Strict):
    """답변 근거 출처 (실제로 모델 입력에 들어간 지문만)."""

    source: str  # PDF 파일명
    page: int  # 1부터
    chunk_id: str  # 지문 id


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
