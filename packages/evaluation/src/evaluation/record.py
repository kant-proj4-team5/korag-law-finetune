"""실행 결과 한 줄(문항 하나 · 버전 하나)의 모양. JSONL 파일과는 to_json · from_json 으로만 오간다.

Colab 노트북과 로컬 도구가 같은 파일을 읽는다. 예전에 쓴 파일도 읽는다:
- 없는 키(context_sha256 · output_tokens 등)는 None
- 근거가 문서 하나이던 때의 gold {doc_id, source, pages} 와 쪽 번호 목록은 문서 하나짜리 sources 로 바꿔 읽는다
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from common.types import Passage, QAItem

Status = Literal["ok", "error"]

PageKey = tuple[str, int]
"""근거 쪽 하나: (문서 id, 쪽 번호 1부터). 문항의 근거 문서가 여러 개일 수 있어 문서와 함께 적는다."""
NO_GOLD = "해당 없음"
"""근거 문서가 없는 예외 문항(범위 밖 · 인젝션 등)의 근거 표기. 근거를 찾았는지 따질 대상이 아니다."""

PASSAGE_HEAD = re.compile(r"^\[S(\d+)\] \([^\n]*\)$", re.MULTILINE)
"""지문 머리줄 `[S1] (상공회의소법.pdf 6쪽)` (생성 모듈 format_passages · A 형식 프롬프트). 번호가 1부터 이어지는 줄만 지문의 시작으로 본다."""
QUESTION_TAIL = "\n\n질문:"
"""마지막 지문 뒤에 붙는 질문 줄의 시작."""


@dataclass(frozen=True)
class GoldSource:
    """문항의 정답 근거 문서 하나 (QAItem.sources 의 한 항목)."""

    doc_id: str
    doc: str
    """PDF 파일명."""
    pages: tuple[int, ...]
    """근거 쪽 (1부터)."""


def gold_of(item: QAItem) -> tuple[GoldSource, ...]:
    """문항의 근거 문서 목록 (sources 순서)."""
    return tuple(GoldSource(doc_id=s["doc_id"], doc=s["doc"], pages=tuple(s["pages"])) for s in item.sources)


def page_keys(gold: Sequence[GoldSource]) -> tuple[PageKey, ...]:
    """근거 쪽 전체 (sources 순서, 문서마다 쪽 순서)."""
    keys: list[PageKey] = []
    for g in gold:
        keys += [(g.doc_id, pg) for pg in g.pages]
    return tuple(keys)


def has_evidence(gold: Sequence[GoldSource]) -> bool:
    """근거 쪽이 하나라도 있는가. 없으면 범위 밖 · 인젝션 같은 예외 문항이다."""
    return bool(page_keys(gold))


def gold_label(gold: Sequence[GoldSource]) -> str:
    """판정 시트에 적는 근거 위치 (예: '상공회의소법.pdf 6쪽 · 시행령.pdf 2,3쪽'). 예외 문항은 NO_GOLD."""
    return " · ".join(f"{g.doc} {','.join(map(str, g.pages))}쪽" for g in gold) if has_evidence(gold) else NO_GOLD


@dataclass(frozen=True)
class PassageRef:
    """모델에 준 지문의 위치 · 순위 · 점수 (본문은 남기지 않는다)."""

    chunk_id: str
    doc_id: str
    source: str
    page: int
    rank: int | None
    """검색 순위. 지정 원문(개발 문항)은 None."""
    score: float | None
    """검색 점수. 지정 원문은 None."""

    @classmethod
    def of(cls, p: Passage) -> PassageRef:
        """지문에서 위치 정보만 뗀다."""
        return cls(chunk_id=p.chunk_id, doc_id=p.doc_id, source=p.source, page=p.page, rank=p.rank, score=p.score)


@dataclass(frozen=True)
class Message:
    """모델에 실제로 보낸 메시지 한 개."""

    role: str
    content: str


@dataclass(frozen=True)
class RunRecord:
    """한 버전이 한 문항에 낸 실행 결과. 응답 성공(ok)이면 답 칸이, 실패(error)면 오류 칸이 차 있다."""

    qid: str
    stage: str
    version: str
    question: str
    reference_answer: str
    gold: tuple[GoldSource, ...]
    """정답 근거 문서 목록."""
    retrieved_ids: tuple[str, ...]
    """모델에 준 지문 id (순서대로)."""
    retrieved: tuple[PassageRef, ...]
    gold_pages_retrieved: tuple[PageKey, ...]
    """근거 쪽 중 지문에 든 쪽."""
    gold_pages_in_input: tuple[PageKey, ...] | None
    """근거 쪽 중 실제 모델 입력에 든 쪽. 모델을 부르지 못했으면 None (0 이 아니다)."""
    context_sha256: str | None
    """지문 id · 위치 · 본문의 해시. 이 검사를 넣기 전에 쓴 행은 None."""
    status: Status
    answer: str | None = None
    model_name: str | None = None
    messages: tuple[Message, ...] | None = None
    """실제 모델 입력 (system · user)."""
    used_ids: tuple[str, ...] | None = None
    dropped_ids: tuple[str, ...] | None = None
    truncated_ids: tuple[str, ...] | None = None
    input_tokens: int | None = None
    latency_ms: float | None = None
    output_tokens: int | None = None
    """답 토큰 수 (끝 표시 토큰 제외). 생성기가 알려 주지 않으면 None."""
    hit_max_tokens: bool | None = None
    """출력 한도에서 끊겼는지. 출력 토큰 수를 모르면 None."""
    error_code: str | None = None
    error: str | None = None
    prompt_sha256: str | None = None
    """프롬프트 틀의 해시."""

    @property
    def ok(self) -> bool:
        """응답에 성공했는가."""
        return self.status == "ok"

    @property
    def gold_pages(self) -> tuple[PageKey, ...]:
        """근거 쪽 전체."""
        return page_keys(self.gold)

    def with_prompt(self, prompt_sha256: str) -> RunRecord:
        """프롬프트 틀 해시를 붙인 새 행."""
        return replace(self, prompt_sha256=prompt_sha256)

    @classmethod
    def from_json(cls, obj: Mapping[str, Any]) -> RunRecord:
        """JSONL 한 줄(dict)에서 읽는다. 없는 키는 None."""
        messages = obj.get("messages")
        gold = _gold_from_json(obj["gold"])
        in_input = obj.get("gold_pages_in_input")
        return cls(
            qid=obj["qid"],
            stage=obj["stage"],
            version=obj["version"],
            question=obj["question"],
            reference_answer=obj["reference_answer"],
            gold=gold,
            retrieved_ids=tuple(obj["retrieved_ids"]),
            retrieved=tuple(PassageRef(**p) for p in obj.get("retrieved") or []),
            gold_pages_retrieved=_page_keys_from_json(obj["gold_pages_retrieved"], gold),
            gold_pages_in_input=None if in_input is None else _page_keys_from_json(in_input, gold),
            context_sha256=obj.get("context_sha256"),
            status=obj["status"],
            answer=obj.get("answer"),
            model_name=obj.get("model_name"),
            messages=None if messages is None else tuple(Message(m["role"], m["content"]) for m in messages),
            used_ids=_tuple_or_none(obj.get("used_ids")),
            dropped_ids=_tuple_or_none(obj.get("dropped_ids")),
            truncated_ids=_tuple_or_none(obj.get("truncated_ids")),
            input_tokens=obj.get("input_tokens"),
            latency_ms=obj.get("latency_ms"),
            output_tokens=obj.get("output_tokens"),
            hit_max_tokens=obj.get("hit_max_tokens"),
            error_code=obj.get("error_code"),
            error=obj.get("error"),
            prompt_sha256=obj.get("prompt_sha256"),
        )

    def to_json(self) -> dict[str, object]:
        """JSONL 한 줄. 키와 순서는 예전 파일과 같다 (실패 행에는 답 칸이, 성공 행에는 오류 칸이 없다)."""
        out: dict[str, object] = {
            "qid": self.qid,
            "stage": self.stage,
            "version": self.version,
            "question": self.question,
            "reference_answer": self.reference_answer,
            "gold": [{"doc_id": g.doc_id, "doc": g.doc, "pages": list(g.pages)} for g in self.gold],
            "retrieved_ids": list(self.retrieved_ids),
            "retrieved": [_passage_ref_json(p) for p in self.retrieved],
            "gold_pages_retrieved": [list(k) for k in self.gold_pages_retrieved],
            "gold_pages_in_input": None
            if self.gold_pages_in_input is None
            else [list(k) for k in self.gold_pages_in_input],
            "context_sha256": self.context_sha256,
            "status": self.status,
        }
        if self.ok:
            out.update(
                answer=self.answer,
                model_name=self.model_name,
                messages=[{"role": m.role, "content": m.content} for m in self.messages or ()],
                used_ids=_list_or_none(self.used_ids),
                dropped_ids=_list_or_none(self.dropped_ids),
                truncated_ids=_list_or_none(self.truncated_ids),
                input_tokens=self.input_tokens,
                latency_ms=self.latency_ms,
                output_tokens=self.output_tokens,
                hit_max_tokens=self.hit_max_tokens,
            )
        else:
            out.update(error_code=self.error_code, error=self.error)
        if self.prompt_sha256 is not None:
            out["prompt_sha256"] = self.prompt_sha256
        return out


def input_passages(record: RunRecord) -> tuple[tuple[str, str], ...] | None:
    """실제 입력(user 메시지)에 든 지문의 (머리줄, 본문) 목록 (준 순서). 입력이 없거나 지문 표기를 찾지 못하면 None.

    used_ids 가 있으면 잘라 낸 지문 수가 그 수와 같아야 한다 (다르면 표기를 잘못 읽은 것이다).
    """
    users = [m.content for m in record.messages or () if m.role == "user"]
    if not users:
        return None
    text = "\n".join(users)
    heads: list[re.Match[str]] = []
    for m in PASSAGE_HEAD.finditer(text):
        if int(m.group(1)) == len(heads) + 1:
            heads.append(m)
    if not heads:
        return None
    out = []
    for i, head in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        body = text[head.end() : end]
        if i + 1 == len(heads) and (cut := body.rfind(QUESTION_TAIL)) >= 0:
            body = body[:cut]
        out.append((head.group(0), body.strip()))
    if record.used_ids is not None and len(out) != len(record.used_ids):
        return None
    return tuple(out)


def _passage_ref_json(p: PassageRef) -> dict[str, object]:
    return {
        "chunk_id": p.chunk_id,
        "doc_id": p.doc_id,
        "source": p.source,
        "page": p.page,
        "rank": p.rank,
        "score": p.score,
    }


def _gold_from_json(obj: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> tuple[GoldSource, ...]:
    """JSONL 의 gold 칸. 예전 파일(문서 하나: {doc_id, source, pages})도 읽는다."""
    if isinstance(obj, Mapping):
        return (GoldSource(doc_id=obj["doc_id"], doc=obj["source"], pages=tuple(obj["pages"])),)
    return tuple(GoldSource(doc_id=g["doc_id"], doc=g["doc"], pages=tuple(g["pages"])) for g in obj)


def _page_keys_from_json(values: Sequence[Any], gold: Sequence[GoldSource]) -> tuple[PageKey, ...]:
    """근거 쪽 목록. 예전 파일은 쪽 번호만 적었다 (그때는 근거 문서가 하나라 그 문서의 쪽이다)."""
    return tuple((gold[0].doc_id, v) if isinstance(v, int) else (v[0], v[1]) for v in values)


def _tuple_or_none(values: Sequence[Any] | None) -> tuple[Any, ...] | None:
    return None if values is None else tuple(values)


def _list_or_none(values: Sequence[Any] | None) -> list[Any] | None:
    return None if values is None else list(values)
