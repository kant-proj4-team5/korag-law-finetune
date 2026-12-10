"""검색 결과의 코드 지표. 근거 청크(gold_chunks 중 evidence 가 있는 청크)를 chunk_id 로 맞춘다.

검색 모듈은 같은 조 · 같은 사례 조각을 한 지문으로 합친다 (chunk_id `문서ID#0013+0016`). 합친 지문은 조각 id 로 풀어 본다.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from common.types import Passage, QAItem
from evaluation.record import gold_of, page_keys
from evaluation.run.checks import coverage, gold_pages_in


def passage_chunk_ids(chunk_id: str) -> frozenset[str]:
    """검색 지문 하나에 든 청크 id. 합친 지문은 조각 id 로 푼다.

    합친 지문 id 는 `문서ID#0013+0016`(조각 순번) 또는 조각 청크 id 를 '+' 로 이은 것이다 (검색 모듈 bm25.py `_passage`).
    """
    if "+" not in chunk_id:
        return frozenset({chunk_id})
    doc_id, sep, orders = chunk_id.partition("#")
    if sep and all(n.isdigit() for n in orders.split("+")):
        return frozenset(f"{doc_id}#{n}" for n in orders.split("+"))
    return frozenset(chunk_id.split("+"))


def reference_chunk_ids(item: QAItem) -> tuple[str, ...]:
    """문항의 근거 청크 id (gold_chunks 순서). evidence 가 빈 청크는 일부러 넣은 오답 청크라 뺀다."""
    return tuple(c.chunk_id for c in item.gold_chunks if c.evidence)


@dataclass(frozen=True)
class SearchScore:
    """한 문항의 검색 지표."""

    qid: str
    recall: float | None
    """근거 청크 중 검색 결과(상위 k)에 든 비율. 근거 청크가 없거나 검색에 실패했으면 None."""
    reciprocal_rank: float | None
    """첫 근거 청크 순위의 역수 (없으면 0). 근거 청크가 없거나 검색에 실패했으면 None."""
    page_coverage: str | None
    """근거 쪽이 검색 결과에: 전부 / 일부 / 없음 / 해당 없음. 검색에 실패했으면 None.
    검색 지문이 Passage.pages 를 채우지 않으면 합친 지문도 시작 쪽만 본다."""
    failed: bool
    """검색 실패 (지표는 0 이 아니라 '확인 안 됨'으로 둔다)."""


def score_item(item: QAItem, passages: Sequence[Passage], *, failed: bool = False) -> SearchScore:
    """문항 하나의 검색 결과를 잰다. passages 는 검색 순위 순서다."""
    if failed:
        return SearchScore(item.qid, None, None, None, failed=True)
    page_coverage = coverage(gold_pages_in(item, passages), page_keys(gold_of(item)))
    refs = reference_chunk_ids(item)
    if not refs:
        return SearchScore(item.qid, None, None, page_coverage, failed=False)
    pieces = [passage_chunk_ids(p.chunk_id) for p in passages]
    ranks = [n for n, ids in enumerate(pieces, start=1) if ids & set(refs)]
    recall = len(set().union(*pieces) & set(refs)) / len(refs)
    return SearchScore(item.qid, recall, 1 / ranks[0] if ranks else 0.0, page_coverage, failed=False)
