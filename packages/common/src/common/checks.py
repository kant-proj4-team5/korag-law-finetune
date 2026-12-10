"""발제문 필수 규칙 검사. 모듈이 구현을 바꿔도 이 규칙은 그대로 지켜야 한다 (계약)."""

from __future__ import annotations

from .constants import MIN_PREFERENCE_PAIRS
from .errors import DataValidationError
from .types import Page, PreferencePair, QAItem, _squash


def _page_keys(item: QAItem) -> list[tuple[str, int]]:
    """문항의 근거 (doc_id, 쪽) 목록. sources 순서대로, 문서가 여러 개여도 모두 센다."""
    return [(sc["doc_id"], pg) for sc in item.sources for pg in sc["pages"]]


def validate_preference_pairs(pairs: list[PreferencePair], train_items: list[QAItem], pages: list[Page]) -> None:
    """선호쌍 필수 조건 (발제문 STEP 3, 8장). 어기면 DataValidationError.

    - 3쌍 이상, qid 중복 없음
    - qid 가 학습(train) 문항이고, question 이 그 문항의 질문과 같다
    - chosen 과 rejected 가 다르다
    - evidence 문장이 그 문항의 학습 입력에 실제로 있다 (공백·줄바꿈은 무시):
      gold_chunks 가 있으면 청크 본문, 없으면 근거 페이지 원문
    """
    if len(pairs) < MIN_PREFERENCE_PAIRS:
        raise DataValidationError(f"선호쌍이 {len(pairs)}쌍입니다. 최소 {MIN_PREFERENCE_PAIRS}쌍 필요 (필수 과제)")
    qids = [p.qid for p in pairs]
    if len(set(qids)) != len(qids):
        raise DataValidationError(f"선호쌍 qid 가 중복됩니다: {qids}")
    train = {i.qid: i for i in train_items}
    page_text = {(p.doc_id, p.page): p.text for p in pages}
    for p in pairs:
        item = train.get(p.qid)
        if item is None:
            raise DataValidationError(f"qid={p.qid} 는 train 문항이 아닙니다 (선호쌍은 학습 문서로만)")
        if _squash(p.question) != _squash(item.question):
            raise DataValidationError(f"qid={p.qid} 질문이 원본과 다릅니다")
        if _squash(p.chosen) == _squash(p.rejected):
            raise DataValidationError(f"qid={p.qid} chosen 과 rejected 가 같습니다")
        if item.gold_chunks:  # 학습(DPO) 입력이 청크라서 근거 문장도 청크 본문에서 찾는다
            context = "".join(c.chunk_text for c in item.gold_chunks)
            where = ", ".join(c.chunk_id for c in item.gold_chunks)
        else:
            keys = _page_keys(item)
            missing = [f"{doc_id} {pg}쪽" for doc_id, pg in keys if (doc_id, pg) not in page_text]
            if missing:
                raise DataValidationError(f"qid={p.qid} 근거 페이지 {missing} 원문을 찾을 수 없습니다")
            context = "".join(page_text[k] for k in keys)
            where = ", ".join(f"{sc['doc']} {sc['pages']}쪽" for sc in item.sources)
        if _squash(p.evidence) not in _squash(context):
            raise DataValidationError(f"qid={p.qid} evidence 문장이 원문({where})에 없습니다")


def _doc_ids(item: QAItem) -> set[str]:
    """문항이 쓰는 문서: 근거 문서(sources)와 학습 입력 청크(gold_chunks, 오답 청크 포함)의 문서."""
    return {sc["doc_id"] for sc in item.sources} | {c.doc_id for c in item.gold_chunks}


def validate_split(items: dict[str, list[QAItem]]) -> None:
    """문서 단위 분할 규칙: 같은 문서가 두 split 에 없고(근거 문서와 gold_chunks 청크 문서를 모두 센다), qid 가 전체에서 유일하다."""
    docs = {s: set().union(*(_doc_ids(i) for i in its)) for s, its in items.items()}
    names = list(docs)
    for a_i, a in enumerate(names):
        for b in names[a_i + 1:]:
            if docs[a] & docs[b]:
                raise DataValidationError(f"{a} 와 {b} 에 같은 문서가 있습니다: {sorted(docs[a] & docs[b])[:3]}")
    qids = [i.qid for its in items.values() for i in its]
    if len(qids) != len(set(qids)):
        raise DataValidationError("qid 가 중복됩니다 (평가·판정에서 서로 덮어쓰게 됨)")
