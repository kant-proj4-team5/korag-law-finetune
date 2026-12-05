"""데이터 분리 검사와 근거 페이지 위치 계산.

근거 위치는 "정답 근거 페이지가 검색 결과에 · 실제 모델 입력에 들어갔는가"다. 모델 답과 상관없이 코드로 판정되고,
비교표의 근거 위치 건수와 실패 원인(검색 근거 부족 · 입력 구성 누락)에 쓰인다.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

from common.checks import validate_split
from common.interfaces import DataProvider
from common.types import Passage, QAItem
from evaluation.files import checks_path, now, write_json
from evaluation.record import PageKey, RunRecord, gold_of, page_keys
from evaluation.settings import STAGES
from evaluation.text import squash

NO_GOLD = "해당 없음"  # 근거 문서가 없는 예외 문항(범위 밖 · 인젝션 등): 근거를 찾았는지 따질 대상이 아니다


def items_hash(items: Sequence[QAItem]) -> str:
    """평가 문항 목록(qid 순서)의 해시. app/deliverables.py 의 eval_items_hash 와 같은 방식이다."""
    return hashlib.sha256("\n".join(i.qid for i in items).encode()).hexdigest()


def check_separation(data: DataProvider) -> dict[str, object]:
    """학습 · 개발 · 최종 문항의 출처 문서가 겹치지 않는지 확인하고, 학습 문항과 지문이 같은 평가 문항을 센다.

    Raises:
      DataValidationError: 같은 문서가 두 묶음에 있거나 qid 가 겹칠 때 (평가를 시작하지 않는다).
    """
    train = data.load_items("train")
    evals = {s: data.load_eval_items(s) for s in STAGES}
    validate_split({"train": train, **evals})
    # 같은 PDF 가 다른 파일명으로 두 번 들어간 경우를 잡는다. 추출할 때 공백 · 줄바꿈이 달라질 수 있어 공백을 지우고 비교한다
    # 근거 문서가 없는 예외 문항은 지정 원문이 빈 문자열이라 서로 같은 지문으로 잡히므로 비교에서 뺀다
    train_contexts = {c for i in train if (c := _gold_text(data, i))}
    same = {
        s: [i.qid for i in items if (c := _gold_text(data, i)) and c in train_contexts] for s, items in evals.items()
    }
    result = {
        "checked_at": now(),
        "train_items": len(train),
        "eval_items": {s: len(items) for s, items in evals.items()},
        "document_overlap": "없음 (common.checks.validate_split 통과)",
        "same_context_as_train": {s: len(q) for s, q in same.items()},
        "same_context_qids": same,
    }
    write_json(checks_path(), result)
    return result


def _gold_text(data: DataProvider, item: QAItem) -> str:
    return squash("".join(p.text for p in data.gold_passages(item)))


def gold_pages_in(item: QAItem, passages: Sequence[Passage]) -> list[PageKey]:
    """근거 쪽 중 passages 에 들어 있는 쪽 (문서 · 쪽으로 맞춘다. chunk_id 는 검색기마다 다르다).

    여러 쪽에 걸친 지문은 걸친 쪽 전부(Passage.all_pages)가 든 것으로 본다. pages 를 채우지 않은 지문은
    시작 쪽(page)만 세므로, 둘째 쪽부터 근거인 문항은 근거가 입력에 있어도 '일부' · '없음'으로 셀 수 있다.
    """
    found: set[PageKey] = set()
    for p in passages:
        found.update((p.doc_id, n) for n in p.all_pages)
    return [k for k in page_keys(gold_of(item)) if k in found]


def coverage(found: Sequence[PageKey] | None, pages: Sequence[PageKey]) -> str | None:
    """찾은 근거 쪽(found)이 근거 쪽(pages)을: 전부 / 일부 / 없음 / 해당 없음(근거 쪽 0개). found 가 None 이면 None."""
    if not pages:  # 찾은 쪽 0개 = 근거 쪽 0개를 '전부'로 세지 않는다
        return NO_GOLD
    if found is None:
        return None
    return "전부" if len(found) == len(pages) else ("일부" if found else "없음")


def gold_coverage(record: RunRecord) -> str | None:
    """근거 쪽이 실제 모델 입력에 들어갔는지: 전부 / 일부 / 없음 / 해당 없음(근거 문서 없음). 모델을 부르지 못했으면 None."""
    return coverage(record.gold_pages_in_input, record.gold_pages)


def retrieved_coverage(record: RunRecord) -> str | None:
    """근거 쪽이 검색 결과(모델에 준 지문)에 들어 있었는지: 전부 / 일부 / 없음 / 해당 없음(근거 문서 없음)."""
    return coverage(record.gold_pages_retrieved, record.gold_pages)


def coverage_record(records_by_version: Mapping[str, RunRecord]) -> RunRecord:
    """근거 위치를 볼 행: 응답에 성공한 첫 버전 (입력은 모든 버전이 같다). 모두 실패했으면 첫 버전."""
    records = list(records_by_version.values())
    return next((r for r in records if r.ok), records[0])
