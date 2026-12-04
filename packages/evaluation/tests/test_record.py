"""실행 결과 한 줄(RunRecord): 근거 문서가 여러 개인 문항, 예전 파일 읽기."""

from common.types import Passage, QAItem
from evaluation.record import RunRecord, gold_label, gold_of
from evaluation.run.checks import gold_coverage, gold_pages_in, retrieved_coverage

BASE = {
    "qid": "q", "stage": "dev", "version": "base", "question": "질문?", "reference_answer": "답",
    "retrieved_ids": ["a-1"], "retrieved": [], "context_sha256": None, "status": "ok", "answer": "답",
    "messages": [{"role": "user", "content": "본문"}],
}


def _passage(doc_id, page):
    return Passage(chunk_id=f"{doc_id}-{page}", doc_id=doc_id, source=f"{doc_id}.pdf", page=page, text="본문")


def test_gold_pages_count_every_source_document():
    item = QAItem(
        qid="q", split="dev", question="질문?", answer="답",
        sources=[{"doc_id": "a", "doc": "a.pdf", "pages": [1, 2]}, {"doc_id": "b", "doc": "b.pdf", "pages": [1]}],
    )
    # b 의 1쪽은 있지만 a 의 1쪽과 쪽 번호가 같아도 다른 문서라 a 쪽으로 세지 않는다
    assert gold_pages_in(item, [_passage("a", 2), _passage("b", 1)]) == [("a", 2), ("b", 1)]
    assert gold_label(gold_of(item)) == "a.pdf 1,2쪽 · b.pdf 1쪽"


def test_record_round_trip_keeps_multi_document_gold():
    obj = {
        **BASE,
        "gold": [{"doc_id": "a", "doc": "a.pdf", "pages": [1, 2]}, {"doc_id": "b", "doc": "b.pdf", "pages": [1]}],
        "gold_pages_retrieved": [["a", 2], ["b", 1]],
        "gold_pages_in_input": [["b", 1]],
    }
    record = RunRecord.from_json(obj)
    assert retrieved_coverage(record) == "일부" and gold_coverage(record) == "일부"
    assert RunRecord.from_json(record.to_json()) == record


def test_record_reads_old_single_document_files():
    old = {**BASE, "gold": {"doc_id": "a", "source": "a.pdf", "pages": [1, 2]}, "gold_pages_retrieved": [1, 2],
           "gold_pages_in_input": [1]}
    record = RunRecord.from_json(old)
    assert record.gold_pages == (("a", 1), ("a", 2)) and record.gold_pages_in_input == (("a", 1),)
    assert retrieved_coverage(record) == "전부" and gold_coverage(record) == "일부"
    assert record.to_json()["gold"] == [{"doc_id": "a", "doc": "a.pdf", "pages": [1, 2]}]
