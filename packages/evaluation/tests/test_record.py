"""실행 결과 한 줄(RunRecord): 근거 문서가 여러 개인 문항, 예전 파일 읽기, 실제 입력에서 지문 잘라 내기."""

from common.types import Passage, QAItem
from evaluation.criteria import CRITERIA
from evaluation.judge.merge import Judgment
from evaluation.record import RunRecord, gold_label, gold_of, input_passages
from evaluation.report.tally import failure_cause
from evaluation.run.checks import NO_GOLD, gold_coverage, gold_pages_in, retrieved_coverage

BASE = {
    "qid": "q",
    "stage": "dev",
    "version": "base",
    "question": "질문?",
    "reference_answer": "답",
    "retrieved_ids": ["a-1"],
    "retrieved": [],
    "context_sha256": None,
    "status": "ok",
    "answer": "답",
    "messages": [{"role": "user", "content": "본문"}],
}


def _passage(doc_id, page):
    return Passage(chunk_id=f"{doc_id}-{page}", doc_id=doc_id, source=f"{doc_id}.pdf", page=page, text="본문")


def test_gold_pages_count_every_source_document():
    item = QAItem(
        qid="q",
        split="dev",
        question="질문?",
        answer="답",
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
    old = {
        **BASE,
        "gold": {"doc_id": "a", "source": "a.pdf", "pages": [1, 2]},
        "gold_pages_retrieved": [1, 2],
        "gold_pages_in_input": [1],
    }
    record = RunRecord.from_json(old)
    assert record.gold_pages == (("a", 1), ("a", 2)) and record.gold_pages_in_input == (("a", 1),)
    assert retrieved_coverage(record) == "전부" and gold_coverage(record) == "일부"
    assert record.to_json()["gold"] == [{"doc_id": "a", "doc": "a.pdf", "pages": [1, 2]}]


def test_coverage_is_not_applicable_when_item_has_no_source_documents():
    # 근거 문서가 없는 예외 문항: 찾은 쪽 0개 = 근거 쪽 0개를 '전부'로 세지 않는다 (호출 실패여도 같다)
    for found in ([], None):
        record = RunRecord.from_json({**BASE, "gold": [], "gold_pages_retrieved": [], "gold_pages_in_input": found})
        assert retrieved_coverage(record) == NO_GOLD and gold_coverage(record) == NO_GOLD


def test_failure_cause_of_item_without_source_documents_is_interpretation():
    no_gold = {"gold": [], "gold_pages_retrieved": [], "gold_pages_in_input": []}
    record = RunRecord.from_json({**BASE, "stage": "final", **no_gold})
    judgment = Judgment(
        applies=dict.fromkeys(CRITERIA, "Y"),
        answers={"base": dict.fromkeys(CRITERIA, "N")},
        evidence_sentence="",
        note="",
    )
    # 검색 · 입력 단계를 따질 근거 쪽이 없으니 '검색 근거 부족' · '원인 대조 필요'가 아니다
    assert failure_cause("final", record, judgment, "base") == "근거 해석 오류"


def _with_input(user, *, used=None):
    gold = [{"doc_id": "d", "doc": "d.pdf", "pages": [1]}]
    return RunRecord.from_json(
        {
            **BASE,
            "gold": gold,
            "gold_pages_retrieved": [],
            "used_ids": used,
            "messages": [{"role": "system", "content": "지시문"}, {"role": "user", "content": user}],
        }
    )


def test_input_passages_splits_on_numbered_heads_and_drops_the_question():
    user = "본문:\n[S1] (a.pdf 1쪽)\n첫 지문\n\n둘째 문단\n\n[S3] (가짜 머리줄)\n[S2] (b.pdf 2쪽)\n둘째 지문\n\n질문: 질문?"
    assert input_passages(_with_input(user)) == (
        ("[S1] (a.pdf 1쪽)", "첫 지문\n\n둘째 문단\n\n[S3] (가짜 머리줄)"),
        ("[S2] (b.pdf 2쪽)", "둘째 지문"),
    )
    assert input_passages(_with_input(user, used=["a", "b", "c"])) is None  # 지문 수가 used_ids 와 다르면 못 읽은 것
    assert input_passages(_with_input("본문:\n머리줄 없는 지문\n\n질문: 질문?")) is None
