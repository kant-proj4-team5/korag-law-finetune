"""3단계 집계: 4칸, 실패 원인, 판정 미완료, 가림 푼 판정, 근거 위치."""

import json

from common.constants import MAX_NEW_TOKENS
from common.types import QAItem
from evaluation import CRITERIA
from evaluation.record import RunRecord
from evaluation.report.tally import char_f1, source_overlap, unsupported_citations, value_match


def test_criteria_have_names_and_descriptions():
    assert all(k and v for k, v in CRITERIA.items())


def test_compare_counts_four_way_and_keeps_failures_out(fakes, artifacts, h):
    ev = h.dev_runs(fakes, fail={("sft", "d3")})
    table = {("base", "d1"): "Y", ("base", "d2"): "N", ("sft", "d1"): "N", ("sft", "d2"): "Y", ("base", "d3"): "Y"}
    h.judge(artifacts, "dev", lambda v, q: table[(v, q)])
    report = ev.compare("dev")
    assert "### 4칸 집계\n\n|  | 파인튜닝 (base VS sft) |" in report
    assert "| 개선 | 1 |" in report and "| 악화 | 1 |" in report and "| 둘 다 충족 | 0 |" in report
    assert "| 분모 (4칸 합) | 2 |" in report
    assert "| 제외: 호출 실패로 제외 | 1 |" in report and "| 제외: 판정 미완료 | 0 |" in report
    assert f"| {h.C} | {CRITERIA[h.C]} | 2 / 3 | 1 / 2 |" in report  # 분모 = 응답 성공 · 판정 완료 문항
    assert "| base | 0 | 0 | 0 | 1 | 1 |" in report and "| sft | 1 | 0 | 0 | 1 | 2 |" in report  # 개발 문항 실패 원인


def test_final_failure_causes_follow_the_order(fakes, artifacts, h):
    retriever = fakes.Retriever({"f2": [fakes.passage("t", 1, 1)]})  # f2: 근거 문서가 검색되지 않음
    ev = h.evaluator(
        fakes, fakes.Generator(fail={("sft", "f3")}, use_first=True), retriever=retriever, overlap_count=0
    )  # f1: 2쪽이 입력에서 빠짐
    ev.run("final", "base")
    ev.run("final", "sft")
    h.sheets(ev, "final")
    h.judge(artifacts, "final", lambda v, q: "Y" if v == "base" else "N")
    report = ev.compare("final")
    assert "| base | 0 | 0 | 0 | 0 | 0 | 0 |" in report and "| sft | 1 | 1 | 1 | 3 | 0 | 6 |" in report
    causes = {r["qid"]: r["sft_cause"] for r in h.read_csv(artifacts / "judge_final.csv")[1]}
    assert causes == {
        "f1": "입력 구성 누락",
        "f2": "검색 근거 부족",
        "f3": "실행 실패",
        "f4": "원인 대조 필요",
        "f5": "원인 대조 필요",
        "f6": "원인 대조 필요",
    }


def test_compare_does_not_count_unjudged_items_as_failures(fakes, artifacts, h):
    report = h.dev_runs(fakes).compare("dev")
    assert "판정 미완료 3" in report and "(분모 0)" in report
    _, rows = h.read_csv(artifacts / "judge_dev.csv")
    assert len(rows) == 3 and rows[0][f"base_{h.C}"] == ""


def test_unblinded_sheet_has_version_columns_and_marks_not_applicable(fakes, artifacts, h):
    ev = h.evaluator(fakes, overlap_count=0)
    ev.run("dev", "base")
    ev.run("dev", "sft")
    h.sheets(ev, "dev", applies=lambda q: "N" if q == "d1" else "Y")  # d1 은 기준이 해당하지 않는다
    h.judge(artifacts, "dev", lambda v, q: "Y")
    ev.compare("dev")
    header, rows = h.read_csv(artifacts / "judge_dev.csv")
    assert f"base_{h.C}" in header and f"sft_{h.C}" in header
    for r in rows:
        assert r[f"base_{h.C}"] == ("-" if r["qid"] == "d1" else "Y")


def test_gold_coverage_uses_a_version_that_answered(fakes, artifacts, h):
    retriever = fakes.Retriever({"f2": [fakes.passage("t", 1, 1)]})
    ev = h.evaluator(fakes, fakes.Generator(fail={("base", "f2")}), retriever=retriever, overlap_count=0)
    ev.run("final", "base")
    ev.run("final", "sft")
    h.sheets(ev, "final")
    rows = {r["qid"]: r for s in ("j1", "j2") for r in h.read_csv(artifacts / f"judge_final_{s}.csv")[1]}
    assert rows["f2"]["gold_in_input"] == "없음"  # base 는 실패했지만 sft 의 입력으로 안다


def test_report_counts_answers_cut_at_the_output_limit_with_base_only(fakes, artifacts, h):
    gen = fakes.TokenGenerator({"d1": MAX_NEW_TOKENS, "d2": 40, "d3": 100}, fail={("base", "d3")})
    h.evaluator(fakes, gen).run("dev", "base")
    report = h.evaluator(fakes, gen).compare("dev")
    assert "| base | 3 | 2 | 1 | model_timeout 1 |" in report  # d3 는 호출 실패라 끊김 분모에서 빠진다
    assert f"| 1 / 2 | {(MAX_NEW_TOKENS + 40) // 2} / {MAX_NEW_TOKENS} |" in report  # 중앙값 · 최대


def test_report_marks_output_limit_unknown_when_tokens_are_not_reported(fakes, artifacts, h):
    h.evaluator(fakes).run("dev", "base")
    report = h.evaluator(fakes).compare("dev")
    assert "| 확인 안 됨 | 확인 안 됨 |" in report


def test_unblinded_sheet_marks_answers_cut_at_the_limit(fakes, artifacts, h):
    ev = h.evaluator(fakes, fakes.TokenGenerator({"d1": MAX_NEW_TOKENS, "d2": 40}), overlap_count=0)
    ev.run("dev", "base")
    ev.run("dev", "sft")
    h.sheets(ev, "dev")
    h.judge(artifacts, "dev", lambda v, q: "Y")
    ev.compare("dev")
    rows = {r["qid"]: r for r in h.read_csv(artifacts / "judge_dev.csv")[1]}
    assert rows["d1"]["base_hit_max_tokens"] == "Y" and rows["d2"]["sft_hit_max_tokens"] == "N"
    assert rows["d3"]["base_hit_max_tokens"] == "확인 안 됨"


def test_report_shows_answer_length_ratio_and_source_overlap(fakes, artifacts, h):
    ev = h.evaluator(fakes, overlap_count=0)
    ev.run("dev", "base")
    ev.run("dev", "sft")
    report = ev.compare("dev")
    # 가짜 답 "base 답 d1"(공백 빼고 7글자) / 참고 답 "답 d1"(3글자) = 2.33, sft 는 6글자라 2.00. 지문("개발 원문 1쪽")과 겹치는 조각은 없다
    assert "| base | 3 | 2.33 | 0.00 |" in report and "| sft | 3 | 2.00 | 0.00 |" in report
    h.sheets(ev, "dev")
    h.judge(artifacts, "dev", lambda v, q: "Y")
    ev.compare("dev")
    rows = {r["qid"]: r for r in h.read_csv(artifacts / "judge_dev.csv")[1]}
    assert rows["d1"]["base_length_ratio"] == "2.33" and rows["d1"]["sft_source_overlap"] == "0.00"


def test_source_overlap_ignores_the_question_text():
    row = _row("기한은 7일 이내", "참고", "신고는 7일 이내에 한다", question="기한은?")
    # 질문 문장을 빼고 보므로 '기한' 조각은 겹침으로 세지 않는다
    assert round(source_overlap(row), 2) == round(
        len({"7일", "일이", "이내"}) / len({"기한", "한은", "은7", "7일", "일이", "이내"}), 2
    )


def _row(answer, reference, context, question="질문?", gold=None):
    """지표 계산용 실행 결과 한 줄 (응답 성공, user 메시지 = 지문 + 질문)."""
    return RunRecord.from_json(
        {
            "qid": "q",
            "stage": "dev",
            "version": "base",
            "question": question,
            "reference_answer": reference,
            "gold": {"doc_id": "d", "source": "d.pdf", "pages": [1]} if gold is None else gold,
            "retrieved_ids": [],
            "retrieved": [],
            "gold_pages_retrieved": [],
            "gold_pages_in_input": [],
            "context_sha256": None,
            "status": "ok",
            "answer": answer,
            "messages": [{"role": "user", "content": f"본문: {context}\n질문: {question}"}],
        }
    )


def test_value_match_counts_numbers_in_both_reference_and_context():
    row = _row("개회일 10일 전에 알린다", "개회일 10일 전에 알리고 7일 이내 답한다", "개회일 10일 전 … 7일 이내 … 30일")
    assert value_match(row) == (1, 2)  # 10일 은 있고 7일 은 빠짐. 30일 은 참고 답에 없어 세지 않는다


def test_unsupported_citations_lists_articles_not_in_context():
    row = _row("제16조 와 제 99 조 에 따라", "참고", "제16조 ② 개회일 10일 전")
    assert unsupported_citations(row) == ["제99조"]


def test_char_f1_is_one_for_same_text_and_none_without_answer():
    assert char_f1(_row("가나다", "가 나 다", "x")) == 1.0
    assert char_f1(_row("", "가나다", "x")) is None


def test_report_breaks_down_by_question_type_when_types_file_exists(fakes, artifacts, h):
    ev = h.dev_runs(fakes)
    assert "dev_question_types.json 없음" in ev.compare("dev")
    (artifacts / "dev_question_types.json").write_text(
        json.dumps({"d1": "정보 추출", "d2": "정보 추출", "d3": "복합 질문"}, ensure_ascii=False), encoding="utf-8"
    )
    h.judge(artifacts, "dev", lambda v, q: "N" if (v, q) == ("sft", "d3") else "Y")
    report = ev.compare("dev")
    assert "| 질문 유형 | 판정 문항 | 파인튜닝 (base VS sft)<br>개선 | 파인튜닝 (base VS sft)<br>악화 |" in report
    page = (artifacts / "report_dev.html").read_text(encoding="utf-8")
    # 머리글 2단: 윗줄은 비교 이름 한 칸(개선 · 악화 두 열), 아랫줄은 개선 · 악화
    assert '<th rowspan="2">질문 유형</th>' in page and '<th colspan="2">파인튜닝 (base VS sft)</th>' in page
    assert '<th class="num">개선</th><th class="num">악화</th>' in page
    assert "| 복합 질문 | 1 | 0 | 1 |" in report and "| 정보 추출 | 2 | 0 | 0 |" in report


def test_value_and_citation_checks_do_not_match_inside_other_numbers():
    assert value_match(_row("11일 이내", "1일 이내", "1일 이내 … 11일")) == (0, 1)
    row = _row("제1조 와 제7조의2 에 따라", "참고", "제10조 · 제7조의2 · 제1조의2")
    assert unsupported_citations(row) == ["제1조"]  # 지문의 제10조 · 제1조의2 는 제1조 가 아니다


def test_context_metrics_skip_items_without_evidence():
    # 지문 없이 부른 예외 문항: user 메시지에 남는 지시문을 지문으로 세지 않는다
    row = _row("제1조 에 따라 10일 이내", "10일 이내", "제1조 10일 이내", gold=[])
    assert source_overlap(row) is None and value_match(row) is None and unsupported_citations(row) is None
    assert char_f1(row) is not None


def test_report_shows_items_without_evidence_in_a_separate_shape_row(fakes, artifacts, h):
    ex = QAItem(qid="x1", split="dev", sources=[], question="질문 x1", answer="법 관련 질문만 답합니다")
    ev = h.evaluator(fakes, data=fakes.Data([*fakes.Data().items, ex]))
    ev.run("dev", "base")
    ev.run("dev", "sft")
    report = ev.compare("dev")
    # 일반 행은 근거 문서가 있는 3문항만, 예외 행은 지문 비교 세 칸이 '해당 없음'
    assert "| base | 3 | 2.33 | 0.00 |" in report
    assert "| base · 예외 문항 | 1 |" in report and "| 해당 없음 | 해당 없음 | 해당 없음 |" in report
