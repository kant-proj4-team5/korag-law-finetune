"""한 페이지 보고서: 비교표 집계를 HTML 로 옮기고, 문항마다 답 · 판정 · 4칸을 카드로 담는다."""

from evaluation.files import report_html_path
from evaluation.report.html import AnswerView, ItemView, write_html


def test_html_report_is_written_with_the_markdown_report_before_judging(fakes, artifacts, h):
    ev = h.evaluator(fakes, overlap_count=0)
    ev.run("dev", "base")
    ev.run("dev", "sft")
    ev.compare("dev")
    page = report_html_path("dev").read_text(encoding="utf-8")
    assert '>실행 결과 (평가 문항 전체)</h2>' in page and "<th>실행</th>" in page  # 비교표 표가 HTML 표로
    # 집계 맨 앞 목차가 제목 id 로 이어진다
    assert '<nav class="toc">' in page and '<a href="#s-1">' in page and '<h2 id="s-1">' in page
    assert '<th class="num">전체</th>' in page and '<td class="num">3</td>' in page  # 숫자 열은 오른쪽 정렬
    assert '<td class="time">' in page and "td:first-child, td.time { white-space: nowrap; }" in page  # 꺾이지 않는 칸
    assert page.count('<details class="item"') == 3  # 개발 문항 셋
    assert 'id="outcome"' not in page  # 판정 전에는 4칸 필터가 없다
    assert "base 답 d1" in page and "sft 답 d1" in page


def test_html_report_shows_outcomes_and_verdicts_after_judging(fakes, artifacts, h):
    ev = h.dev_runs(fakes, fail={("sft", "d3")})
    table = {("base", "d1"): "Y", ("base", "d2"): "N", ("sft", "d1"): "N", ("sft", "d2"): "Y", ("base", "d3"): "Y"}
    h.judge(artifacts, "dev", lambda v, q: table[(v, q)])
    ev.compare("dev")
    page = report_html_path("dev").read_text(encoding="utf-8")
    cards = {c.split(" ", 1)[0]: c for c in page.split('data-find="')[1:]}  # data-find 는 "문항 id 질문"
    assert "파인튜닝 · 악화" in cards["d1"] and "파인튜닝 · 개선" in cards["d2"]
    assert "파인튜닝 · 호출 실패로 제외" in cards["d3"] and "실패 원인: 실행 실패" in cards["d3"]
    assert f">{h.C} Y</span>" in cards["d1"] and f">{h.C} N</span>" in cards["d1"]  # base Y · sft N
    assert 'id="outcome"' in page


def test_html_report_escapes_text_from_data():
    answer = AnswerView(status="ok", text="<b>답</b>", verdicts={}, cause="", ragas={"context_recall": 0.5})
    item = ItemView(
        qid="q1",
        question="<script>alert(1)</script>",
        reference="참고",
        gold="a.pdf 1쪽",
        judged_by="",
        outcomes={},
        answers={"base": answer},
        evidence_sentence="",
        note="",
    )
    path = write_html(
        "dev", "# 비교표 (dev)\n\n## 절\n\n| 칸 | `값` |\n|---|---|\n| 1 | <i>2</i> |\n\n- 목록\n", [item], []
    )
    page = path.read_text(encoding="utf-8")
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page and "<script>alert(1)" not in page
    assert "&lt;b&gt;답&lt;/b&gt;" in page and "&lt;i&gt;2&lt;/i&gt;" in page
    assert "<th><code>값</code></th>" in page and "<li>목록</li>" in page
    assert "문맥 재현율 0.50" in page
