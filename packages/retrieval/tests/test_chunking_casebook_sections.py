"""chunking.py 사례집 구성별 청킹 규칙: 글 순서 바로잡기, 수식 되살리기, 뒤표지 지우기, 관계법령 절 자르기, 겹치는 청크 표시 등."""

import pytest

from retrieval.chunking import (
    Block,
    ChunkWriter,
    Line,
    case_paragraphs,
    cut_law_clauses,
    mark_duplicate_chunks,
    reading_order,
    restore_equation,
    split_case,
    strip_footnote_marks,
)

HEIGHT = 842.0  # A4 높이(pt). 본문 영역은 높이의 9.5% ~ 90%


def block(name, top, bottom):
    return {"name": name, "lines": [{"bbox": (90.0, top, 500.0, bottom), "spans": [{"text": name, "size": 10.8}]}]}


def test_reading_order_moves_upper_part_stored_later_to_the_front():
    # 578쪽처럼 아래 '건축법 시행령' 블록이 위쪽 별표 뒷부분보다 먼저 저장된 쪽
    stored = [block("건축법 시행령", 370, 380), block("[별표 1]", 392, 402), block("6)~17) (생략)", 95, 105), block("나. 복합용도", 208, 340)]
    assert [b["name"] for b in reading_order(stored, HEIGHT, None)] == ["6)~17) (생략)", "나. 복합용도", "건축법 시행령", "[별표 1]"]


def test_reading_order_keeps_side_by_side_columns_as_stored():
    # 표의 옆 칸처럼 세로로 겹치는 블록은 저장 순서를 건드리지 않는다
    stored = [block("왼쪽 칸", 100, 300), block("아래 줄", 310, 320), block("오른쪽 칸", 120, 280)]
    assert reading_order(stored, HEIGHT, None) is stored


def test_restore_equation_rebuilds_sigma_fraction():
    sigma, i, eq, one, n, p, m, a = (chr(code) for code in (0xE067, 0xE0ED, 0xE047, 0xE034, 0xE0F2, 0xE00F, 0xE00C, 0xE0E5))
    text = f"Swa = {sigma}\n{i}{eq}{one}\n{n}\n{p}{i}{a}\n{m}{i}{a} × 10,000\n여기서 Pia는"
    assert restore_equation(text) == "Swa = Σ(i=1~n) Pia/Mia × 10,000\n여기서 Pia는"


def test_restore_equation_stops_on_unknown_glyph():
    with pytest.raises(ValueError):
        restore_equation("계산식 " + chr(0xE999))


def test_colophon_page_is_removed_from_last_case():
    rows = [Line(1, 0, "질의제목"), Line(1, 1, "▶ 안건번호 23-0317"), Line(1, 2, "3. 이유"), Line(1, 3, "본문입니다.")]
    rows += [Line(2, k, text) for k, text in enumerate(["2023", "법령해석 사례집(상)", "편집ㆍ발행", "법제처 법령해석총괄과"])]
    writer = ChunkWriter({"doc_id": "d_case"}, set(), len, 1200, 350)
    sections, _ = split_case(Block("case", rows, page=1, case_ids=["23-0317"]), writer)
    assert [line.text for line in sections["이유"]] == ["본문입니다."]
    assert writer.removed_by_reason["colophon"] == 4


def test_law_clauses_are_cut_only_outside_brackets():
    lines = [
        Line(1, 0, "가) 철거(공익사업의 경우에는 포함한다)되는 경우에는 그 소유자는"),
        Line(1, 1, "토지를 말하되, 공익사업을 위하여 신축할 수 있다."),
    ]
    units = cut_law_clauses(lines)
    assert ["".join(piece.text for piece in unit) for unit in units] == [
        "가) 철거(공익사업의 경우에는 포함한다)되는 경우에는 ",  # 괄호 안 '경우에는' 에서는 자르지 않는다
        "그 소유자는토지를 말하되, ",
        "공익사업을 위하여 신축할 수 있다.",
    ]
    assert units[1][0].offset == len(units[0][0].text)  # 줄 안에서 자른 조각은 원문 위치를 갖는다


def test_duplicate_body_is_marked_not_removed():
    rows = [
        {"chunk_id": "d#0001", "text": "[안건 23-0331 관계법령]\n청원법 제4조 본문"},
        {"chunk_id": "d#0002", "text": "[안건 23-0353 관계법령]\n청원법  제4조\n본문"},
        {"chunk_id": "d#0003", "text": "[안건 23-0398 관계법령]\n다른 본문"},
    ]
    mark_duplicate_chunks(rows)
    assert [row.get("dup_of") for row in rows] == [None, "d#0001", None]


def test_footnote_marks_glued_or_after_ho_are_removed():
    text = "결정180)181)해야 하고 제6호522)에 따른 가목1)"
    assert strip_footnote_marks(text, {"180", "181", "522"}) == "결정해야 하고 제6호에 따른 가목1)"


def test_subheading_starts_paragraph_and_short_paragraph_before_it_goes_back():
    long_text = "가" * 70
    lines = [
        Line(1, 0, long_text, paragraph_start=True),
        Line(1, 1, "짧은 문단입니다.", paragraph_start=True),
        Line(1, 2, "나. 질의 나에 대해"),
        Line(1, 3, long_text, paragraph_start=True),
    ]
    paragraphs = case_paragraphs(lines, len)
    assert [[line.index for line in paragraph] for paragraph in paragraphs] == [[0, 1], [2, 3]]
