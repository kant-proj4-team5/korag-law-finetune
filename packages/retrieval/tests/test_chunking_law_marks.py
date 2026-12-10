"""chunking.py 법령 정리 (2026-12-04): 줄바꿈 낀 개정 표시 · 날짜만 있는 표시 · 조 이동 표시 지우기, 시행일 줄을 머리말로 옮기기,
다른 조로 옮겨 비어 있는 조 번호 줄 지우기, 넘치는 항을 단어 중간이 아닌 자리에서 자르기."""

import pytest

from retrieval.chunking import Block, ChunkWriter, Line, clean_text, law_chunks, law_units


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("① 위원회를 둔다.<개\n정 2021. 1. 5.>", "① 위원회를 둔다."),  # PDF 줄바꿈이 '개정' 가운데에 들어간 표시
        ("1. 신청서<신\n설 2019. 6. 11., 2020. 9. 29.>", "1. 신청서"),
        ("② 삭제 <2021. 6. 8.>", "② 삭제"),
        ("③ 삭제 <2013. 3. 23., 2014.\n6. 25.>", "③ 삭제"),
        ("한다.\n[제6조에서 이동, 종전 제8조는 제10조로 이동<1994ㆍ2ㆍ14>]", "한다."),
        ("한다.\n[제2조에서 이동 <2021. 6. 8.>]", "한다."),
        ("⑩ 삭제<2021. 6. 8.>\n[본조신설 2013. 3. 23.]]", "⑩ 삭제"),  # ']]' 는 PDF 오타
    ],
)
def test_clean_text_removes_amendment_and_date_marks(text, expected):
    assert clean_text(text) == expected


@pytest.mark.parametrize("text", ["외국에서 취득한 사람\n<이하 생략>", "설치해야 한다. <단서 생략>", "제5조(정의) 「법」 제2조에 따른다."])
def test_clean_text_keeps_other_angle_text(text):
    assert clean_text(text) == text


def write(lines, part_limit=350, number=(30, 0), title="실태조사"):
    writer = ChunkWriter({"doc_id": "d_law", "doc": "법.pdf", "doc_type": "law", "split": "train"}, set(), len, 1200, part_limit)
    law_chunks({"doc_id": "d_law", "doc": "법.pdf"}, [Block("article", [Line(1, i, t) for i, t in enumerate(lines)], number=number, title=title)], writer)
    return writer


def test_effective_date_line_moves_to_every_chunk_heading():
    writer = write(["제30조(실태조사) ① 장관은 실태조사를 한다.", "② 시ㆍ도지사는 정보시스템을 운영한다.", "[시행일: 2024. 7. 10.] 제30조"])
    assert [row["text"] for row in writer.rows] == [
        "제30조(실태조사) [시행일: 2024. 7. 10.] ① 장관은 실태조사를 한다.",
        "제30조(실태조사) [시행일: 2024. 7. 10.] ② 시ㆍ도지사는 정보시스템을 운영한다.",
    ]
    assert all(row["search_heading"] == "법 제30조 실태조사 [시행일: 2024. 7. 10.]" for row in writer.rows)
    assert writer.removed_by_reason["effective_date_heading"] == 1


def test_effective_date_for_part_of_article_keeps_references():
    writer = write(["제56조의2(기금운용법인 등) ① 법인을 말한다.", "[시행일: 2025. 1. 1.]  제56조의2제1항 각 호 외의 부분, 제56조의2제2항"],
                   number=(56, 2), title="기금운용법인 등")
    assert writer.rows[0]["text"] == "제56조의2(기금운용법인 등) [시행일: 2025. 1. 1.] 제56조의2제1항 각 호 외의 부분, 제56조의2제2항 ① 법인을 말한다."


def test_effective_date_line_for_other_article_stops():
    with pytest.raises(ValueError):
        write(["제30조(실태조사) ① 장관은 실태조사를 한다.", "[시행일: 2024. 7. 10.] 제31조"])


def test_moved_article_number_line_is_removed():
    writer = write(["제3조의2(기획조정실장) ⑩ 삭제<2021. 6. 8.>", "제4조", "[종전 제4조는 제2조의2로 이동 <2020. 8. 25.>]"],
                   number=(3, 2), title="기획조정실장")
    assert [row["text"] for row in writer.rows] == ["제3조의2(기획조정실장) ⑩ 삭제"]
    assert writer.removed_by_reason["moved_article"] == 1


def test_long_paragraph_is_cut_at_sentence_end_not_at_pdf_line_end():
    # PDF 줄 끝('토' | '지분')이 아니라 문장 끝에서 자른다
    lines = ["① 첫 문장은 여기까지입니다. 둘째 문장은 보상받지 아니한 토", "지분에 대하여 지급한다."]
    writer = write(lines, part_limit=45)
    texts = [row["text"] for row in writer.rows]
    assert texts[0].endswith("여기까지입니다.")
    assert texts[1] == "제30조(실태조사) 둘째 문장은 보상받지 아니한 토\n지분에 대하여 지급한다."
    assert writer.removed_by_reason.total() == 0


def test_law_units_cut_long_item_at_subitem_then_comma_outside_brackets():
    lines = [Line(1, 0, "1. 다음 각 목의 것"), Line(1, 1, "가. 국가(지방자치단체, 공공기관을 포함한다), 법인, 단체"), Line(1, 2, "나. 개인")]
    size = lambda part: len(clean_text("\n".join(line.text for line in part)))
    units = law_units(lines, size, 20)
    texts = ["".join(piece.text for piece in unit) for unit in units]
    assert texts[0] == "1. 다음 각 목의 것"
    assert texts[1] == "가. 국가(지방자치단체, 공공기관을 포함한다), "  # 괄호 안 쉼표에서는 자르지 않는다
    assert texts[-1] == "나. 개인"
