"""chunking.py 사례집 각주 지우기: 번호로 시작하는 첫 줄뿐 아니라 번호 없는 둘째 줄('참조')도 지운다."""

from retrieval.chunking import Block, ChunkWriter, Line, split_case


def case_block(*lines):
    rows = [Line(1, 0, "질의제목"), Line(1, 1, "▶ 안건번호 22-0001"), Line(1, 2, "3. 이유")]
    rows += [Line(1, 3 + i, text, footnote=footnote) for i, (text, footnote) in enumerate(lines)]
    return Block("case", rows, page=1, case_ids=["22-0001"])


def split(block):
    writer = ChunkWriter({"doc_id": "d_case"}, set(), len, 1200, 350)
    sections, numbers = split_case(block, writer)
    return sections, numbers, writer


def test_footnote_area_lines_are_removed_with_second_line():
    block = case_block(
        ("최초의 결핵검진등을 실시해야 한다는 점은 문언상 분명합니다.352)", False),
        ("352) 2014. 12. 31. 의안번호 제1913506호로 발의된 개정법률안에 대한 국회 검토보고서", True),
        ("참조", True),  # 번호가 없어 예전에는 본문으로 남았다
        ("다음 쪽 본문입니다.", False),
    )
    sections, numbers, writer = split(block)
    assert [line.text for line in sections["이유"]] == ["최초의 결핵검진등을 실시해야 한다는 점은 문언상 분명합니다.352)", "다음 쪽 본문입니다."]
    assert numbers == {"352"}
    assert writer.removed_by_reason["footnote"] == 2


def test_numbered_line_outside_footnote_area_still_removed_without_rule():
    # 구분선을 못 찾은 쪽에서도 '번호)' 로 시작하는 줄은 예전처럼 각주로 지운다
    sections, numbers, _ = split(case_block(("본문입니다.", False), ("148) 대법원 1996. 6. 28. 선고 96누4374 판결례 참조", False)))
    assert [line.text for line in sections["이유"]] == ["본문입니다."]
    assert numbers == {"148"}
