"""BM25 검색기 테스트: 계약(순위 · 점수 · 빈 결과 · 오류), 조사 처리, 페이지 조각, 조각 합치기, 지문 예산 가드."""

import json

import pytest

from common.errors import IndexNotReadyError, RetrievalError
from common.types import Page
from retrieval import create_retriever
from retrieval.bm25 import BM25Retriever, page_passages, row_chunk


def law_row(order, paragraph, text, n_tokens=50, page=1, doc="d_law"):
    head = "제5조(시험의 면제) "
    return {"chunk_id": f"{doc}#{order:04d}", "doc_id": doc, "doc": "가상법.pdf", "kind": "hang",
            "group": f"{doc}|제5조|3", "art_no": "제5조", "art_title": "시험의 면제", "page_start": page,
            "text": f"{head}{paragraph} {text}", "n_tokens": n_tokens, "search_heading": "가상법 제5조 시험의 면제"}


def case_row(order, kind, text, n_tokens=50, page=10, doc="d_case"):
    return {"chunk_id": f"{doc}#{order:04d}", "doc_id": doc, "doc": "사례집.pdf", "kind": kind,
            "group": f"{doc}|22-0001", "case_ids": ["22-0001"], "page_start": page,
            "text": f"[안건 22-0001 {kind}]\n{text}", "n_tokens": n_tokens,
            "search_heading": "사례집 22-0001 민원인 - 작업실 이용 절차"}


def build(rows, **options):
    return BM25Retriever([row_chunk(row) for row in rows], **options)


def test_pages_follow_contract_and_josa():
    pages = [Page(doc_id="a", source="a.pdf", page=1, text="야간 작업실은 전날 17시까지 승인을 받아야 한다."),
             Page(doc_id="b", source="b.pdf", page=1, text="출장 여비는 복귀 후 5일 이내에 정산한다.")]
    r = create_retriever(pages)
    res = r.retrieve("작업실 승인은 언제까지?", 2)
    assert res[0].doc_id == "a" and [p.rank for p in res] == list(range(1, len(res) + 1))
    assert [p.score for p in res] == sorted((p.score for p in res), reverse=True)
    assert [p.chunk_id for p in r.retrieve("작업실 승인은 언제까지?", 2)] == [p.chunk_id for p in res]
    assert r.retrieve("zzzz qqqq", 3) == [] and r.retrieve("작업실", 0) == []
    with pytest.raises(RetrievalError):
        r.retrieve("  ", 3)
    with pytest.raises(IndexNotReadyError):
        create_retriever([])


def test_page_passages_keep_all_text():
    text = ("가나다라 마바사아 " * 120).strip() + "\n끝 문장"
    pieces = list(page_passages(Page(doc_id="a", source="a.pdf", page=3, text=text)))
    assert len(pieces) > 1 and all(p.page == 3 and p.pages == [3] for p in pieces)  # #42: 한 쪽 조각도 pages 를 채운다
    assert "".join(p.text for p in pieces).replace(" ", "").replace("\n", "") == text.replace(" ", "").replace("\n", "")


def test_two_paragraphs_in_top_expand_to_whole_article():
    rows = [law_row(1, "①", "응시자는 필기시험을 면제받을 수 있다."),
            law_row(2, "②", "면제 신청서는 접수기간에 낸다."),
            law_row(3, "③", "필기시험 면제는 한 번만 받을 수 있다.")]
    [passage] = build(rows).retrieve("필기시험 면제", 3)
    assert passage.chunk_id == "d_law#0001+0002+0003" and passage.page == 1 and passage.rank == 1
    assert passage.text.count("제5조(시험의 면제)") == 1  # 둘째 조각부터 조 머리말을 지운다
    assert passage.text.splitlines()[1].startswith("②")


def test_case_pieces_merge_in_order_with_answer_and_gap():
    rows = [case_row(1, "질의요지", "작업을 하려면 무엇이 필요한지?"),
            case_row(2, "회답", "전날까지 승인을 받아야 합니다."),
            case_row(3, "이유", "승인 제도는 안전 관리를 위한 것으로 출입 기록을 남깁니다."),
            case_row(4, "이유", "따라서 사전 승인 없이 이용할 수 없습니다."),
            case_row(5, "이유", "아울러 다른 의견이 있습니다."),
            case_row(6, "관계법령", "작업규정\n제2조(출입 기록) 출입 기록은 1년간 보관한다.")]
    [passage] = build(rows).retrieve("출입 기록 보관", 1)
    lines = passage.text.splitlines()
    assert lines[0] == "[안건 22-0001 회답]"  # 사례 조각이 들어오면 회답을 원문 순서대로 앞에 넣는다
    assert lines.index("(중략)") > lines.index("[안건 22-0001 이유]")  # 이유(3)와 관계법령(6) 사이가 떨어져 있다
    assert passage.chunk_id == "d_case#0002+0003+0006"


def test_chunk_passage_pages_come_from_chunk_row():
    """#42 계약: 청크 지문의 pages 는 청크 행의 pages. OCR 청크 파일처럼 pages 칸이 없으면 [page_start]."""
    spanning = {**law_row(1, "①", "응시자는 필기시험을 면제받을 수 있다.", page=3), "pages": [3, 4]}
    passage = row_chunk(spanning).passage
    assert (passage.page, passage.pages, passage.all_pages) == (3, [3, 4], [3, 4])
    ocr = law_row(2, "②", "면제 신청서는 접수기간에 낸다.", page=7)  # pages 칸 없음
    assert row_chunk(ocr).passage.pages == [7]


def test_merged_passage_pages_cover_every_piece():
    """#42 계약: 합친 지문의 pages 는 모든 조각이 걸친 쪽 전부(오름차순, 중복 없음). page 는 원문 순서 첫 조각의 쪽."""
    rows = [case_row(1, "질의요지", "작업을 하려면 무엇이 필요한지?", page=10),
            {**case_row(2, "회답", "전날까지 승인을 받아야 합니다.", page=10), "pages": [10]},
            {**case_row(3, "이유", "승인 제도는 안전 관리를 위한 것으로 출입 기록을 남깁니다.", page=11), "pages": [11, 12]},
            # 4 · 5번은 지문에 들지 않는 조각이다. 고른 조각에 없는 99쪽에 두어, 안 고른 조각의 쪽이 섞이면 잡히게 한다.
            case_row(4, "이유", "따라서 사전 승인 없이 이용할 수 없습니다.", page=99),
            case_row(5, "이유", "아울러 다른 의견이 있습니다.", page=99),
            {**case_row(6, "관계법령", "작업규정\n제2조(출입 기록) 출입 기록은 1년간 보관한다.", page=12), "pages": [12, 13]}]
    [passage] = build(rows).retrieve("출입 기록 보관", 1)
    assert passage.chunk_id == "d_case#0002+0003+0006"
    assert (passage.page, passage.pages, passage.all_pages) == (10, [10, 11, 12, 13], [10, 11, 12, 13])


def test_budget_guard_skips_passage_that_overflows():
    rows = [law_row(1, "①", "보증금 반환 보증금 반환", n_tokens=700, doc="d_a"),
            law_row(1, "①", "보증금 반환", n_tokens=600, doc="d_b"),
            law_row(1, "①", "보증금", n_tokens=300, doc="d_c")]
    res = build(rows, merge=False, budget=1200).retrieve("보증금 반환", 3)
    assert [p.doc_id for p in res] == ["d_a", "d_c"] and [p.rank for p in res] == [1, 2]
    assert [p.doc_id for p in build(rows, merge=False, budget=None).retrieve("보증금 반환", 3)] == ["d_a", "d_b", "d_c"]


def test_budget_guard_counts_prompt_header_per_passage():
    rows = [law_row(1, "①", "보증금 반환", n_tokens=290, doc=f"d_{name}") for name in "abcd"]
    # 본문만 세면 4 × 290 = 1,160 이라 다 들어가지만, 지문마다 머리말 몫(12 + 파일명 '가상법.pdf' 7자)을 더하면 넷째가 1,200을 넘는다
    assert [p.doc_id for p in build(rows, budget=1200).retrieve("보증금 반환", 4)] == ["d_a", "d_b", "d_c"]


def test_from_corpus_uses_chunk_files_only_for_corpus_documents(tmp_path):
    rows = [law_row(1, "①", "응시자는 필기시험을 면제받을 수 있다.", doc="a"),
            law_row(1, "①", "필기시험 면제 규정", doc="c")]
    (tmp_path / "chunks_train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    pages = [Page(doc_id="a", source="a_원본.pdf", page=1, text="무시되는 페이지 본문 필기시험"),
             Page(doc_id="b", source="b.pdf", page=2, text="필기시험 일정은 공고한다.")]
    res = BM25Retriever.from_corpus(pages, tmp_path).retrieve("필기시험 면제", 5)
    assert {p.chunk_id for p in res} == {"a#0001", "b-p2-0"}  # 코퍼스에 없는 문서 c 는 넣지 않는다
    assert next(p for p in res if p.doc_id == "a").source == "a_원본.pdf"  # 출처는 코퍼스 파일명


def test_doc_info_moves_to_passages_but_is_not_indexed(tmp_path):
    """계약: Page 의 doc_type · metadata 를 Passage 에 그대로 옮긴다. 색인에는 넣지 않는다 (parquet 파일 이름 = 분할 정보)."""
    rows = [law_row(1, "①", "응시자는 필기시험을 면제받을 수 있다.", doc="a"),
            law_row(2, "②", "면제 신청서는 접수기간에 낸다.", doc="a")]
    (tmp_path / "chunks_train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    metadata = {"parquet": {"repo": "LDCC/korag", "file": "sources/validation-00000-of-00001.parquet", "file_size": 1,
                            "file_rows": 1, "row_index": None, "category": "law"},
                "pdf": {"producer": "x", "creation_date": "2024-06-29T00:27:23+09:00"}}
    pages = [Page(doc_id="a", source="a.pdf", page=1, text="본문", doc_type="법률", metadata=metadata),
             Page(doc_id="b", source="b.pdf", page=2, text="필기시험 일정은 공고한다.", doc_type="부령", metadata=metadata),
             Page(doc_id="c", source="c.pdf", page=1, text="필기시험 안내")]
    r = BM25Retriever.from_corpus(pages, tmp_path)
    res = {p.doc_id: p for p in r.retrieve("필기시험 면제", 5)}
    assert res["a"].chunk_id == "a#0001+0002"  # 합친 지문도 문서 정보를 가진다
    for doc_id, page in (("a", pages[0]), ("b", pages[1]), ("c", pages[2])):
        assert (res[doc_id].doc_type, res[doc_id].metadata) == (page.doc_type, page.metadata)
    assert r.retrieve("validation parquet korag", 5) == []  # 문서 정보 단어로는 아무것도 찾지 못한다
    assert BM25Retriever([row_chunk(rows[0])]).retrieve("필기시험", 1)[0].doc_type is None  # 코퍼스 없이 만들면 None


def test_langchain_round_trip_keeps_doc_info():
    from retrieval import documents_to_passages

    page = Page(doc_id="a", source="a.pdf", page=1, text="야간 작업실 승인", doc_type="법률",
                metadata={"pdf": {"producer": "x"}})
    r = create_retriever([page])
    passages = r.retrieve("작업실 승인", 1)
    assert documents_to_passages(r.as_langchain(1).invoke("작업실 승인")) == passages