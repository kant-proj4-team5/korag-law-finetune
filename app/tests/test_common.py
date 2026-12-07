"""공통 계약 테스트 (계약 관리자)."""

import pytest

from common.checks import validate_preference_pairs, validate_split
from common.errors import DataValidationError
from common.io import read_jsonl
from common.tokens import render_qwen3_prompt
from common.types import Evidence, GoldChunk, Page, Passage, PreferencePair, QAItem, QueryRequest, Source


def _item(qid, split="train", doc="d", extra=()):
    """근거 문서가 doc(+ extra)인 문항. 문서마다 1쪽."""
    sources = [{"doc_id": d, "doc": "s.pdf", "pages": [1]} for d in (doc, *extra)]
    return QAItem(qid=qid, split=split, sources=sources, question="Q?", answer="A")


PAGES = [Page(doc_id="d", source="s.pdf", page=1, text="①기한은 3월\n이내로 한다.")]


def _pair(qid, **kw):
    base = dict(qid=qid, question="Q?", chosen="3개월 이내", rejected="기한 없음", reason="기한", evidence="기한은 3월 이내로 한다.")
    return PreferencePair(**(base | kw))


def test_pairs_ok_ignores_line_breaks():
    validate_preference_pairs([_pair("1"), _pair("2"), _pair("3")], [_item(q) for q in "123"], PAGES)


@pytest.mark.parametrize("pairs, msg", [
    ([_pair("1"), _pair("2")], "최소 3쌍"),
    ([_pair("1"), _pair("2"), _pair("9")], "train 문항이 아닙니다"),
    ([_pair("1"), _pair("2"), _pair("3", rejected="3개월 이내")], "같습니다"),
    ([_pair("1"), _pair("2"), _pair("3", evidence="원문에 없는 문장")], "원문"),
    ([_pair("1"), _pair("1"), _pair("2")], "중복"),
])
def test_pairs_invalid(pairs, msg):
    with pytest.raises(DataValidationError, match=msg):
        validate_preference_pairs(pairs, [_item(q) for q in "123"], PAGES)


def test_split_rejects_same_doc_in_two_splits():
    with pytest.raises(DataValidationError, match="같은 문서"):
        validate_split({"train": [_item("1", doc="d")], "final": [_item("2", "final", doc="d")]})


def test_split_rejects_duplicate_qid():
    with pytest.raises(DataValidationError, match="qid"):
        validate_split({"train": [_item("1", doc="a")], "dev": [_item("1", "dev", doc="b")]})


def test_split_counts_every_source_document():
    """문항이 문서 여러 개를 근거로 삼으면, 그중 어느 문서든 다른 split 과 겹치면 안 된다."""
    with pytest.raises(DataValidationError, match="같은 문서"):
        validate_split({"train": [_item("1", doc="a", extra=("b",))], "final": [_item("2", "final", doc="b")]})
    validate_split({"train": [_item("1", doc="a", extra=("b",))], "final": [_item("2", "final", doc="c")]})  # 안 겹치면 통과


def test_group_id_is_doc_id_when_one_source():
    """근거 문서가 하나뿐이면 group_id 는 예전과 같이 그 doc_id 다 (sft_train.jsonl 형식 유지)."""
    from app.cli import _group_ids

    assert _group_ids([_item("1", doc="b"), _item("2", doc="a"), _item("3", doc="b")]) == {"1": "b", "2": "a", "3": "b"}


def test_group_id_joins_items_sharing_any_source():
    """[A,B] 문항과 [B] 문항은 같은 그룹. 문서가 이어지면(X-Y, W-Z) 묶이고, 안 겹치면 다른 그룹."""
    from app.cli import _group_ids

    items = [_item("X", doc="d_a", extra=("d_b",)), _item("Y", doc="d_b"), _item("Z", doc="d_c"),
             _item("W", doc="d_d", extra=("d_c",)), _item("V", doc="d_e")]
    want = {"X": "d_a", "Y": "d_a", "Z": "d_c", "W": "d_c", "V": "d_e"}
    assert _group_ids(items) == want
    assert _group_ids(items[::-1]) == want  # 입력 순서와 무관


def test_pairs_evidence_may_come_from_second_source():
    pages = PAGES + [Page(doc_id="e", source="e.pdf", page=1, text="제2조 반납은 7일 이내로 한다.")]
    items = [_item(q, extra=("e",)) for q in "123"]
    validate_preference_pairs([_pair(q, evidence="반납은 7일 이내로 한다.") for q in "123"], items, pages)


def test_pairs_need_every_source_page_in_corpus():
    items = [_item(q, extra=("없는문서",)) for q in "123"]  # 둘째 근거 문서가 코퍼스에 없다
    with pytest.raises(DataValidationError, match="원문을 찾을 수 없습니다"):
        validate_preference_pairs([_pair("1"), _pair("2"), _pair("3")], items, PAGES)


@pytest.mark.parametrize("sources", [  # 빈 목록(근거 문서가 없는 예외 문항)은 train 이면 받는다 → test_empty_sources_only_in_train
    [{"doc_id": "d", "doc": "s.pdf"}],  # pages 가 없다
    [{"doc_id": "d", "doc": "s.pdf", "pages": []}],  # 쪽 목록이 비었다
    [{"doc_id": "d", "doc": "s.pdf", "pages": [0]}],  # 쪽은 1부터
    [{"doc_id": "d", "doc": "s.pdf", "pages": ["1"]}],  # 쪽은 정수
    [{"doc_id": "", "doc": "s.pdf", "pages": [1]}],  # 빈 doc_id
    [{"doc_id": "d", "doc": "s.pdf", "pages": [1], "page": 1}],  # 모르는 키
])
def test_qaitem_rejects_bad_sources(sources):
    with pytest.raises(ValueError):  # pydantic ValidationError 도 ValueError 이다
        QAItem(qid="1", split="train", sources=sources, question="Q?", answer="A")


def test_qaitem_has_no_old_source_fields():
    """계약 변경: doc_id·source·pages 는 sources 로 바뀌었다 (옛 필드는 받지 않는다)."""
    with pytest.raises(ValueError):
        QAItem(qid="1", split="train", doc_id="d", source="s.pdf", pages=[1], question="Q?", answer="A")


def _chunk(doc="d", text="제5조(기한) ①기한은 3월\n이내로 한다.", evidence=("기한은 3월 이내로 한다.",), cid="d#0001", pages=(1,), article="제5조제1항"):
    """gold_chunks 청크 하나. evidence 를 비우면 일부러 넣은 오답 청크."""
    return GoldChunk(doc_id=doc, doc=f"{doc}.pdf", pages=list(pages), chunk_id=cid, chunk_text=text,
                     evidence=[Evidence(article=article, text=e) for e in evidence])


@pytest.mark.parametrize("split", ["train", "dev", "final"])
def test_empty_sources_allowed_in_every_split(split):
    """근거 문서가 없는 예외 문항(sources 빈 목록)은 train · dev · final 모두에 둘 수 있다."""
    item = QAItem(qid="x", split=split, sources=[], question="Q?", answer="A", gold_chunks=[_chunk(evidence=())])
    assert item.sources == [] and item.gold_chunks[0].evidence == []


def test_evidence_chunk_needs_source_doc():
    """evidence 가 있는 청크의 문서는 sources 에 있어야 한다 (오답 청크는 상관없음)."""
    with pytest.raises(ValueError, match="sources 에 없습니다"):
        QAItem(qid="x", split="dev", sources=[], question="Q?", answer="A", gold_chunks=[_chunk()])


def test_sources_key_is_still_required():
    """빈 목록은 받지만 sources 를 빠뜨린 문항은 받지 않는다 (실수로 예외 문항이 되지 않게)."""
    with pytest.raises(ValueError):
        QAItem(qid="x", split="train", question="Q?", answer="A")


def test_gold_chunk_evidence_must_be_in_chunk_text():
    """근거 문장은 청크 본문에 그대로 있어야 한다 (공백 · 줄바꿈은 무시)."""
    assert _chunk().evidence[0].text == "기한은 3월 이내로 한다."  # 본문에선 줄이 바뀌어 있어도 통과
    with pytest.raises(ValueError, match="청크 본문에 없습니다"):
        _chunk(evidence=("기한은 6월 이내로 한다.",))


def test_evidence_article_may_be_empty():
    """조문이 없는 사례집 해석사례는 article 이 빈 문자열이다. 근거 문장(text) 검사는 article 이 비어도 그대로다."""
    assert _chunk(article="").evidence[0].article == ""
    with pytest.raises(ValueError, match="청크 본문에 없습니다"):  # 청크 본문에 있어야 한다
        _chunk(article="", evidence=("기한은 6월 이내로 한다.",))
    with pytest.raises(ValueError):  # text 는 비어 있으면 안 된다
        Evidence(article="", text="")


def test_gold_chunk_pages_sorted_and_start_at_one():
    assert _chunk(pages=(4, 3, 4)).pages == [3, 4]
    with pytest.raises(ValueError, match="1 이상"):
        _chunk(pages=(0,))


def test_evidence_chunk_doc_must_be_in_sources():
    """근거 청크의 문서는 sources 안에 있어야 한다. 오답 청크(evidence 빈 목록)는 다른 문서여도 된다."""
    src = [{"doc_id": "d", "doc": "d.pdf", "pages": [1]}]
    QAItem(qid="1", split="train", sources=src, question="Q?", answer="A", gold_chunks=[_chunk(), _chunk(doc="e", cid="e#0003", evidence=())])
    with pytest.raises(ValueError, match="sources 에 없습니다"):
        QAItem(qid="1", split="train", sources=src, question="Q?", answer="A", gold_chunks=[_chunk(doc="e", cid="e#0003")])
    with pytest.raises(ValueError, match="sources 에 없습니다"):  # 근거 문서가 없는 문항엔 근거 청크도 없다
        QAItem(qid="1", split="train", sources=[], question="Q?", answer="A", gold_chunks=[_chunk()])


def test_split_counts_gold_chunk_docs():
    """오답 청크라도 다른 split 의 문서를 쓰면 문서 단위 분할 위반이다."""
    train = QAItem(qid="1", split="train", sources=[{"doc_id": "a", "doc": "a.pdf", "pages": [1]}], question="Q?", answer="A",
                   gold_chunks=[_chunk(doc="b", cid="b#0001", evidence=())])
    with pytest.raises(DataValidationError, match="같은 문서"):
        validate_split({"train": [train], "final": [_item("2", "final", doc="b")]})


def test_pairs_evidence_checked_against_gold_chunks():
    """gold_chunks 가 있으면 선호쌍 근거 문장도 학습 입력인 청크 본문에서 찾는다."""
    chunk = _chunk(text="제7조(반납) 반납은 7일 이내로 한다.", evidence=("반납은 7일 이내로 한다.",))
    items = [QAItem(qid=q, split="train", sources=[{"doc_id": "d", "doc": "d.pdf", "pages": [1]}], question="Q?", answer="A",
                    gold_chunks=[chunk]) for q in "123"]
    validate_preference_pairs([_pair(q, evidence="반납은 7일 이내로 한다.") for q in "123"], items, PAGES)  # 쪽 본문엔 없는 문장
    with pytest.raises(DataValidationError, match="원문"):  # 쪽 본문에만 있고 청크엔 없는 문장
        validate_preference_pairs([_pair(q) for q in "123"], items, PAGES)


def test_group_id_for_item_without_sources():
    """근거 문서가 없는 예외 문항은 혼자 한 그룹 (nosrc:<qid>)."""
    from app.cli import _group_ids

    items = [_item("1", doc="d_a"), QAItem(qid="2", split="train", sources=[], question="Q?", answer="A")]
    assert _group_ids(items) == {"1": "d_a", "2": "nosrc:2"}


# 문서 목록(law_doc_manifest.jsonl)의 실제 두 줄에서 doc_type·metadata 만 옮긴 것 (사례집: creator 있음 / 부령: creator 없음)
MANIFEST_DOCS = [
    {"doc_type": "사례집", "metadata": {
        "parquet": {"repo": "LDCC/korag", "file": "sources/train-00008-of-00009.parquet", "file_size": 42691243,
                    "file_rows": 181, "row_index": 97, "category": "law"},
        "pdf": {"producer": "Acrobat Distiller 10.1.16 (Windows)", "creator": "PScript5.dll Version 5.2.2",
                "creation_date": "2023-12-20T15:20:05+09:00", "mod_date": "2023-12-20T15:20:05+09:00"}}},
    {"doc_type": "부령", "metadata": {
        "parquet": {"repo": "LDCC/korag", "file": "sources/train-00008-of-00009.parquet", "file_size": 42691243,
                    "file_rows": 181, "row_index": 101, "category": "law"},
        "pdf": {"producer": "iText 2.1.7 by 1T3XT", "creator": None,
                "creation_date": "2024-06-29T01:31:31+09:00", "mod_date": "2024-06-29T01:31:31+09:00"}}},
]


@pytest.mark.parametrize("doc", MANIFEST_DOCS)
def test_page_and_passage_accept_manifest_doc_info(doc):
    """문서 목록의 doc_type·metadata 를 그대로 넘겨도 받고, dict 로 내렸다 올려도 같다 (LangChain Document.metadata 경로)."""
    page = Page(doc_id="d", source="s.pdf", page=1, text="t", **doc)
    assert page.doc_type == doc["doc_type"] and page.metadata.pdf.creator == doc["metadata"]["pdf"]["creator"]
    assert Page(**page.model_dump()) == page
    passage = Passage(chunk_id="c", doc_id="d", source="s.pdf", page=1, text="t", **doc)
    assert Passage(text="t", **passage.model_dump(exclude={"text"})) == passage


def test_doc_info_is_optional():
    assert Page(doc_id="d", source="s.pdf", page=1, text="t").metadata is None
    passage = Passage(chunk_id="c", doc_id="d", source="s.pdf", page=1, text="t")
    assert passage.doc_type is None and passage.metadata is None


def test_passage_without_pages_is_one_page():
    """pages 를 채우지 않은 지문(지정 원문 · 예전 파일)은 page 한 쪽으로 본다."""
    p = Passage(chunk_id="c", doc_id="d", source="s.pdf", page=22, text="t")
    assert p.pages == [] and p.all_pages == [22]


def test_passage_pages_sorted_and_round_trip():
    """걸친 쪽은 오름차순 · 중복 없이 남고, dict 로 내렸다 올려도 같다 (all_pages 는 필드가 아니라 내려가지 않는다)."""
    p = Passage(chunk_id="c", doc_id="d", source="s.pdf", page=26, pages=[27, 26, 27], text="t")
    assert p.pages == [26, 27] and p.all_pages == [26, 27]
    assert "all_pages" not in p.model_dump()
    assert Passage(text="t", **p.model_dump(exclude={"text"})) == p


def test_all_pages_always_has_page():
    """pages 에 page 가 빠져 있어도 all_pages 에는 든다."""
    assert Passage(chunk_id="c", doc_id="d", source="s.pdf", page=26, pages=[27], text="t").all_pages == [26, 27]


@pytest.mark.parametrize("cls, kw", [(Passage, {"doc_id": "d", "text": "t"}), (Source, {})])
def test_pages_start_at_one(cls, kw):
    with pytest.raises(ValueError, match="1 이상"):
        cls(chunk_id="c", source="s.pdf", page=1, pages=[0, 1], **kw)


def test_source_pages_optional_and_sorted():
    assert Source(source="s.pdf", page=1, chunk_id="c").pages == []
    assert Source(source="s.pdf", page=1, pages=[2, 1], chunk_id="c").pages == [1, 2]


_PARQUET = {"repo": "LDCC/korag", "file": "f", "file_size": 1, "file_rows": 1, "row_index": 0, "category": "law"}


@pytest.mark.parametrize("kw", [
    {"doc_type": ""},  # 빈 문자열 대신 None
    {"metadata": {"pdf": {"producer": ""}}},  # 값이 없으면 None
    {"metadata": {"pdf": {"creation_date": "2024/06/29"}}},  # ISO 8601 이 아니다
    {"metadata": {"pdf": {"modified": "2024-06-29T00:27:23+09:00"}}},  # 모르는 키
    {"metadata": {"title": "x"}},  # 모르는 키
    {"metadata": {"parquet": _PARQUET | {"file_size": -1}}},  # 크기는 0 이상
    {"metadata": {"parquet": {k: v for k, v in _PARQUET.items() if k != "category"}}},  # 필수 키 빠짐
])
def test_page_rejects_bad_doc_info(kw):
    with pytest.raises(ValueError):
        Page(doc_id="d", source="s.pdf", page=1, text="t", **kw)


def test_qwen3_prompt_shape():
    s = render_qwen3_prompt([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}])
    assert s == "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def test_query_strips_whitespace_and_rejects_blank():
    assert QueryRequest(question="  질문  ").question == "질문"
    with pytest.raises(ValueError):
        QueryRequest(question="   ")


def test_read_jsonl_accepts_bom_and_rejects_bad_line(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text('﻿{"x": 1}\n{"x": 2}\n', encoding="utf-8")
    assert read_jsonl(p) == [{"x": 1}, {"x": 2}]
    p.write_text('{"x": 1}\n{깨짐\n', encoding="utf-8")
    with pytest.raises(DataValidationError, match=":2"):
        read_jsonl(p)
