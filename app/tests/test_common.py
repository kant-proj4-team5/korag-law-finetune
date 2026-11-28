"""공통 계약 테스트 (계약 관리자)."""

import pytest

from common.checks import validate_preference_pairs, validate_split
from common.errors import DataValidationError
from common.io import read_jsonl
from common.tokens import render_qwen3_prompt
from common.types import Page, PreferencePair, QAItem, QueryRequest


def _item(qid, split="train", doc="d"):
    return QAItem(qid=qid, split=split, doc_id=doc, source="s.pdf", pages=[1], question="Q?", answer="A")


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
