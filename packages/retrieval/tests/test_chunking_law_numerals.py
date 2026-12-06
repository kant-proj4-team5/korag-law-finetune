"""chunking.py 법령 항 번호: 법제처 PDF 의 CombiNumerals 글꼴(⑯ 이상)을 원문자로 되살리고, 항 경계로 본다."""

import pytest

from retrieval.chunking import PARAGRAPH, combi_numeral, span_text


@pytest.mark.parametrize(
    ("code", "circled"),
    [("1^", "⑯"), ("1*", "⑱"), ("2)", "⑳"), ("2!", "㉑"), ("2#", "㉓"), ("2(", "㉙"), ("3%", "㉟"), ("3^", "㊱"), ("5)", "㊿")],
)
def test_combi_numeral_maps_tens_digit_and_unit_symbol(code, circled):
    # 앞 글자 = 십의 자리, 뒤 글자 = 일의 자리 기호 (! @ # $ % ^ & * ( ) = 1 … 9 0)
    assert combi_numeral(code) == circled


def test_combi_numeral_converts_every_code_in_span():
    assert combi_numeral("1^1&") == "⑯⑰"


@pytest.mark.parametrize("text", ["5!", "1^x1", "7"])
def test_combi_numeral_stops_on_unconvertible_text(text):
    # ㊿ 넘는 번호나 짝이 없는 글자가 남으면 조용히 넘어가지 않고 멈춘다
    with pytest.raises(ValueError):
        combi_numeral(text)


def test_span_text_converts_only_combi_numerals_font():
    assert span_text({"font": "CombiNumerals", "text": "2("}) == "㉙"
    assert span_text({"font": "Batang", "text": "2("}) == "2("


@pytest.mark.parametrize("line", ["① 첫 항", "⑳ 스무째 항", "㉙영 제162조", "㊱ 서른여섯째 항", "㊿ 쉰째 항"])
def test_paragraph_marker_matches_circled_numbers_up_to_50(line):
    assert PARAGRAPH.match(line)


@pytest.mark.parametrize("line", ["1^영 제162조", "1. 호", "가. 목"])
def test_paragraph_marker_ignores_non_circled_starts(line):
    assert not PARAGRAPH.match(line)
