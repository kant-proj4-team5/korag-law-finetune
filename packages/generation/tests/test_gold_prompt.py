"""프롬프트 A (지정 원문, 검색 없음) 테스트. 토큰은 글자 수로 센다 (len)."""

import pytest

from common.constants import MAX_INPUT_TOKENS
from common.errors import InputTooLongError
from common.tokens import count_prompt_tokens
from common.types import Passage
from generation import create_generator
from generation.context import assemble, select_window
from generation.prompt import GOLD_SYSTEM_PROMPT, SEARCH_SYSTEM_PROMPT, TRUNCATION_MARK, build_messages, is_gold


def gold(cid, text, page=1):
    return Passage(chunk_id=cid, doc_id="d", source="법.pdf", page=page, text=text)


def ranked(cid, text, rank):
    return Passage(chunk_id=cid, doc_id="d", source="법.pdf", page=1, text=text, score=1.0, rank=rank)


Q = "상륙허가를 한 뒤 출입국관리공무원은 무엇을 해야 하나요?"
RELEVANT = "출입국관리공무원은 상륙허가를 한 때에는 상륙허가서를 발급하여야 한다."


def page_with_relevant_middle(n_filler=40):
    filler = [f"제{i}조 이 조는 다른 사항을 정한다 {'가' * 20}" for i in range(n_filler)]
    return "\n".join(filler[: n_filler // 2] + [RELEVANT] + filler[n_filler // 2:])


def test_mode_is_chosen_by_rank():
    assert is_gold([gold("p1", "본문")]) and not is_gold([ranked("c1", "본문", 1)])
    assert build_messages(Q, [gold("p1", "본문")])[0]["content"] == GOLD_SYSTEM_PROMPT
    assert build_messages(Q, [ranked("c1", "본문", 1)])[0]["content"] == SEARCH_SYSTEM_PROMPT
    with pytest.raises(ValueError, match="섞여"):
        is_gold([gold("p1", "a"), ranked("c1", "b", 1)])


def test_gold_user_message_has_source_page_and_question():
    user = build_messages(Q, [gold("p1", "본문입니다", page=22)])[1]["content"]
    assert user == f"[원문] 법.pdf 22쪽\n본문입니다\n\n질문: {Q}"
    two = build_messages(Q, [gold("p1", "첫 쪽", 3), gold("p2", "둘째 쪽", 4)])[1]["content"]
    assert two.index("[원문 1] 법.pdf 3쪽") < two.index("[원문 2] 법.pdf 4쪽")


def test_short_gold_is_untouched():
    ps = [gold("p1", "짧은 본문")]
    ctx = assemble(Q, ps, build_messages, len)
    assert ctx.passages == ps and ctx.truncated == [] and ctx.dropped == []


def test_long_gold_is_cut_around_question_and_fits():
    text = page_with_relevant_middle()
    full = count_prompt_tokens(build_messages(Q, [gold("p1", text)]), len)
    limit = full // 3
    ctx = assemble(Q, [gold("p1", text)], build_messages, len, limit=limit)
    assert ctx.input_tokens <= limit and ctx.truncated == ["p1"] and ctx.dropped == []
    kept = ctx.passages[0].text
    assert RELEVANT in kept and kept.startswith(TRUNCATION_MARK) and kept.endswith(TRUNCATION_MARK)


def test_two_pages_share_the_budget_short_page_kept_whole():
    short, long_ = gold("p1", "짧은 쪽 본문", 1), gold("p2", page_with_relevant_middle(60), 2)
    full = count_prompt_tokens(build_messages(Q, [short, long_]), len)
    ctx = assemble(Q, [short, long_], build_messages, len, limit=full // 2)
    assert ctx.input_tokens <= full // 2 and ctx.truncated == ["p2"]
    assert [p.chunk_id for p in ctx.passages] == ["p1", "p2"] and ctx.passages[0].text == "짧은 쪽 본문"
    assert RELEVANT in ctx.passages[1].text


def test_gold_too_long_even_without_text_raises():
    with pytest.raises(InputTooLongError, match="지정 원문"):
        assemble(Q, [gold("p1", "가" * 100)], build_messages, len, limit=50)


def test_select_window_cuts_a_single_huge_line():
    out = select_window("가" * 500, "가가", 40, len)
    assert len(out) <= 40 and out.endswith(TRUNCATION_MARK)


def test_generator_build_messages_matches_what_generate_sends():
    text = page_with_relevant_middle(200)  # 글자 수 토큰으로 입력 한도(MAX_INPUT_TOKENS)를 넘는 쪽
    assert count_prompt_tokens(build_messages(Q, [gold("p1", text)]), len) > MAX_INPUT_TOKENS
    g = create_generator(len)
    msgs = g.build_messages(Q, [gold("p1", text)])
    assert count_prompt_tokens(msgs, len) <= MAX_INPUT_TOKENS and RELEVANT in msgs[1]["content"]
    res = g.generate(Q, [gold("p1", text)], "mock")
    assert res.messages == msgs and res.truncated_passages == ["p1"] and res.input_tokens <= MAX_INPUT_TOKENS


def test_build_messages_without_passages_still_fills_the_template():
    # 평가 모듈은 지문이 없을 때도 입력 모양을 만든다 (근거 없음 기록용). 자를 것이 없으니 오류 없이 양식만 채운다
    msgs = create_generator(len).build_messages(Q, [])
    assert [m["role"] for m in msgs] == ["system", "user"] and Q in msgs[1]["content"]
