"""컨텍스트 조립 (담당: 생성): 지문을 순서대로, 입력 한도(1,792토큰) 안에서 넣는다.

목업 규칙 (가장 단순): 순위 순서대로 통째로 넣다가 다음 지문이 한도를 넘으면 그 지문부터 뒤는 모두 뺀다.
1순위 지문 하나도 못 넣으면 InputTooLongError (근거 없이 모델을 부르지 않는다).

TODO(generation): 긴 지문 자르기, 문장 단위 선택, 지문 순서 실험(선택 과제) 등.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from common.constants import MAX_INPUT_TOKENS
from common.errors import InputTooLongError
from common.tokens import TokenCounter, count_prompt_tokens
from common.types import Passage


@dataclass
class Assembled:
    passages: list[Passage]
    messages: list[dict]
    input_tokens: int
    dropped: list[str] = field(default_factory=list)


def assemble(question: str, passages: list[Passage], build: Callable, count: TokenCounter,
             limit: int = MAX_INPUT_TOKENS) -> Assembled:
    def tokens(ps):
        return count_prompt_tokens(build(question, ps), count)

    used: list[Passage] = []
    dropped: list[str] = []
    for i, p in enumerate(passages):
        if tokens(used + [p]) <= limit:
            used.append(p)
        else:
            dropped = [q.chunk_id for q in passages[i:]]
            break
    if not used:
        raise InputTooLongError(f"1순위 지문({passages[0].chunk_id})만으로도 입력 한도 {limit}토큰을 넘습니다")
    messages = build(question, used)
    return Assembled(used, messages, count_prompt_tokens(messages, count), dropped)
