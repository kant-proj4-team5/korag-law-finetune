"""컨텍스트 조립 (담당: 생성): 지문을 순서대로, 입력 한도(common.constants.MAX_INPUT_TOKENS) 안에서 넣는다.

지정 원문 (gold=True, 프롬프트 A): 근거 쪽은 빼지 않는다. 넘치면 각 쪽에서 질문과 가장 많이 겹치는 '연속된 줄 구간'만 남기고
  앞뒤를 TRUNCATION_MARK 로 표시한다. 여러 쪽이면 한도를 나눠 쓴다 (짧은 쪽은 통째로, 남는 몫을 긴 쪽에).
  구간은 질문만 보고 고른다 (참고 답변을 보면 평가 때 정답이 새므로 쓰지 않는다).
검색 지문 · gold_chunks (gold=False, 프롬프트 B): 순서대로 통째로 넣다가 다음 지문이 한도를 넘으면 그 지문부터 뒤는 모두 뺀다.
  TODO(generation): 프롬프트 B 작업에서 마지막 지문 자르기 등을 정한다.
어느 쪽이든 근거를 하나도 못 넣으면 InputTooLongError (근거 없이 모델을 부르지 않는다).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import partial
from typing import Callable

from common.constants import MAX_INPUT_TOKENS
from common.errors import InputTooLongError
from common.tokens import TokenCounter, count_prompt_tokens
from common.types import Passage

from .prompt import TRUNCATION_MARK

_FIT_ATTEMPTS = 6  # 줄 단위 토큰 합과 실제 입력 토큰 수가 조금 다를 수 있어 몇 번 줄여 맞춘다


@dataclass
class Assembled:
    passages: list[Passage]
    messages: list[dict]
    input_tokens: int
    dropped: list[str] = field(default_factory=list)
    truncated: list[str] = field(default_factory=list)


def assemble(question: str, passages: list[Passage], build: Callable, count: TokenCounter,
             limit: int = MAX_INPUT_TOKENS, *, gold: bool = False) -> Assembled:
    """build(question, passages, gold=...) 로 메시지를 만든다. gold 가 프롬프트와 길이 맞추기 방식을 함께 정한다."""
    if not passages:
        raise ValueError("passages 가 비어 있습니다")
    if gold:
        return _fit_gold(question, passages, partial(build, gold=True), count, limit)
    return _fit_search(question, passages, partial(build, gold=False), count, limit)


def _fit_search(question, passages, build, count, limit) -> Assembled:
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


def _fit_gold(question, passages, build, count, limit) -> Assembled:
    messages = build(question, passages)
    total = count_prompt_tokens(messages, count)
    if total <= limit:
        return Assembled(list(passages), messages, total)

    overhead = count_prompt_tokens(build(question, [p.model_copy(update={"text": ""}) for p in passages]), count)
    lens = [count(p.text) for p in passages]
    budget = limit - overhead
    for _ in range(_FIT_ATTEMPTS):
        if budget <= 0:
            break
        alloc = _share(lens, budget)
        fitted, truncated = [], []
        for p, n, a in zip(passages, lens, alloc):
            if n <= a:
                fitted.append(p)
            else:
                fitted.append(p.model_copy(update={"text": select_window(p.text, question, a, count)}))
                truncated.append(p.chunk_id)
        messages = build(question, fitted)
        total = count_prompt_tokens(messages, count)
        if total <= limit:
            return Assembled(fitted, messages, total, truncated=truncated)
        budget -= total - limit
    raise InputTooLongError(f"지정 원문({', '.join(p.chunk_id for p in passages)})을 줄여도 입력 한도 {limit}토큰에 맞지 않습니다 "
                            f"(지시문·질문만 {overhead}토큰)")


def _share(lens: list[int], budget: int) -> list[int]:
    """한도를 나눈다: 짧은 쪽부터 필요한 만큼 주고, 남은 몫을 나머지에 똑같이 나눈다."""
    alloc = [0] * len(lens)
    remaining = budget
    order = sorted(range(len(lens)), key=lambda i: lens[i])
    for k, i in enumerate(order):
        alloc[i] = min(lens[i], remaining // (len(order) - k))
        remaining -= alloc[i]
    return alloc


def _bigrams(text: str) -> set[str]:
    s = re.sub(r"\s+", "", text)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def select_window(text: str, question: str, max_tokens: int, count: TokenCounter) -> str:
    """text 에서 max_tokens 안에 드는 연속된 줄 구간 중 질문의 두 글자 조각과 가장 많이 겹치는 곳을 남긴다.
    점수가 같으면 앞쪽 구간. 잘린 앞뒤에는 TRUNCATION_MARK 를 붙인다."""
    lines = text.strip().splitlines()
    q = _bigrams(question)
    scores = [len(_bigrams(line) & q) for line in lines]
    costs = [count(line + "\n") for line in lines]
    room = max_tokens - 2 * count(TRUNCATION_MARK + "\n")

    best, best_score = None, -1
    for i in range(len(lines)):
        used, score = 0, 0
        for j in range(i, len(lines)):
            if used + costs[j] > room:
                break
            used += costs[j]
            score += scores[j]
            if score > best_score:
                best, best_score = (i, j + 1), score
    if best is None:  # 한 줄도 못 넣음: 가장 관련 있는 줄의 앞부분만
        k = max(range(len(lines)), key=lambda i: scores[i]) if lines else 0
        line = lines[k] if lines else ""
        lo, hi = 0, len(line)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if count(line[:mid]) <= room:
                lo = mid
            else:
                hi = mid - 1
        best, lines = (k, k + 1), lines[:k] + [line[:lo] + TRUNCATION_MARK] + lines[k + 1:]

    i, j = best
    parts = ([TRUNCATION_MARK] if i > 0 else []) + lines[i:j] + ([TRUNCATION_MARK] if j < len(lines) else [])
    return "\n".join(parts)
