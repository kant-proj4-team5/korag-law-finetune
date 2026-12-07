"""Generator (계약: common.interfaces.Generator). version='mock' 은 Endpoint 없이 동작하는 목업 모델이다."""

from __future__ import annotations

import logging
import time

from common.errors import OutputInvalidError
from common.tokens import TokenCounter
from common.types import GenerationResult, Passage

from .context import assemble
from .endpoint import call_endpoint, warmup_endpoint
from .prompt import build_messages

log = logging.getLogger(__name__)


class Generator:
    def __init__(self, token_counter: TokenCounter) -> None:
        self._count = token_counter

    def build_messages(self, question: str, passages: list[Passage], *, gold: bool = False) -> list[dict]:
        """generate() 가 실제로 보낼 입력과 같다 (한도에 맞춰 자른 뒤). SFT 학습 데이터도 이것으로 만든다.
        gold=True 면 프롬프트 A(지정 원문 쪽), 기본은 B(검색 지문 · gold_chunks).
        지문이 없으면 자를 것이 없으므로 양식만 채운다 (평가 모듈이 근거 없음을 기록할 때 부른다)."""
        if not passages:
            return build_messages(question, passages, gold=gold)
        return assemble(question, passages, build_messages, self._count, gold=gold).messages

    def generate(self, question: str, passages: list[Passage], version: str, *, gold: bool = False,
                 callbacks: list | None = None) -> GenerationResult:
        if not passages:
            raise ValueError("passages 가 비어 있습니다. 근거 없이 모델을 호출하지 않습니다 (호출 측에서 no_context 처리)")
        ctx = assemble(question, passages, build_messages, self._count, gold=gold)
        started = time.perf_counter()
        if version == "mock":
            top = ctx.passages[0]
            answer, model_name = f"[mock 답변] {top.source} {top.page}쪽: {top.text[:80]}", "mock"
        else:
            answer, model_name = call_endpoint(version, ctx.messages, callbacks=callbacks)
        if not answer.strip():
            raise OutputInvalidError("모델이 빈 답변을 돌려줬습니다")
        return GenerationResult(answer=answer.strip(), model_version=version, model_name=model_name,
                                used_passages=ctx.passages, dropped_passages=ctx.dropped,
                                truncated_passages=ctx.truncated, messages=ctx.messages,
                                input_tokens=ctx.input_tokens, latency_ms=(time.perf_counter() - started) * 1000)

    def warmup(self, version: str) -> None:
        if version != "mock":
            warmup_endpoint(version)
