"""수업 모델 토크나이저로 '실제 모델 입력' 토큰 수 세기 (토큰 한도 constants.MAX_INPUT_TOKENS 검사용).

Qwen3 채팅 템플릿(enable_thinking=False)을 그대로 문자열로 만들어 센다.
실제 토크나이저(get_token_counter)는 외부 라이브러리가 필요해 app/tokenizer.py 에 있다 (common 은 표준 라이브러리 + pydantic 만).
이 문자열이 transformers 의 apply_chat_template 결과와 같은지는 파인튜닝 노트북에서 확인한다.
"""

from __future__ import annotations

from typing import Callable

TokenCounter = Callable[[str], int]


def render_qwen3_prompt(messages: list[dict]) -> str:
    """[system, user] + 생성 프롬프트 (enable_thinking=False)."""
    body = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return body + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def count_prompt_tokens(messages: list[dict], count: TokenCounter) -> int:
    return count(render_qwen3_prompt(messages))
