"""프롬프트 템플릿 (담당: 생성). 학습(SFT·DPO)과 추론·평가가 모두 이 템플릿 하나를 쓴다.

바꾸면 학습 데이터와 평가 입력이 함께 바뀐다 → 학습 후에 바꿨다면 비교를 처음부터 다시 돌린다.
기본 지시문은 튜터 FastAPI 예제(student-fastapi/app.py)의 SYSTEM 이다.

TODO(generation): 지시문 개선, 지문 표기 방식, 근거가 없을 때 답하는 방식 등을 실험한다.
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

from common.types import Passage

SYSTEM_PROMPT = (
    "주어진 문서를 근거로 질문에 답하세요. 질문에 필요한 조건과 방법을 빠뜨리지 말고, "
    "본문의 표현을 최대한 유지하여 간결하게 답하세요. 문서에 없는 내용을 추가하지 마세요. 답만 출력하세요."
)

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "본문:\n{context}\n\n질문: {question}")])

_ROLE = {"system": "system", "human": "user"}


def format_passages(passages: list[Passage]) -> str:
    """지문 순서를 바꾸지 않는다 (두 모델에 같은 순서로 주기 위해)."""
    return "\n\n".join(f"[S{i}] ({p.source} {p.page}쪽)\n{p.text}" for i, p in enumerate(passages, start=1))


def build_messages(question: str, passages: list[Passage]) -> list[dict]:
    msgs = PROMPT.format_messages(context=format_passages(passages), question=question.strip())
    return [{"role": _ROLE[m.type], "content": m.content} for m in msgs]
