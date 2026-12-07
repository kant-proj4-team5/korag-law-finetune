"""프롬프트 템플릿 (담당: 생성). 학습(SFT·DPO)과 추론·평가가 모두 이 템플릿을 쓴다.

바꾸면 학습 데이터와 평가 입력이 함께 바뀐다 → 학습 후에 바꿨다면 비교를 처음부터 다시 돌린다.

두 가지 입력을 받는다. 어느 쪽인지는 부르는 쪽이 gold 인자로 정한다 (지문의 score·rank 로 추측하지 않는다:
SFT 의 gold_chunks 처럼 검색을 거치지 않은 청크도 score·rank 가 비어 있지만 B 로 보내야 한다).
- 지정 원문 (GOLD, 프롬프트 A, gold=True): 검색 없이 QA 의 source PDF · pages 본문을 넣는다. 개발 문항 학습 전후 비교(STEP 1·4).
- 검색 지문 (SEARCH, 프롬프트 B, gold=False 기본): 검색기가 고른 지문 형식. SFT 학습 데이터(gold_chunks), 최종 평가(STEP 5)와 서비스(STEP 6).
  두 지시문은 따로 두되 역할·규칙 문장은 같게 쓴다. 문구는 2026-12-07 튜닝 후 확정했다 (docs/prompt_tuning_ab.md). TODO(generation): 최종 청크가 나오면 B 의 길이 맞추기를 정한다.
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

from common.types import Passage

NOT_FOUND_ANSWER = "원문에서 확인할 수 없습니다."
TRUNCATION_MARK = "…(중략)…"

# 역할·질문 범위는 docs 유즈케이스(UC-01~03)에서, 규칙은 판정 기준(조건 누락, 원문에 없는 내용 추가)에서 옮긴다.
# A·B 는 따로 두되 공통 문장은 같게 해서, 개발 문항 비교 형식(A)과 학습·서비스 형식(B)의 차이를 근거 안내 부분으로만 줄인다.
_ROLE_LINE = "당신은 사업자·민원인과 담당 공무원이 묻는 법령 질문에 법령 원문을 근거로 답합니다.\n"


def _rules(src: str) -> str:
    return (
        f"- 질문이 묻는 적용 여부, 요건, 주체, 기한, 절차와 순서를 빠뜨리지 말고, {src}에 예외나 단서가 있으면 함께 답하세요.\n"
        f"- {src}의 표현과 수치를 그대로 쓰고, {src}에 없는 내용은 추측하거나 덧붙이지 마세요.\n"
        "- 질문과 관계없는 내용은 빼고 간결하게 답하세요.\n"
        f"- {src}으로 답할 수 없으면 \"{NOT_FOUND_ANSWER}\"라고만 답하세요.\n"
        "- 답만 출력하세요."
    )


# 지정 원문: 근거 쪽이 정해져 있다.
GOLD_SYSTEM_PROMPT = (
    _ROLE_LINE
    + "아래 [원문]은 질문의 근거가 되는 법령 문서의 해당 쪽입니다. [원문]만 근거로 답하세요.\n"
    + _rules("[원문]")
)
GOLD_PROMPT = ChatPromptTemplate.from_messages([("system", GOLD_SYSTEM_PROMPT), ("human", "{context}\n\n질문: {question}")])

# 검색 지문: 질문으로 찾은 지문이라 관계없는 지문이 섞일 수 있다. 출처(문서·쪽)는 서비스가 지문에서 붙이므로 모델에 인용을 시키지 않는다.
SEARCH_SYSTEM_PROMPT = (
    _ROLE_LINE
    + "아래 [S1], [S2] 등은 질문으로 법령 문서에서 검색한 지문입니다. 질문과 관계없는 지문이 섞여 있을 수 있으니, "
    "질문에 맞는 지문만 근거로 답하세요.\n"
    + _rules("지문")
)
SEARCH_PROMPT = ChatPromptTemplate.from_messages([("system", SEARCH_SYSTEM_PROMPT), ("human", "본문:\n{context}\n\n질문: {question}")])

_ROLE = {"system": "system", "human": "user"}


GOLD_ID_PREFIX = "gold:"  # data.gold_passages 가 붙이는 지정 원문 chunk_id 머리 (README '지정 원문 지문 형식')


def check_passages(passages: list[Passage], gold: bool) -> None:
    """고른 프롬프트와 지문이 어긋나면 ValueError. 프롬프트를 고르는 데는 쓰지 않고 실수만 막는다.
    A(gold=True)에 검색 순위가 있는 지문이 오거나, B(gold=False)에 지정 원문 쪽(gold: id)이 오면 호출 측 버그다."""
    if gold:
        bad = [p.chunk_id for p in passages if p.rank is not None]
        if bad:
            raise ValueError(f"gold=True(프롬프트 A)인데 검색 순위가 있는 지문이 있습니다: {', '.join(bad)}")
    else:
        bad = [p.chunk_id for p in passages if p.chunk_id.startswith(GOLD_ID_PREFIX)]
        if bad:
            raise ValueError(f"지정 원문 쪽({', '.join(bad)})은 gold=True(프롬프트 A)로 보내야 합니다")


def format_gold(passages: list[Passage]) -> str:
    """[원문] 블록. 여러 쪽이면 주어진 순서대로 번호를 붙인다."""
    if len(passages) == 1:
        p = passages[0]
        return f"[원문] {p.source} {p.page}쪽\n{p.text.strip()}"
    return "\n\n".join(f"[원문 {i}] {p.source} {p.page}쪽\n{p.text.strip()}" for i, p in enumerate(passages, start=1))


def format_passages(passages: list[Passage]) -> str:
    """검색 지문 블록. 지문 순서를 바꾸지 않는다 (두 모델에 같은 순서로 주기 위해)."""
    return "\n\n".join(f"[S{i}] ({p.source} {p.page}쪽)\n{p.text}" for i, p in enumerate(passages, start=1))


def build_messages(question: str, passages: list[Passage], *, gold: bool = False) -> list[dict]:
    """[system, user]. gold=True 면 프롬프트 A(지정 원문), 아니면 B. 길이는 자르지 않는다 (자르기는 context.assemble)."""
    check_passages(passages, gold)
    if gold:
        msgs = GOLD_PROMPT.format_messages(context=format_gold(passages), question=question.strip())
    else:
        msgs = SEARCH_PROMPT.format_messages(context=format_passages(passages), question=question.strip())
    return [{"role": _ROLE[m.type], "content": m.content} for m in msgs]
