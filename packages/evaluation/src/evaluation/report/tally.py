"""집계 계산: 판정과 실행 결과로 건수만 낸다. 파일을 읽거나 쓰지 않는다.

집계 규칙 (docs 평가 설계)
- 문항 충족 = 그 문항에 해당하는 기준을 모두 충족. 4칸 집계는 문항 충족으로, 기준별 집계는 기준마다 집계한다
- 한쪽이라도 호출에 실패한 문항은 4칸에서 빼고 따로 집계한다. 비율 대신 건수와 분모를 쓴다
- 판정이 비어 있는 문항은 미충족에 넣지 않고 '판정 미완료'로 따로 집계한다
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, get_args

from common.types import Stage
from evaluation.criteria import CRITERIA
from evaluation.judge.merge import Judgment
from evaluation.judge.plan import JudgePlan
from evaluation.record import RunRecord, has_evidence
from evaluation.run.checks import coverage_record, gold_coverage, retrieved_coverage
from evaluation.text import bigrams, squash

FOUR_WAY = ("둘 다 충족", "개선", "악화", "둘 다 미충족")
EXCLUDED = ("호출 실패로 제외", "판정 미완료", "해당 기준 없음")
Cause = Literal["실행 실패", "검색 근거 부족", "입력 구성 누락", "원인 대조 필요", "근거 해석 오류"]
"""실패 원인. 위에서부터 처음 해당하는 하나로 분류한다 (docs 평가 설계 '실패 원인 판정 순서').
'원인 대조 필요'는 최종 평가에서 근거가 입력에 다 있는데 틀린 답이다. 지정 원문 재실행 결과로
'다른 검색 지문의 영향'과 '근거 해석 오류'를 가른다. 개발 문항은 원인 대조를 하지 않고 바로 '근거 해석 오류'로 본다.
B-1 · B-2 는 데이터에 든 오답 청크도 받으므로, 개발 문항의 '근거 해석 오류'에는 다른 지문의 영향이 섞일 수 있다."""
CAUSES: tuple[Cause, ...] = get_args(Cause)
NEEDS_CONTRAST: Cause = "원인 대조 필요"

Index = Mapping[str, Mapping[str, RunRecord]]
"""버전 → {문항: 실행 결과 행}."""
Final = Mapping[str, Judgment | None]
"""문항 → 최종 판정 (판정 전이면 None)."""


@dataclass(frozen=True)
class OutputLimit:
    """한 버전의 응답 성공 답이 출력 한도(MAX_NEW_TOKENS)에서 끊긴 건수와 출력 토큰 분포."""

    answered: int
    """응답 성공 답 수."""
    known: int
    """그중 출력 토큰 수를 아는 답 수 (생성기가 알려 준 답). 끊김 건수의 분모."""
    hit: int
    """출력 한도에서 끊긴 답 수."""
    median_tokens: float | None
    """출력 토큰 중앙값. 아는 답이 없으면 None."""
    longest_tokens: int | None
    """가장 긴 답의 출력 토큰 수. 아는 답이 없으면 None."""


@dataclass(frozen=True)
class AnswerShape:
    """한 버전의 응답 성공 답을 참고 답 · 원문과 비교한 자동 보조 지표. 판정 · 버전 선택에 쓰지 않는다.

    예외 문항(근거 문서 없음)만 모아 계산하면 원문 겹침 · 수치 일치 · 조문 인용은 비어 있다 (None · 0).
    """

    answered: int
    """응답 성공 답 수 (분모)."""
    length_ratio: float | None
    """답 글자 수 / 참고 답 글자 수의 중앙값. 1 보다 작으면 참고 답보다 짧다."""
    source_overlap: float | None
    """답의 2글자 조각 중 모델이 받은 지문에 있는 비율의 중앙값 (0~1). 원문을 그대로 옮길수록 1 에 가깝다."""
    values_matched: int
    """참고 답 · 원문에 함께 나오는 숫자 표현(10일, 100분의 2 …) 중 답에도 있는 수 (c3 보조)."""
    values_total: int
    """그런 숫자 표현의 전체 수 (모든 응답 성공 답을 합친 분모)."""
    cited_answers: int
    """조문 번호(제N조 · 별표 N)를 말한 답 수."""
    unsupported_answers: int
    """그중 받은 지문에 없는 조문 번호를 말한 답 수 (c4 보조)."""
    char_f1: float | None
    """참고 답 대비 글자 F1 의 중앙값 (공백 제외 글자 단위). 답이 짧아져도 오를 수 있어 길이 비율과 함께 본다."""


NUMBER = re.compile(
    r"\d+(?:[.,]\d+)?\s*(?:분의\s*\d+|[천백만억]+\s*원|[천백만억]+|원|일|개월|년|명|퍼센트|%|회|시간|세|층|조|항|호)?"
)
"""숫자 표현. 단위까지 붙여 잡는다 (예: '10일', '100분의 2', '3천만원')."""
CITATION = re.compile(r"(?:제\s*\d+\s*조(?:\s*의\s*\d+)?|별표\s*\d+)")
"""조문 번호 (제N조, 제N조의M, 별표 N)."""


def _context(record: RunRecord) -> str | None:
    """모델이 받은 지문: user 메시지에서 질문 문장을 뺀 것. 실제 입력이 없거나 예외 문항이면 None.

    예외 문항은 지문 없이 부르거나(개발) 근거와 무관한 검색 지문을 받아(최종) 지문과 비교할 뜻이 없다.
    지문 없이 부른 입력에서 질문을 빼면 지시문만 남아 그것을 지문으로 세게 된다.
    """
    users = [m.content for m in record.messages or () if m.role == "user"]
    if not users or not has_evidence(record.gold):
        return None
    return "".join(users).replace(record.question, "")


def length_ratio(record: RunRecord) -> float | None:
    """답 글자 수 / 참고 답 글자 수 (공백 제외). 답이나 참고 답이 없으면 None."""
    ref, ans = squash(record.reference_answer), squash(record.answer or "")
    return len(ans) / len(ref) if ref and ans else None


def source_overlap(record: RunRecord) -> float | None:
    """답의 2글자 조각 중 모델이 받은 지문에 있는 비율. 답 · 실제 입력이 없거나 예외 문항이면 None."""
    target, context = bigrams(record.answer or ""), _context(record)
    if not target or context is None:
        return None
    return len(target & bigrams(context)) / len(target)


def value_match(record: RunRecord) -> tuple[int, int] | None:
    """(답에 있는 수, 확인할 수). 확인할 숫자 표현은 참고 답에 나오고 지문에도 있는 것. 답 · 입력이 없거나 예외 문항이면 None."""
    answer, context = squash(record.answer or ""), _context(record)
    if not answer or context is None:
        return None
    ctx = squash(context)
    values = {squash(m.group()) for m in NUMBER.finditer(record.reference_answer)}
    values = {v for v in values if _has_value(ctx, v)}
    return sum(_has_value(answer, v) for v in values), len(values)


def _has_value(text: str, value: str) -> bool:
    """숫자 표현 value 가 text 에 따로 떨어져 있는가. '1일' 이 '11일' 안에 있다고 보지 않는다."""
    tail = r"(?!\d)" if value[-1:].isdigit() else ""  # 단위 없이 끝나는 수는 뒤에 숫자가 붙어도 안 된다 ('10' 과 '100')
    return re.search(rf"(?<!\d){re.escape(value)}{tail}", text) is not None


def _has_citation(text: str, citation: str) -> bool:
    """조문 번호가 text 에 그대로 있는가. '제1조' 가 '제10조' 나 '제1조의2' 안에 있다고 보지 않는다."""
    return re.search(rf"{re.escape(citation)}(?!\d|의\d)", text) is not None


def unsupported_citations(record: RunRecord) -> list[str] | None:
    """답에 나온 조문 번호 중 받은 지문에 없는 것. 답 · 입력이 없거나 예외 문항이면 None."""
    context = _context(record)
    if not record.answer or context is None:
        return None
    ctx = squash(context)
    cited = dict.fromkeys(squash(m.group()) for m in CITATION.finditer(record.answer))
    return [c for c in cited if not _has_citation(ctx, c)]


def char_f1(record: RunRecord) -> float | None:
    """참고 답 대비 글자 F1 (공백 제외 글자 다중집합). 답이나 참고 답이 없으면 None."""
    ans, ref = Counter(squash(record.answer or "")), Counter(squash(record.reference_answer))
    common = sum((ans & ref).values())
    if not ans or not ref or not common:
        return 0.0 if ans and ref else None
    precision, recall = common / sum(ans.values()), common / sum(ref.values())
    return 2 * precision * recall / (precision + recall)


def _median(values: Sequence[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return statistics.median(known) if known else None


def answer_shape(records: Sequence[RunRecord]) -> AnswerShape:
    """응답 성공 답의 자동 보조 지표. 값을 모르는 답은 그 지표의 계산에서 뺀다."""
    ok = [r for r in records if r.ok]
    values = [m for r in ok if (m := value_match(r)) is not None]
    citations = [c for r in ok if (c := unsupported_citations(r)) is not None and CITATION.search(r.answer or "")]
    return AnswerShape(
        answered=len(ok),
        length_ratio=_median([length_ratio(r) for r in ok]),
        source_overlap=_median([source_overlap(r) for r in ok]),
        values_matched=sum(m for m, _ in values),
        values_total=sum(t for _, t in values),
        cited_answers=len(citations),
        unsupported_answers=sum(1 for c in citations if c),
        char_f1=_median([char_f1(r) for r in ok]),
    )


def output_limit(records: Sequence[RunRecord]) -> OutputLimit:
    """응답 성공 답의 끊김 건수와 출력 토큰 분포. 토큰 수를 모르는 답은 분모에서 뺀다 (0 으로 넣지 않는다)."""
    ok = [r for r in records if r.ok]
    tokens = [r.output_tokens for r in ok if r.output_tokens is not None]
    return OutputLimit(
        answered=len(ok),
        known=len(tokens),
        hit=sum(1 for r in ok if r.hit_max_tokens is True),
        median_tokens=statistics.median(tokens) if tokens else None,
        longest_tokens=max(tokens) if tokens else None,
    )


def status_by_version(index: Index) -> dict[str, dict[str, str]]:
    """버전 → {문항: 실행 상태}."""
    return {v: {q: r.status for q, r in records.items()} for v, records in index.items()}


def satisfied(judgment: Judgment, version: str) -> bool | None:
    """문항 충족: 해당 기준을 모두 Y. 해당하는 기준이 하나도 없으면 None."""
    applicable = [c for c in CRITERIA if judgment.applies[c] == "Y"]
    if not applicable:
        return None
    return all(judgment.answers[version][c] == "Y" for c in applicable)


def failure_cause(stage: Stage, record: RunRecord, judgment: Judgment | None, version: str) -> Cause | None:
    """직접 판정한 문항에서 이 버전의 답이 틀렸거나 실패한 원인. 맞았거나 아직 판정 전이면 None.

    근거 페이지가 여러 쪽이면 한 쪽이라도 검색 결과에 없을 때 검색 근거 부족, 검색은 다 됐지만 실제 입력에
    한 쪽이라도 없을 때 입력 구성 누락으로 본다. 근거 문서가 없는 예외 문항은 검색 · 입력 단계를 따질 수 없어
    바로 근거 해석 오류로 본다 (지정 원문이 없어 원인 대조도 할 수 없다).
    """
    if not record.ok:
        return "실행 실패"
    # 판정 전(None)이나 충족(True) · 해당 기준 없음(None)은 실패가 아니다
    if judgment is None or satisfied(judgment, version) is not False:
        return None
    # 여기부터는 미충족. 근거 페이지가 어디까지 갔는지로 검색 · 입력 단계 문제부터 가려낸다
    if not has_evidence(record.gold):
        return "근거 해석 오류"
    if stage == "final" and retrieved_coverage(record) != "전부":
        return "검색 근거 부족"
    if gold_coverage(record) != "전부":
        return "입력 구성 누락"
    return NEEDS_CONTRAST if stage == "final" else "근거 해석 오류"


def four_way(
    plan: JudgePlan,
    final: Final,
    status: Mapping[str, Mapping[str, str]],
    base: str,
    other: str,
    qids: Sequence[str] | None = None,
) -> Counter[str]:
    """기본(base) 대 학습(other) 4칸 집계와 제외 건수. qids 를 주면 그 문항만 (질문 유형별 집계)."""
    return Counter(item_outcome(final, status, base, other, q) for q in (plan.judged_qids if qids is None else qids))


_OUTCOME = {
    (True, True): FOUR_WAY[0],
    (False, True): FOUR_WAY[1],
    (True, False): FOUR_WAY[2],
    (False, False): FOUR_WAY[3],
}
"""(base 충족, other 충족) → 칸. 한쪽만 충족이면 개선 · 악화다."""


def item_outcome(final: Final, status: Mapping[str, Mapping[str, str]], base: str, other: str, qid: str) -> str:
    """한 문항이 4칸 중 어디인지, 또는 제외 사유 (FOUR_WAY · EXCLUDED 중 하나)."""
    # 제외 사유는 미충족에 섞지 않고 따로 집계한다 (호출 실패를 점수 0 으로 넣지 않는다)
    if status[base][qid] != "ok" or status[other][qid] != "ok":
        return EXCLUDED[0]
    jd = final[qid]
    if jd is None:
        return EXCLUDED[1]
    a, b = satisfied(jd, base), satisfied(jd, other)
    if a is None or b is None:  # 해당 기준은 문항마다 정하므로 한쪽만 None 일 수는 없다
        return EXCLUDED[2]
    return _OUTCOME[(a, b)]


def criterion_counts(
    final: Final, status: Mapping[str, Mapping[str, str]], criterion: str, version: str
) -> tuple[int, int]:
    """(충족 수, 분모). 분모는 그 기준이 해당하고 이 버전이 응답에 성공한 판정 완료 문항."""
    done = [jd for q, jd in final.items() if jd and jd.applies[criterion] == "Y" and status[version][q] == "ok"]
    return sum(jd.answers[version][criterion] == "Y" for jd in done), len(done)


def missing_evidence(final: Final, index: Index, versions: Sequence[str]) -> list[Judgment]:
    """판정이 끝난 문항 중 근거 페이지가 실제 입력에 다 들어가지 않은(일부 · 없음) 문항의 판정."""
    out = []
    for q, jd in final.items():
        record = coverage_record({v: index[v][q] for v in versions})
        if jd and gold_coverage(record) in ("일부", "없음"):
            out.append(jd)
    return out


def cause_counts(stage: Stage, plan: JudgePlan, final: Final, index: Index, version: str) -> Counter[str]:
    """직접 판정 문항에서 이 버전의 실패 원인별 건수."""
    return Counter(c for q in plan.judged_qids if (c := failure_cause(stage, index[version][q], final[q], version)))
