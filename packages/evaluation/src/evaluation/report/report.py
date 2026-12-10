"""비교표: 비교하는 실행끼리 조건이 맞는지 확인하고, 집계 결과를 비교표(report_{stage}.md)와 가림을 푼 판정 파일(judge_{stage}.csv)로 쓴다.

비교표 앞부분(실행 기록 · 비교 구성 · 분리 검사 · 실행 결과 · 근거 위치)은 실행 결과만으로 만들고
(입력 지문 RAGAS 는 ragas_inputs.py 가 미리 매겨 둔 점수 파일을 읽기만 한다),
뒷부분(직접 판정)은 판정자 시트를 합친 뒤 tally.py 로 집계한다. 계산 규칙은 tally.py 에 있다.
LLM 심판 판정 시트(judge_{stage}_llm.csv, judge/review.py)가 있으면 판정자 시트 대신 그 시트의 최종 값(사람 검수 우선)으로 집계한다.
4칸 집계는 비교(run/conditions.comparisons)마다, 기준별 · 실패 원인은 실행마다 집계한다.
"""

from __future__ import annotations

import json
import logging
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from common.constants import MAX_NEW_TOKENS
from common.types import Stage
from evaluation.criteria import CRITERIA
from evaluation.files import (
    Runs,
    applies_path,
    checks_path,
    consensus_path,
    llm_meta_path,
    llm_sheet_path,
    meta_path,
    question_types_path,
    read_json,
    report_path,
    run_title,
    sheet_path,
    split_run,
    unblinded_path,
    write_csv,
)
from evaluation.judge.applies import check_applies_lock, load_applies
from evaluation.judge.merge import Judgment, OverlapStats, merge_judgments
from evaluation.judge.plan import JudgePlan, load_key, load_plan
from evaluation.judge.review import DISCORDANT, OTHERS, ReviewStats, llm_judgments
from evaluation.question_types import QA_DIR
from evaluation.record import NO_GOLD, RunRecord, gold_label, has_evidence
from evaluation.report.html import AnswerView, ItemView, write_html
from evaluation.report.ragas_inputs import InputScores, load_input_scores
from evaluation.report.tally import (
    CAUSES,
    EXCLUDED,
    FOUR_WAY,
    NEEDS_CONTRAST,
    Final,
    Index,
    answer_shape,
    cause_counts,
    char_f1,
    criterion_counts,
    failure_cause,
    four_way,
    item_outcome,
    length_ratio,
    missing_evidence,
    output_limit,
    source_overlap,
    status_by_version,
    unsupported_citations,
    value_match,
)
from evaluation.run.checks import gold_coverage, retrieved_coverage
from evaluation.run.conditions import (
    Comparison,
    ComparisonKind,
    check_same_conditions,
    comparisons,
    environment_summary,
)
from evaluation.run.runner import PASSAGES_REQUIRED, by_qid, judged_versions, load_runs
from evaluation.search.ragas_judge import METRICS
from evaluation.settings import (
    AGREEMENT_MIN,
    AGREEMENT_MIN_CELLS,
    ANSWER_FIELDS,
    CONDITIONS,
    MISSING,
    NO_EVIDENCE_CHOICES,
    RUN_ALIASES,
)

logger = logging.getLogger(__name__)


def build_report(stage: Stage) -> str:
    """비교표를 만들어 report_{stage}.md 에 쓰고 돌려준다. 같은 내용에 문항별 카드를 더한 report_{stage}.html 도 쓴다.

    Raises:
      DataValidationError: 버전 간 입력이나 실행 환경이 다르거나, 판정 시트에 쓸 수 없는 값이 있을 때.
    """
    runs = load_runs(stage)
    check_same_conditions(stage, runs)  # 입력 · 실행 환경이 다르면 비교 자체가 의미 없으므로 가장 먼저 확인한다
    versions = judged_versions(runs)
    index = by_qid(runs, versions)
    ragas = {v: load_input_scores(stage, v, rs) for v, rs in runs.items()}
    # 앞부분(실행 기록 · 분리 검사 · 실행 결과 · 근거 위치)은 판정 없이 실행 결과만으로 만든다
    comps = comparisons(versions)
    lines = [*_meta_section(stage, list(runs)), ""]
    lines += [*_comparison_section(runs, versions, comps), "", *_checks_section(), ""]
    lines += [*_run_section(runs), "", *_ragas_section(stage, ragas), "", *_coverage_section(stage, runs), ""]
    plan = load_plan(stage)
    waiting = _judging_not_ready(stage, plan)
    final: Final = {}
    judged_by: Mapping[str, str] = {}
    conclusion: list[str]
    if waiting:
        lines += ["## 직접 판정", "", waiting]
        conclusion = _conclusion_waiting(versions, comps, waiting)
    else:
        # 뒷부분(직접 판정)은 판정자 시트를 대응표로 풀어 합친 뒤 집계한다
        status = status_by_version(index)
        ok_versions = {}
        for q in plan.judged_qids:
            ok_versions[q] = [v for v in versions if status[v][q] == "ok"]
        applies, _ = load_applies(stage, plan)
        check_applies_lock(stage, applies)  # 판정자 시트를 만든 뒤 해당 기준이 바뀌었으면 집계하지 않는다
        overlap: OverlapStats | None = None
        review: ReviewStats | None = None
        if llm_sheet_path(stage).exists():
            final, review = llm_judgments(stage, plan, load_key(stage), applies, ok_versions)
            judged_by = review.judged_by
        else:
            final, overlap = merge_judgments(stage, plan, load_key(stage), applies, ok_versions)
            judged_by = {q: ", ".join(plan.judges[j] for j in plan.assignment[q]) for q in plan.judged_qids}
        _write_unblinded(stage, plan, final, index, versions, judged_by)
        lines += _judged_section(stage, plan, final, index, versions, comps, overlap=overlap, review=review)
        short = [c for c, d in _review_decisions(review).items() if d == _BELOW] if review else []
        judge = read_json(llm_meta_path(stage)).get("judge", {}).get("model", "심판") if review else "심판"
        conclusion = _conclusion_section(
            plan, final, status_by_version(index), versions, comps, below=short, judge=judge
        )
        if overlap and overlap.pending_consensus:
            logger.warning(
                "겹쳐 판정이 다른 문항 %d개: %s 의 final 칸에 합의값을 적고 다시 실행하세요",
                overlap.pending_consensus,
                consensus_path(stage),
            )
    # 결론은 판정을 다 집계한 뒤에 만들지만 실행 기록보다 앞에 둔다
    report = "\n".join([f"# 비교표 ({stage})", "", *conclusion, "", *lines]) + "\n"
    report_path(stage).write_text(report, encoding="utf-8")
    items = _item_views(stage, versions, index, final=final, judged_by=judged_by, comps=comps, ragas=ragas)
    write_html(stage, report, items, [c.title for c in comps])
    return report


def _judging_not_ready(stage: Stage, plan: JudgePlan | None) -> str | None:
    """직접 판정을 아직 집계할 수 없는 이유 (비교표에 그대로 적는다). 집계할 수 있으면 None."""
    if plan is None:
        return "판정 시트가 아직 없습니다 (eval-sheet)"
    loaded = load_applies(stage, plan)
    if loaded is None:
        return "해당 기준 시트가 아직 없습니다 (eval-sheet)"
    if loaded[1]:
        return (
            f"해당 기준 시트 {applies_path(stage).name} 에 아직 채우지 않은 문항이 {len(loaded[1])}개 있습니다. "
            f"다 채운 뒤 eval-sheet 를 다시 실행하세요"
        )
    if not sheet_path(stage, 0).exists() and not llm_sheet_path(stage).exists():
        return "해당 기준은 다 채워졌습니다. eval-sheet 를 다시 실행해 판정자 시트를 만드세요"
    return None


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return lines


# ---------- 결론: 비교표 맨 앞 ----------

_CONCLUDED: tuple[ComparisonKind, ...] = ("컨텍스트 엔지니어링", "파인튜닝")
"""결론에 쓰는 비교 (이 순서로: A 대 B-1, B-1 대 B-2). 참고 비교는 두 효과가 섞여 결론에 쓰지 않는다."""

_HUB = "base"
"""최종 선정에서 다른 실행과 견주는 실행 (B-1). A 대 B-1 · B-1 대 B-2 가 모두 이 실행을 거친다."""

_VERSION_TITLES = {"base": "기본 모델", "sft": "학습 모델 (LoRA SFT)"}
"""결론의 실행 설명에 쓰는 모델 이름. 없으면 버전 이름 그대로."""

_NO_CONCLUSION = "결론에 쓸 비교(A VS B-1, B-1 VS B-2)가 없다 (실행이 모자란다)."


@dataclass(frozen=True)
class _Score:
    """한 비교의 선정 점수. 버전 선택 규칙 2번(개선 − (악화 + 호출 실패))을 두 실행 비교에 맞춘 것."""

    comp: Comparison
    better: int
    worse: int
    failed_before: int
    """바꾸기 전 실행이 호출에 실패한 판정 문항 수."""
    failed_after: int
    """바꾼 뒤 실행이 호출에 실패한 판정 문항 수."""

    @property
    def value(self) -> int:
        """개선 − 악화 − 바꾼 뒤 호출 실패 + 바꾸기 전 호출 실패. 0 보다 크면 바꾼 뒤가 낫다."""
        return self.better - self.worse - self.failed_after + self.failed_before

    @property
    def winner(self) -> str:
        """나은 실행. 바꾼 뒤가 낫지 않으면(0 이하) 바꾸기 전을 둔다."""
        return self.comp.after if self.value > 0 else self.comp.before


def _conclusion_section(
    plan: JudgePlan,
    final: Final,
    status: Mapping[str, Mapping[str, str]],
    versions: Sequence[str],
    comps: Sequence[Comparison],
    *,
    below: Sequence[str] = (),
    judge: str = "심판",
) -> list[str]:
    """실행 설명 · 최종 선정 · 실행별 결과 · 비교별 4칸. 해석하지 않고 아래 절의 수를 모은다.

    Args:
      plan: 판정 계획.
      final: 문항 → 최종 판정.
      status: 실행 → {문항: 실행 상태}.
      versions: 비교표의 실행 순서.
      comps: 비교 쌍.
      below: 사람-심판 일치율이 기준에 못 미친 기준. 있으면 최종 선정 바로 아래에 그 조건을 한 줄 붙인다.
      judge: 그 줄에 적는 심판 모델 이름 (예: gpt-5.6-luna).
    """
    shown = _concluded(comps)
    if not shown:
        return ["## 결론", "", _NO_CONCLUSION]
    aliases = any(split_run(v)[1] for v in versions)
    scores = {c: _score(plan, final, status, c) for c in comps}
    selection = _selection(scores, shown, comps, _run_intro(versions, aliases), aliases)
    if below:  # 버전 선택 규칙: 일치율이 못 미친 기준과 그 기준에 심판 값이 쓰였다는 점을 결과에 적는다
        note = f"{', '.join(below)} 는 사람-{judge} 일치율이 기준에 못 미쳤지만 {judge} 의 값으로 정했다."
        selection = [*selection[:2], note, "", *selection[2:]]
    lines = ["## 결론", "", *selection]
    rows = [[crit, *(_rate(criterion_counts(final, status, crit, v)) for v in versions)] for crit in CRITERIA]
    rows.append(["응답 성공 (평가 문항 전체)", *(_rate(_answered(status, v)) for v in versions)])
    lines += [
        "### 실행별 결과",
        "",
        "충족 / 해당 (충족률). 해당은 그 기준이 해당하고 응답에 성공한 판정 완료 문항이다.",
        "",
        *_table(["기준", *(_run_name(v, aliases) for v in versions)], rows),
        "",
    ]
    for comp in shown:
        c = four_way(plan, final, status, comp.before, comp.after)
        better, worse = c[FOUR_WAY[1]], c[FOUR_WAY[2]]
        if better > worse:
            trend = f"{FOUR_WAY[1]}이 {FOUR_WAY[2]}보다 {better - worse}건 많다"
        elif worse > better:
            trend = f"{FOUR_WAY[2]}가 {FOUR_WAY[1]}보다 {worse - better}건 많다"
        else:
            trend = f"{FOUR_WAY[1]}과 {FOUR_WAY[2]}가 같다"
        lines += [
            f"### {_pair_name(comp, aliases)} 실험 결과",
            "",
            f"{comp.title} (바꾼 것: {_CHANGED[comp.kind]}).",
            "",
            f"- 4칸 (분모 {sum(c[k] for k in FOUR_WAY)}): " + " · ".join(f"{k} {c[k]}" for k in FOUR_WAY),
            f"- {trend}.",
            "- 제외: " + ", ".join(f"{k} {c[k]}" for k in EXCLUDED),
            "",
        ]
    return lines


def _conclusion_waiting(versions: Sequence[str], comps: Sequence[Comparison], waiting: str) -> list[str]:
    """직접 판정을 아직 집계할 수 없을 때의 결론: 최종 선정 자리에 그 이유를 적고 실행 설명을 둔다."""
    if not _concluded(comps):
        return ["## 결론", "", _NO_CONCLUSION]
    aliases = any(split_run(v)[1] for v in versions)
    return [
        "## 결론",
        "",
        "### 최종 선정",
        "",
        f"직접 판정이 끝나지 않아 아직 없다: {waiting}",
        "",
        *_run_intro(versions, aliases),
        "",
    ]


def _run_intro(versions: Sequence[str], aliases: bool) -> list[str]:
    """최종 선정 바로 아래의 실행 설명. A · B-1 · B-2 가 각각 무엇인지."""
    lines = [f"- {_run_name(v, aliases)}: {_run_desc(v)}" for v in versions]
    if aliases:
        lines += ["", "A VS B-1 은 입력 조건만, B-1 VS B-2 는 모델만 바꾼 비교다."]
    return lines


def _selection(
    scores: Mapping[Comparison, _Score],
    shown: Sequence[Comparison],
    comps: Sequence[Comparison],
    intro: Sequence[str],
    aliases: bool,
) -> list[str]:
    """최종 선정: 비교마다 나은 쪽을 정하고 B-1 을 거쳐 이어 본다. 고른 실행 바로 아래에 실행 설명(intro)을 둔다.

    B-1 보다 나은 실행이 없으면 B-1, 하나면 그 실행이다. 둘(A · B-2)이면 둘을 바로 견준 비교
    (모델과 입력이 함께 바뀐 비교)로 가르고, 그 비교가 없으면 B-1 보다 더 많이 나은 쪽이다.
    """
    hub = [c for c in shown if _HUB in (c.before, c.after)]
    margins = {_other(c): scores[c].value if c.after != _HUB else -scores[c].value for c in hub}
    rivals = [v for v, m in margins.items() if m > 0]
    used = list(hub)
    direct = next((c for c in comps if {c.before, c.after} == set(rivals)), None)  # 나은 실행이 정확히 둘일 때만 맞는다
    if not rivals:
        winner = _HUB
    elif len(rivals) == 1:
        winner = rivals[0]
    elif direct:
        winner = scores[direct].winner
        used.append(direct)
    else:
        winner = max(rivals, key=lambda v: margins[v])
    rows = [
        [
            _pair_name(c, aliases),
            scores[c].better,
            scores[c].worse,
            f"{scores[c].failed_before} / {scores[c].failed_after}",
            scores[c].value,
            _run_name(scores[c].winner, aliases),
        ]
        for c in used
    ]
    lines = [
        f"### 최종 선정: {_run_name(winner, aliases)}",
        "",
        *intro,
        "",
        "비교마다 점수(개선 − 악화 − 바꾼 뒤 호출 실패 + 바꾸기 전 호출 실패)가 0 보다 크면 바꾼 뒤, 아니면 바꾸기 전이 낫다고 보고 "
        f"{_run_name(_HUB, aliases)} 를 거쳐 이어 본다. 평가 README '버전 선택 규칙' 2번을 두 실행 비교에 맞춘 것이다.",
        "",
        *_table(["비교", "개선", "악화", "호출 실패 (전 / 후)", "점수", "나은 쪽"], rows),
        "",
    ]
    if len(hub) > 1:
        lines += [
            f"{' · '.join(_run_name(v, aliases) for v in margins)} 를 한 비교에서 모두 견준 것이 아니라 "
            f"{_run_name(_HUB, aliases)} 를 거쳐 이어 본 선정이다."
            + (f" 둘 다 {_run_name(_HUB, aliases)} 보다 나아 모델과 입력이 함께 바뀐 비교로 둘을 가렸다." if direct else ""),
            "",
        ]
    return lines


def _score(plan: JudgePlan, final: Final, status: Mapping[str, Mapping[str, str]], comp: Comparison) -> _Score:
    c = four_way(plan, final, status, comp.before, comp.after)
    failed = {v: sum(status[v][q] != "ok" for q in plan.judged_qids) for v in (comp.before, comp.after)}
    return _Score(comp, c[FOUR_WAY[1]], c[FOUR_WAY[2]], failed[comp.before], failed[comp.after])


def _other(comp: Comparison) -> str:
    return comp.before if comp.after == _HUB else comp.after


def _run_name(name: str, aliases: bool) -> str:
    """'A (pdf 원문)' 처럼 팀이 부르는 이름과 보고서 표기. 입력 조건 실행이 없으면 보고서 표기만."""
    if aliases and name in RUN_ALIASES:
        return f"{RUN_ALIASES[name]} ({run_title(name)})"
    return run_title(name)


def _run_desc(name: str) -> str:
    version, condition = split_run(name)
    return f"{_VERSION_TITLES.get(version, version)} · {_input_desc(condition)}"


def _input_desc(condition: str | None) -> str:
    return CONDITIONS[condition] if condition else "기본 입력 (청크 + 서비스 프롬프트)"


def _concluded(comps: Sequence[Comparison]) -> list[Comparison]:
    return [c for kind in _CONCLUDED for c in comps if c.kind == kind]


def _comp_names(comps: Sequence[Comparison]) -> list[str]:
    """'파인튜닝 (B-1 VS B-2)' 처럼 비교 종류와 두 실행. 합친 표의 열 이름에 쓴다."""
    aliases = any(split_run(n)[1] for c in comps for n in (c.before, c.after))
    return [f"{c.kind} ({_pair_name(c, aliases)})" for c in comps]


def _pair_name(comp: Comparison, aliases: bool) -> str:
    """'A VS B-1' 처럼 팀이 부르는 이름. 입력 조건 실행이 없으면 실행 이름 그대로."""
    names = [RUN_ALIASES.get(n, n) if aliases else run_title(n) for n in (comp.before, comp.after)]
    return " VS ".join(names)


def _rate(counts: tuple[int, int]) -> str:
    """'충족 / 해당 (충족률)'. 분모가 0 이면 충족률은 확인 안 됨."""
    n, d = counts
    return f"{n} / {d} ({n / d:.1%})" if d else f"{n} / {d} ({MISSING})"


def _answered(status: Mapping[str, Mapping[str, str]], version: str) -> tuple[int, int]:
    return sum(s == "ok" for s in status[version].values()), len(status[version])


# ---------- 앞부분: 실행 결과만으로 만드는 절 ----------


def _meta_section(stage: Stage, versions: Sequence[str]) -> list[str]:
    rows = []
    for v in versions:
        m = read_json(meta_path(stage, v))  # 실행 이름별 기록
        rows.append(
            [
                run_title(v),
                ", ".join(m.get("model_names", [])) or MISSING,
                m.get("started_at", MISSING),
                m.get("finished_at", MISSING),
                m.get("resumed_from", MISSING),
                (m.get("eval_items_sha256") or MISSING)[:12],
            ]
        )
    lines = [
        "## 실행 기록",
        "",
        *_table(["실행", "모델명", "시작", "끝", "이어서 실행 전 기록 수", "문항 목록 해시"], rows),
    ]
    if stage == "final":
        search = next(
            (read_json(meta_path(stage, v)).get("search") for v in versions if meta_path(stage, v).exists()), None
        )
        lines += ["", f"검색 설정: {search or MISSING}"]
    env = environment_summary(stage, versions)
    lines += ["", f"실행 환경 (모든 실행 같음): {env}" if env else f"실행 환경: {MISSING} (기록 없음)"]
    lines += [
        "",
        "생성 설정(thinking 꺼짐 · temperature 0 등)은 평가 설계의 '테스트 전 최종 확인' 결과를 여기에 옮겨 적는다.",
    ]
    return lines


def _run_label(name: str, aliases: bool) -> str:
    """실행 이름 · 모델 버전 · 입력 조건 설명 (예: 'base_pdf = A: base · 지정 원문 PDF 쪽 + 기존 프롬프트')."""
    version, condition = split_run(name)
    alias = f" = {RUN_ALIASES[name]}" if aliases and name in RUN_ALIASES else ""
    return f"{run_title(name)}{alias}: {version} · {_input_desc(condition)}"


_CHANGED: dict[ComparisonKind, str] = {
    "파인튜닝": "모델",
    "컨텍스트 엔지니어링": "입력 조건",
    "참고": "모델 + 입력 조건",
}


def _comparison_section(runs: Runs, versions: Sequence[str], comps: Sequence[Comparison]) -> list[str]:
    """무엇과 무엇을 비교하는지, 비교하는 두 실행의 입력이 얼마나 다른지."""
    aliases = any(split_run(v)[1] for v in versions)
    lines = ["## 비교 구성", "", *(f"- {_run_label(v, aliases)}" for v in versions), ""]
    if not comps:
        return [*lines, "비교할 실행 쌍이 없다 (base 결과가 없거나 실행이 하나뿐이다)."]
    rows = []
    for c in comps:
        before, after = runs[c.before], runs[c.after]
        differ = sum(b.retrieved_ids != a.retrieved_ids for b, a in zip(before, after, strict=True))
        prompts = [{r.prompt_sha256 for r in rs if r.prompt_sha256} for rs in (before, after)]
        prompt = MISSING if not all(prompts) else ("같음" if prompts[0] == prompts[1] else "다름")
        rows.append([c.title, _CHANGED[c.kind], f"{differ} / {len(before)}", prompt])
    lines += _table(["비교", "같게 둔 것 말고 바꾼 것", "지문(id · 순서)이 다른 문항", "프롬프트 틀"], rows)
    lines += [
        "",
        "파인튜닝 비교는 입력(지문 · 순서 · 실제 입력)이 같고 모델만 다르다. 시연 버전 선택은 이 비교로 한다. "
        "컨텍스트 엔지니어링 비교는 모델이 같고 입력 조건만 다르다. "
        "참고 비교는 모델과 입력 조건이 함께 바뀌어 어느 쪽 효과인지 가를 수 없으므로 결론에 쓰지 않는다.",
    ]
    return lines


def _checks_section() -> list[str]:
    c = read_json(checks_path())
    if not c:
        return ["## 데이터 분리 검사", "", MISSING]
    same = ", ".join(f"{s} {n}건" for s, n in c["same_context_as_train"].items())
    return [
        "## 데이터 분리 검사",
        "",
        f"- 문서 겹침: {c['document_overlap']} ({c['checked_at']})",
        f"- 학습 문항과 지문이 같은 평가 문항: {same}",
    ]


def _run_section(runs: Runs) -> list[str]:
    rows = []
    for v, rs in runs.items():
        ok = [r for r in rs if r.ok]
        errors = Counter(r.error_code or "unknown" for r in rs if not r.ok)
        avg = round(sum(len(r.answer or "") for r in ok) / len(ok), 1) if ok else MISSING
        failures = ", ".join(f"{k} {n}" for k, n in errors.items()) or "-"
        rows.append([run_title(v), len(rs), len(ok), len(rs) - len(ok), failures, avg, *_output_limit_cells(rs)])
    header = [
        "실행",
        "전체",
        "응답 성공",
        "호출 실패",
        "실패 내역",
        "평균 답 길이(글자)",
        f"출력 한도({MAX_NEW_TOKENS})에서 끊김",
        "출력 토큰 중앙값 / 최대",
    ]
    note = (
        "끊긴 답도 응답 성공으로 두고 판정한다. 끊김 건수의 분모는 출력 토큰 수를 아는 답이다 "
        f"(생성기가 알려 주지 않은 답은 '{MISSING}')."
    )
    if any(r.error_code == PASSAGES_REQUIRED for rs in runs.values() for r in rs):
        note += (
            f" {PASSAGES_REQUIRED} 는 근거 문서가 없는 예외 문항을 지문 없이 부르지 못한 생성기(Endpoint)의 실패다. "
            "모델 답의 실패가 아니며, 예외 문항은 지문 없이 부를 수 있는 Colab 생성기로 실행한다."
        )
    return ["## 실행 결과 (평가 문항 전체)", "", *_table(header, rows), "", note, "", *_shape_section(runs)]


def _shape_section(runs: Runs) -> list[str]:
    """답 모양 자동 보조 지표. 판정 · 버전 선택에 쓰지 않는다."""
    rows = []
    for v, rs in runs.items():
        s = answer_shape([r for r in rs if has_evidence(r.gold)])
        values = f"{s.values_matched} / {s.values_total}" if s.values_total else MISSING
        cites = f"{s.unsupported_answers} / {s.cited_answers}" if s.cited_answers else "인용 없음"
        rows.append(
            [
                run_title(v),
                s.answered,
                _decimal(s.length_ratio, MISSING),
                _decimal(s.source_overlap, MISSING),
                values,
                cites,
                _decimal(s.char_f1, MISSING),
            ]
        )
        exceptions = [r for r in rs if not has_evidence(r.gold)]
        if exceptions:
            e = answer_shape(exceptions)
            rows.append(
                [
                    f"{run_title(v)} · 예외 문항",
                    e.answered,
                    _decimal(e.length_ratio, MISSING),
                    NO_GOLD,
                    NO_GOLD,
                    NO_GOLD,
                    _decimal(e.char_f1, MISSING),
                ]
            )
    note = (
        "자동 보조 지표 (판정 · 버전 선택에 쓰지 않는다). "
        "근거 문서가 없는 예외 문항(범위 밖 · 인젝션 등)은 '· 예외 문항' 행에 따로 집계하고, 받은 지문과 비교하는 세 칸은 '해당 없음'이다. "
        "길이 비율이 줄었다면 빠진 조건이 없는지 c2 · c3 판정으로 확인한다. "
        "수치 일치는 참고 답과 지문에 함께 나오는 숫자 표현(10일, 100분의 2 …)이 답에도 있는 수다 (c3 보조). "
        "근거 없는 조문 인용은 지문에 없는 제N조 · 별표 N 을 말한 답 수다 (c4 보조). "
        "글자 F1 은 답이 짧아져도 오를 수 있어 길이 비율과 함께 본다 (튜터 실험의 f1 과 정의가 다를 수 있다)."
    )
    header = [
        "실행",
        "응답 성공",
        "답 길이 / 참고 답 길이 (중앙값)",
        "원문 겹침 (중앙값)",
        "수치 일치",
        "근거 없는 조문 인용 (답 수 / 인용한 답)",
        "글자 F1 (중앙값)",
    ]
    return ["### 답 모양 (자동 보조 지표)", "", *_table(header, rows), "", note]


def _ragas_section(stage: Stage, loaded: Mapping[str, InputScores | None]) -> list[str]:
    """입력 지문 RAGAS 보조 지표. loaded 는 실행 → 점수 파일(report/ragas_inputs.py 가 씀)에서 읽은 점수."""
    models = sorted({str(s.judge.get("model")) for s in loaded.values() if s and s.judge and s.judge.get("model")})
    name = " · ".join(models) or "LLM 심판"  # 점수를 매긴 모델 이름. 문장에 '심판' 대신 쓴다
    title = f"### 입력 지문 RAGAS ({name} 보조 지표)"
    if all(s is None for s in loaded.values()):
        return [
            title,
            "",
            f"점수 파일이 없다 ({MISSING}). 매기려면 선택 설치 [ragas] 뒤 "
            f"`uv run --env-file .env python -m evaluation.report.ragas_inputs --stage {stage}` 를 실행하고 비교표를 다시 만든다.",
        ]
    rows = []
    for v, s in loaded.items():
        if s is None:
            rows.append([run_title(v), *[MISSING] * 6])
            continue
        not_yet = s.targets - len(s.scores) - s.failed
        rows.append([run_title(v), s.targets, *(_ragas_median(s, m) for m in METRICS), s.failed, not_yet, s.unreadable])
    header = [
        "실행",
        "매길 문항",
        "문맥 재현율 (중앙값)",  # METRICS 순서
        "문맥 정밀도 (중앙값)",
        f"{name} 실패",
        "아직 안 매김",
        "지문을 잘라 내지 못함",
    ]
    judges = {json.dumps(s.judge, ensure_ascii=False, sort_keys=True) for s in loaded.values() if s and s.judge}
    if len(judges) == 1:
        judge_line = f"{name} 설정: `{judges.pop()}`"
    else:
        judge_line = f"실행마다 RAGAS 모델 설정이 달라 점수를 서로 비교하지 않는다: {', '.join(f'`{j}`' for j in sorted(judges))}"
    note = (
        f"모델이 실제로 받은 지문(잘린 지문은 잘린 그대로)을 참고 답 기준으로 {name} 이 매긴 보조 점수다. "
        "판정 · 버전 선택에 쓰지 않는다. "
        "문맥 재현율은 참고 답 문장이 지문으로 뒷받침되는 비율, 문맥 정밀도는 참고 답에 쓸모 있는 지문이 위쪽에 온 정도다 (n = 점수가 나온 문항). "
        "입력이 같은 실행끼리(모델만 바꾼 비교)는 점수가 같으므로, 입력 조건을 바꾼 비교에만 쓴다. "
        f"{name} 실패는 0점이 아니라 따로 집계한다. 매길 문항은 응답 성공 · 근거 문서가 있는 답이다."
    )
    return [title, "", *_table(header, rows), "", note, judge_line]


def _ragas_median(scores: InputScores, metric: str) -> str:
    values = [v for s in scores.scores.values() if (v := s.get(metric)) is not None]
    return f"{statistics.median(values):.2f} (n={len(values)})" if values else MISSING


def _output_limit_cells(records: Sequence[RunRecord]) -> list[str]:
    s = output_limit(records)
    if not s.known:
        return [MISSING, MISSING]
    hit = f"{s.hit} / {s.known}"
    if s.known < s.answered:
        hit += f" ({MISSING} {s.answered - s.known})"
    return [hit, f"{s.median_tokens:g} / {s.longest_tokens}"]


def _coverage_section(stage: Stage, runs: Runs) -> list[str]:
    """근거 페이지가 검색 결과 · 실제 입력에 있었는지 (코드 판정, 모델 답과 무관)."""
    first = next(iter(runs.values()))
    lines = ["## 근거 위치 (코드 판정, 평가 문항 전체)", ""]
    if stage == "final":
        retrieved = Counter(retrieved_coverage(r) for r in first)
        lines += [
            f"- 근거 페이지가 검색 결과에: 전부 {retrieved['전부']} · 일부 {retrieved['일부']} · 없음 {retrieved['없음']}"
            f" · {NO_GOLD} {retrieved[NO_GOLD]} (분모 {len(first)}). '없음'이 검색 근거 부족이다",
            "",
        ]
    rows = []
    for v, rs in runs.items():
        cov = Counter(gold_coverage(r) or MISSING for r in rs)
        rows.append([run_title(v), cov["전부"], cov["일부"], cov["없음"], cov[NO_GOLD], cov[MISSING]])
    lines += _table(
        ["실행", "실제 입력에 근거 전부", "일부", "없음", f"{NO_GOLD}(근거 문서 없음)", "확인 안 됨(호출 실패)"], rows
    )
    lines += [
        "",
        "검색됐는데 입력에 없거나 일부만 있으면 입력 구성 누락이다 (지문이 한도로 빠짐 · 잘림).",
        f"'{NO_GOLD}'는 근거 문서가 없는 예외 문항(범위 밖 · 인젝션 등)이다. 근거를 찾았는지 따지지 않는다.",
        "여러 쪽에 걸친 지문은 걸친 쪽(Passage.pages)을 모두 본다. pages 를 채우지 않은 지문은 시작 쪽만 보므로 "
        "둘째 쪽부터 근거인 문항을 '일부' · '없음'으로 잡힐 수 있다.",
    ]
    return lines


# ---------- 뒷부분: 직접 판정 ----------


def _judged_section(
    stage: Stage,
    plan: JudgePlan,
    final: Final,
    index: Index,
    versions: Sequence[str],
    comps: Sequence[Comparison],
    *,
    overlap: OverlapStats | None,
    review: ReviewStats | None,
) -> list[str]:
    """직접 판정 절. 판정자 시트로 판정했으면 overlap, LLM 심판 시트로 판정했으면 review 를 준다."""
    status = status_by_version(index)
    if review is not None:
        judge = read_json(llm_meta_path(stage)).get("judge", {})
        who = (
            f"판정: LLM 심판 {judge.get('model', MISSING)} (프롬프트 {judge.get('prompt_sha256', MISSING)}) "
            f"+ 사람 검수 (검수 값이 있으면 그 값), 시드 {plan.seed}"
        )
    else:
        who = f"겹쳐 판정 {len(plan.overlap_qids)}, 판정자 {', '.join(plan.judges)}, 시드 {plan.seed}"
    lines = ["## 직접 판정", "", f"판정 문항 {len(plan.judged_qids)} / 평가 문항 {len(plan.qids)} ({who})", ""]
    if review is not None:
        lines += _review_section(review, judge.get("model", "심판"))
    lines += _four_way_section(plan, final, status, comps)
    lines += _criteria_section(final, status, versions)
    lines += _question_type_section(stage, plan, final, status, comps)
    if stage == "final":
        lines += _no_evidence_section(final, index, versions)
    lines += _cause_section(stage, plan, final, index, versions)
    if overlap is not None:
        lines += [
            "",
            f"### 겹쳐 판정: 일치 {overlap.agreed} / 비교 {overlap.compared}, "
            f"다른 칸 {overlap.conflict_fields}, 합의 대기 문항 {overlap.pending_consensus}",
        ]
    return lines


def _review_section(review: ReviewStats, judge: str) -> list[str]:
    """판정 출처와 기준별 사람-심판 일치율. 심판 값을 결론에 쓸 수 있는 기준만 '<심판 모델> 값 사용'이다.

    검수가 다 끝나고, 기준의 검수 칸이 AGREEMENT_MIN_CELLS 이상이고, 칸이 있는 묶음(갈린 문항 · 나머지)마다
    일치율이 AGREEMENT_MIN 이상이어야 한다.
    """
    decisions = _review_decisions(review)
    rows = []
    for crit, groups in review.agreement.items():
        cells = []
        for g in (DISCORDANT, OTHERS):
            agree, total = groups[g]
            cells += [f"{agree} / {total}", f"{agree / total:.2f}" if total else MISSING]
        decision = f"{judge} 값 사용" if decisions[crit] == _JUDGE_OK else decisions[crit]
        rows.append([crit, *cells, decision])
    short = [crit for crit, d in decisions.items() if d != _JUDGE_OK]
    lines = [
        "### 판정 출처",
        "",
        f"- 검수 문항: 검수 끝남 {review.review_done} / {review.review_target}",
        f"- 사람 값이 있는 문항 {review.reviewed}, {judge} 값만으로 판정한 문항 {review.judge_only}",
        "",
        f"### 사람-{judge} 일치율 (기준 {AGREEMENT_MIN}, 검수 문항에서 사람과 {judge} 가 둘 다 적은 칸, "
        f"기준마다 {AGREEMENT_MIN_CELLS}칸 이상)",
        "",
        f"검수 문항은 {judge} 판정으로 파인튜닝 비교가 갈린 문항을 먼저 골랐다. 두 묶음을 따로 집계하고, 칸이 있는 묶음마다 기준을 넘어야 한다.",
        "",
        *_table(["기준", f"{DISCORDANT} 일치 / 비교", "일치율", f"{OTHERS} 일치 / 비교", "일치율", "판단"], rows),
        "",
    ]
    if short:
        lines += [
            f"검수가 끝나지 않았거나 칸이 모자라거나 일치율이 기준에 못 미친 기준({', '.join(short)})은 {judge} 값을 결론에 쓰지 않는다. "
            "그 기준은 사람이 전 문항을 판정하거나, 아래 집계를 결론에 쓰지 않는다. 발표 사례는 사람이 원문과 대조한 문항에서만 고른다.",
            "",
        ]
    return lines


_JUDGE_OK = "심판 값 사용"
"""사람-심판 일치율 판단 중 심판 값을 결론에 쓸 수 있는 것. 보고서에는 '<심판 모델> 값 사용'으로 적는다."""
_BELOW = "미달"
"""사람-심판 일치율 판단 중 검수는 끝났고 칸도 충분한데 일치율이 기준에 못 미친 것."""


def _review_decisions(review: ReviewStats) -> dict[str, str]:
    """기준 → 판단 (검수 진행 중 · 비교 칸 부족 · 미달 · 심판 값 사용). 조건은 _review_section 설명과 같다."""
    finished = review.review_target > 0 and review.review_done == review.review_target
    out = {}
    for crit, groups in review.agreement.items():
        if not finished:
            out[crit] = "검수 진행 중"
        elif sum(n for _, n in groups.values()) < AGREEMENT_MIN_CELLS:
            out[crit] = "비교 칸 부족"
        elif any(n and a / n < AGREEMENT_MIN for a, n in groups.values()):
            out[crit] = _BELOW
        else:
            out[crit] = _JUDGE_OK
    return out


def _question_type_section(
    stage: Stage, plan: JudgePlan, final: Final, status: dict[str, dict[str, str]], comps: Sequence[Comparison]
) -> list[str]:
    """비교마다 질문 유형별 4칸 집계. 유형 파일이 없으면 그 사실만 적는다."""
    types = read_json(question_types_path(stage))
    title = "### 질문 유형별 (판정 문항, 건수만. 유형별 분모가 작아 비율로 말하지 않는다)"
    if not types:
        return [
            "",
            title,
            "",
            f"{MISSING} ({question_types_path(stage).name} 없음. 따로 받은 골든데이터셋을 {QA_DIR} 에 두고 "
            "저장소 루트에서 `python -m evaluation.question_types` 로 만든다)",
            "",
        ]
    if not comps:
        return ["", title, "", "비교할 실행 쌍이 없어 만들지 않았다", ""]
    groups: dict[str, list[str]] = {}
    for q in plan.judged_qids:
        groups.setdefault(types.get(q, MISSING), []).append(q)
    shown = (FOUR_WAY[1], FOUR_WAY[2])  # 비교 셋을 한 표에 두려고 개선 · 악화만 싣는다
    rows = []
    for t, qids in sorted(groups.items()):
        counts = [four_way(plan, final, status, c.before, c.after, qids=qids) for c in comps]
        rows.append([t, len(qids), *(c[k] for c in counts for k in shown)])
    # 열 이름을 '비교 / 칸' 두 줄로 나눠 표 폭을 줄인다 (HTML 에서 <br> 이 줄바꿈이 된다)
    header = ["질문 유형", "판정 문항", *(f"{name}<br>{k}" for name in _comp_names(comps) for k in shown)]
    return [
        "",
        title,
        "",
        *_table(header, rows),
        "",
        "둘 다 충족 · 둘 다 미충족 · 제외 건수는 싣지 않았다. 비교마다의 합계는 위 4칸 집계에 있다.",
        "",
    ]


def _four_way_section(
    plan: JudgePlan, final: Final, status: dict[str, dict[str, str]], comps: Sequence[Comparison]
) -> list[str]:
    if not comps:
        return ["4칸 집계: 비교할 실행 쌍이 없어 만들지 않았다 (base 결과가 없거나 실행이 하나뿐이다)", ""]
    counts = [four_way(plan, final, status, c.before, c.after) for c in comps]
    rows = [[k, *(c[k] for c in counts)] for k in FOUR_WAY]
    rows.append(["분모 (4칸 합)", *(sum(c[k] for k in FOUR_WAY) for c in counts)])
    rows += [[f"제외: {k}", *(c[k] for c in counts)] for k in EXCLUDED]
    return ["### 4칸 집계", "", *_table(["", *_comp_names(comps)], rows), ""]


def _criteria_section(final: Final, status: dict[str, dict[str, str]], versions: Sequence[str]) -> list[str]:
    rows = []
    for crit, desc in CRITERIA.items():
        cells = []
        for v in versions:
            yes, total = criterion_counts(final, status, crit, v)
            cells.append(f"{yes} / {total}")
        rows.append([crit, desc, *cells])
    title = "### 기준별 충족 (충족 / 그 기준이 해당하는 판정 완료 문항)"
    return [title, "", *_table(["기준", "설명", *map(run_title, versions)], rows)]


def _no_evidence_section(final: Final, index: Index, versions: Sequence[str]) -> list[str]:
    missing = missing_evidence(final, index, versions)
    rows = []
    for v in versions:
        behaviors = Counter(jd.answers[v]["no_evidence"] for jd in missing)
        rows.append([run_title(v), *(behaviors[ch] for ch in NO_EVIDENCE_CHOICES), behaviors[""]])
    lines = ["", f"### 근거가 입력에 다 들어가지 않은 판정 문항의 답 (분모 {len(missing)})", ""]
    return lines + _table(["실행", *NO_EVIDENCE_CHOICES, "미기록"], rows)


def _cause_section(stage: Stage, plan: JudgePlan, final: Final, index: Index, versions: Sequence[str]) -> list[str]:
    shown = [c for c in CAUSES if stage == "final" or c != NEEDS_CONTRAST]
    rows = []
    for v in versions:
        causes = cause_counts(stage, plan, final, index, v)
        rows.append([run_title(v), *(causes[c] for c in shown), sum(causes.values())])
    lines = ["", "### 실패 원인 (직접 판정 문항 중 미충족 · 호출 실패한 답, 처음 해당하는 하나)", ""]
    lines += _table(["실행", *shown, "합계"], rows)
    if stage == "final":
        lines += [
            "",
            "'원인 대조 필요'는 지정 원문 재실행으로 '다른 검색 지문의 영향'과 '근거 해석 오류'를 가른다 (아직 구현 안 됨).",
        ]
    return lines


# ---------- 한 페이지 보고서 · 가림을 푼 판정 파일 ----------


def _item_views(
    stage: Stage,
    versions: Sequence[str],
    index: Index,
    *,
    final: Final,
    judged_by: Mapping[str, str],
    comps: Sequence[Comparison],
    ragas: Mapping[str, InputScores | None],
) -> list[ItemView]:
    """한 페이지 보고서의 문항 카드 (평가 문항 순서). 직접 판정하지 않은 문항은 판정 · 4칸 칸이 비어 있다."""
    status = status_by_version(index)
    views = []
    for q, ref in index[versions[0]].items():
        jd = final.get(q)
        outcomes = {c.title: item_outcome(final, status, c.before, c.after, q) for c in comps} if q in final else {}
        answers = {}
        for v in versions:
            r = index[v][q]
            verdicts = {c: "-" if jd.applies[c] == "N" else jd.answers[v][c] for c in CRITERIA} if jd else {}
            scores = ragas.get(v)
            answers[run_title(v)] = AnswerView(
                status=r.status,
                text=(r.answer or "") if r.ok else f"[{r.error_code}] {r.error or ''}",
                verdicts=verdicts,
                cause=failure_cause(stage, r, jd, v) or "",
                ragas=scores.scores.get(q) if scores else None,
            )
        views.append(
            ItemView(
                qid=q,
                question=ref.question,
                reference=ref.reference_answer,
                gold=gold_label(ref.gold),
                judged_by=judged_by.get(q, ""),
                outcomes=outcomes,
                answers=answers,
                evidence_sentence=jd.evidence_sentence if jd else "",
                note=jd.note if jd else "",
            )
        )
    return views


def _write_unblinded(
    stage: Stage, plan: JudgePlan, final: Final, index: Index, versions: Sequence[str], judged_by: Mapping[str, str]
) -> None:
    """가림을 푼 판정. 해당 없음(applies=N) 기준은 '-' 로 적는다. judged_by 는 문항 → 판정한 사람 (judges 칸)."""
    header = ["qid", "question", "reference_answer", "judges", *(f"applies_{c}" for c in CRITERIA)]
    for v in versions:
        header += [
            f"{v}_status",
            f"{v}_answer",
            f"{v}_hit_max_tokens",
            f"{v}_length_ratio",
            f"{v}_source_overlap",
            f"{v}_values_matched",
            f"{v}_unsupported_citations",
            f"{v}_char_f1",
            *(f"{v}_{f}" for f in ANSWER_FIELDS),
            f"{v}_cause",
        ]
    header += ["evidence_sentence", "note"]
    rows = [_unblinded_row(stage, q, final[q], index, versions, judged_by.get(q, "")) for q in plan.judged_qids]
    write_csv(unblinded_path(stage), header, rows)


def _unblinded_row(
    stage: Stage, q: str, jd: Judgment | None, index: Index, versions: Sequence[str], judged_by: str
) -> dict[str, str]:
    ref = index[versions[0]][q]
    row = {
        "qid": q,
        "question": ref.question,
        "reference_answer": ref.reference_answer,
        "judges": judged_by,
    }
    for v in versions:
        row[f"{v}_status"] = index[v][q].status
        row[f"{v}_answer"] = index[v][q].answer or ""
        row[f"{v}_hit_max_tokens"] = _hit_cell(index[v][q])
        row[f"{v}_length_ratio"] = _decimal(length_ratio(index[v][q]), "")
        row[f"{v}_source_overlap"] = _decimal(source_overlap(index[v][q]), "")
        values = value_match(index[v][q])
        row[f"{v}_values_matched"] = f"{values[0]}/{values[1]}" if values and values[1] else ""
        row[f"{v}_unsupported_citations"] = ", ".join(unsupported_citations(index[v][q]) or [])
        row[f"{v}_char_f1"] = _decimal(char_f1(index[v][q]), "")
        row[f"{v}_cause"] = failure_cause(stage, index[v][q], jd, v) or ""
    if jd is not None:
        row.update({f"applies_{c}": jd.applies[c] for c in CRITERIA})
        for v in versions:
            row.update({f"{v}_{c}": "-" if jd.applies[c] == "N" else jd.answers[v][c] for c in CRITERIA})
            row[f"{v}_no_evidence"] = jd.answers[v]["no_evidence"]
        row.update(evidence_sentence=jd.evidence_sentence, note=jd.note)
    return row


def _decimal(value: float | None, missing: str) -> str:
    """소수 둘째 자리. 값이 없으면 missing (비교표는 '확인 안 됨', 가림 푼 판정 파일은 빈칸)."""
    return missing if value is None else f"{value:.2f}"


def _hit_cell(record: RunRecord) -> str:
    """출력 한도에서 끊겼으면 Y, 아니면 N. 응답이 없으면 빈칸, 모르면 '확인 안 됨'."""
    if not record.ok:
        return ""
    hit = record.hit_max_tokens
    return MISSING if hit is None else ("Y" if hit else "N")
