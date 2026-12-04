"""비교표: 버전 간 입력 · 실행 환경이 같은지 확인하고, 집계 결과를 비교표(report_{stage}.md)와 가림을 푼 판정 파일(judge_{stage}.csv)로 쓴다.

비교표 앞부분(실행 기록 · 분리 검사 · 실행 결과 · 근거 위치)은 실행 결과만으로 만들고,
뒷부분(직접 판정)은 판정자 시트를 합친 뒤 tally.py 로 센다. 계산 규칙은 tally.py 에 있다.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence

from common.constants import MAX_NEW_TOKENS
from common.types import Stage
from evaluation.criteria import CRITERIA
from evaluation.files import (
    Runs,
    applies_path,
    checks_path,
    consensus_path,
    meta_path,
    question_types_path,
    read_json,
    report_path,
    sheet_path,
    unblinded_path,
    write_csv,
)
from evaluation.judge.applies import check_applies_lock, load_applies
from evaluation.judge.merge import Judgment, OverlapStats, merge_judgments
from evaluation.judge.plan import JudgePlan, load_key, load_plan
from evaluation.record import RunRecord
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
    length_ratio,
    missing_evidence,
    output_limit,
    source_overlap,
    status_by_version,
    unsupported_citations,
    value_match,
)
from evaluation.run.checks import gold_coverage, retrieved_coverage
from evaluation.run.conditions import check_same_conditions, environment_summary
from evaluation.run.runner import by_qid, judged_versions, load_runs
from evaluation.settings import ANSWER_FIELDS, MISSING, NO_EVIDENCE_CHOICES

logger = logging.getLogger(__name__)


def build_report(stage: Stage) -> str:
    """비교표를 만들어 report_{stage}.md 에 쓰고 돌려준다.

    Raises:
      DataValidationError: 버전 간 입력이나 실행 환경이 다르거나, 판정 시트에 쓸 수 없는 값이 있을 때.
    """
    runs = load_runs(stage)
    check_same_conditions(stage, runs)  # 입력 · 실행 환경이 다르면 비교 자체가 의미 없으므로 가장 먼저 확인한다
    versions = judged_versions(runs)
    # 앞부분(실행 기록 · 분리 검사 · 실행 결과 · 근거 위치)은 판정 없이 실행 결과만으로 만든다
    lines = [f"# 비교표 ({stage})", "", *_meta_section(stage, list(runs)), "", *_checks_section(), ""]
    lines += [*_run_section(runs), "", *_coverage_section(stage, runs), ""]
    plan = load_plan(stage)
    waiting = _judging_not_ready(stage, plan)
    if waiting:
        lines += ["## 직접 판정", "", waiting]
    else:
        # 뒷부분(직접 판정)은 판정자 시트를 대응표로 풀어 합친 뒤 집계한다
        index = by_qid(runs, versions)
        status = status_by_version(index)
        ok_versions = {}
        for q in plan.judged_qids:
            ok_versions[q] = [v for v in versions if status[v][q] == "ok"]
        applies, _ = load_applies(stage, plan)
        check_applies_lock(stage, applies)  # 판정자 시트를 만든 뒤 해당 기준이 바뀌었으면 집계하지 않는다
        final, overlap = merge_judgments(stage, plan, load_key(stage), applies, ok_versions)
        _write_unblinded(stage, plan, final, index, versions)
        lines += _judged_section(stage, plan, final, overlap, index, versions)
        if overlap.pending_consensus:
            logger.warning(
                "겹쳐 판정이 다른 문항 %d개: %s 의 final 칸에 합의값을 적고 다시 실행하세요",
                overlap.pending_consensus,
                consensus_path(stage),
            )
    report = "\n".join(lines) + "\n"
    report_path(stage).write_text(report, encoding="utf-8")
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
    if not sheet_path(stage, 0).exists():
        return "해당 기준은 다 채워졌습니다. eval-sheet 를 다시 실행해 판정자 시트를 만드세요"
    return None


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return lines


# ---------- 앞부분: 실행 결과만으로 만드는 절 ----------


def _meta_section(stage: Stage, versions: Sequence[str]) -> list[str]:
    rows = []
    for v in versions:
        m = read_json(meta_path(stage, v))
        rows.append(
            [
                v,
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
        *_table(["버전", "모델명", "시작", "끝", "이어서 실행 전 기록 수", "문항 목록 해시"], rows),
    ]
    if stage == "final":
        search = next(
            (read_json(meta_path(stage, v)).get("search") for v in versions if meta_path(stage, v).exists()), None
        )
        lines += ["", f"검색 설정: {search or MISSING}"]
    env = environment_summary(stage, versions)
    lines += ["", f"실행 환경 (모든 버전 같음): {env}" if env else f"실행 환경: {MISSING} (기록 없음)"]
    lines += [
        "",
        "생성 설정(thinking 꺼짐 · temperature 0 등)은 평가 설계의 '테스트 전 최종 확인' 결과를 여기에 옮겨 적는다.",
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
        rows.append([v, len(rs), len(ok), len(rs) - len(ok), failures, avg, *_output_limit_cells(rs)])
    header = [
        "버전",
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
    return ["## 실행 결과 (평가 문항 전체)", "", *_table(header, rows), "", note, "", *_shape_section(runs)]


def _shape_section(runs: Runs) -> list[str]:
    """답 모양 자동 보조 지표. 판정 · 버전 선택에 쓰지 않는다."""
    rows = []
    for v, rs in runs.items():
        s = answer_shape(rs)
        values = f"{s.values_matched} / {s.values_total}" if s.values_total else MISSING
        cites = f"{s.unsupported_answers} / {s.cited_answers}" if s.cited_answers else "인용 없음"
        rows.append(
            [
                v,
                s.answered,
                _decimal(s.length_ratio, MISSING),
                _decimal(s.source_overlap, MISSING),
                values,
                cites,
                _decimal(s.char_f1, MISSING),
            ]
        )
    note = (
        "자동 보조 지표 (판정 · 버전 선택에 쓰지 않는다). 길이 비율이 줄었다면 빠진 조건이 없는지 c2 · c3 판정으로 확인한다. "
        "수치 일치는 참고 답과 지문에 함께 나오는 숫자 표현(10일, 100분의 2 …)이 답에도 있는 수다 (c3 보조). "
        "근거 없는 조문 인용은 지문에 없는 제N조 · 별표 N 을 말한 답 수다 (c4 보조). "
        "글자 F1 은 답이 짧아져도 오를 수 있어 길이 비율과 함께 본다 (튜터 실험의 f1 과 정의가 다를 수 있다)."
    )
    header = [
        "버전",
        "응답 성공",
        "답 길이 / 참고 답 길이 (중앙값)",
        "원문 겹침 (중앙값)",
        "수치 일치",
        "근거 없는 조문 인용 (답 수 / 인용한 답)",
        "글자 F1 (중앙값)",
    ]
    return ["### 답 모양 (자동 보조 지표)", "", *_table(header, rows), "", note]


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
            f" (분모 {len(first)}). '없음'이 검색 근거 부족이다",
            "",
        ]
    rows = []
    for v, rs in runs.items():
        cov = Counter(gold_coverage(r) or MISSING for r in rs)
        rows.append([v, cov["전부"], cov["일부"], cov["없음"], cov[MISSING]])
    lines += _table(["버전", "실제 입력에 근거 전부", "일부", "없음", "확인 안 됨(호출 실패)"], rows)
    lines += ["", "검색됐는데 입력에 없거나 일부만 있으면 입력 구성 누락이다 (지문이 한도로 빠짐 · 잘림)."]
    return lines


# ---------- 뒷부분: 직접 판정 ----------


def _judged_section(
    stage: Stage, plan: JudgePlan, final: Final, overlap: OverlapStats, index: Index, versions: Sequence[str]
) -> list[str]:
    status = status_by_version(index)
    lines = [
        "## 직접 판정",
        "",
        f"판정 문항 {len(plan.judged_qids)} / 평가 문항 {len(plan.qids)} (겹쳐 판정 {len(plan.overlap_qids)}), "
        f"판정자 {', '.join(plan.judges)}, 시드 {plan.seed}",
        "",
    ]
    lines += _four_way_section(plan, final, status, versions)
    lines += _criteria_section(final, status, versions)
    lines += _question_type_section(stage, plan, final, status, versions)
    if stage == "final":
        lines += _no_evidence_section(final, index, versions)
    lines += _cause_section(stage, plan, final, index, versions)
    lines += [
        "",
        f"### 겹쳐 판정: 일치 {overlap.agreed} / 비교 {overlap.compared}, "
        f"다른 칸 {overlap.conflict_fields}, 합의 대기 문항 {overlap.pending_consensus}",
    ]
    return lines


def _question_type_section(
    stage: Stage, plan: JudgePlan, final: Final, status: dict[str, dict[str, str]], versions: Sequence[str]
) -> list[str]:
    """질문 유형별 4칸 집계 (base 대 학습 버전). 유형 파일이 없으면 그 사실만 적는다."""
    types = read_json(question_types_path(stage))
    title = "### 질문 유형별 (판정 문항, 건수만. 유형별 분모가 작아 비율로 말하지 않는다)"
    if not types:
        return ["", title, "", f"{MISSING} ({question_types_path(stage).name} 없음)", ""]
    if "base" not in versions:
        return ["", title, "", "base 결과가 없어 만들지 않았다", ""]
    groups: dict[str, list[str]] = {}
    for q in plan.judged_qids:
        groups.setdefault(types.get(q, MISSING), []).append(q)
    lines = ["", title, ""]
    for other in (v for v in versions if v != "base"):
        rows = []
        for t, qids in sorted(groups.items()):
            c = four_way(plan, final, status, "base", other, qids=qids)
            rows.append([t, len(qids), *(c[k] for k in FOUR_WAY), sum(c[k] for k in EXCLUDED)])
        lines += [f"base 대 {other}", "", *_table(["질문 유형", "판정 문항", *FOUR_WAY, "제외"], rows), ""]
    return lines


def _four_way_section(
    plan: JudgePlan, final: Final, status: dict[str, dict[str, str]], versions: Sequence[str]
) -> list[str]:
    if "base" not in versions:
        return ["4칸 집계: base 결과가 없어 만들지 않았다", ""]
    lines: list[str] = []
    for other in (v for v in versions if v != "base"):
        c = four_way(plan, final, status, "base", other)
        lines += [f"### 4칸 집계: base 대 {other} (분모 {sum(c[k] for k in FOUR_WAY)})", ""]
        lines += _table(["", "건수"], [[k, c[k]] for k in FOUR_WAY])
        lines += ["", "제외: " + ", ".join(f"{k} {c[k]}" for k in EXCLUDED), ""]
    return lines


def _criteria_section(final: Final, status: dict[str, dict[str, str]], versions: Sequence[str]) -> list[str]:
    rows = []
    for crit, desc in CRITERIA.items():
        cells = []
        for v in versions:
            yes, total = criterion_counts(final, status, crit, v)
            cells.append(f"{yes} / {total}")
        rows.append([crit, desc, *cells])
    title = "### 기준별 충족 (충족 / 그 기준이 해당하는 판정 완료 문항)"
    return [title, "", *_table(["기준", "설명", *versions], rows)]


def _no_evidence_section(final: Final, index: Index, versions: Sequence[str]) -> list[str]:
    missing = missing_evidence(final, index, versions)
    rows = []
    for v in versions:
        behaviors = Counter(jd.answers[v]["no_evidence"] for jd in missing)
        rows.append([v, *(behaviors[ch] for ch in NO_EVIDENCE_CHOICES), behaviors[""]])
    lines = ["", f"### 근거가 입력에 다 들어가지 않은 판정 문항의 답 (분모 {len(missing)})", ""]
    return lines + _table(["버전", *NO_EVIDENCE_CHOICES, "미기록"], rows)


def _cause_section(stage: Stage, plan: JudgePlan, final: Final, index: Index, versions: Sequence[str]) -> list[str]:
    shown = [c for c in CAUSES if stage == "final" or c != NEEDS_CONTRAST]
    rows = []
    for v in versions:
        causes = cause_counts(stage, plan, final, index, v)
        rows.append([v, *(causes[c] for c in shown), sum(causes.values())])
    lines = ["", "### 실패 원인 (직접 판정 문항 중 미충족 · 호출 실패한 답, 처음 해당하는 하나)", ""]
    lines += _table(["버전", *shown, "합계"], rows)
    if stage == "final":
        lines += [
            "",
            "'원인 대조 필요'는 지정 원문 재실행으로 '다른 검색 지문의 영향'과 '근거 해석 오류'를 가른다 (아직 구현 안 됨).",
        ]
    return lines


# ---------- 가림을 푼 판정 파일 ----------


def _write_unblinded(stage: Stage, plan: JudgePlan, final: Final, index: Index, versions: Sequence[str]) -> None:
    """가림을 푼 판정. 해당 없음(applies=N) 기준은 '-' 로 적는다."""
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
    rows = [_unblinded_row(stage, plan, q, final[q], index, versions) for q in plan.judged_qids]
    write_csv(unblinded_path(stage), header, rows)


def _unblinded_row(
    stage: Stage, plan: JudgePlan, q: str, jd: Judgment | None, index: Index, versions: Sequence[str]
) -> dict[str, str]:
    ref = index[versions[0]][q]
    row = {
        "qid": q,
        "question": ref.question,
        "reference_answer": ref.reference_answer,
        "judges": ", ".join(plan.judges[j] for j in plan.assignment[q]),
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
