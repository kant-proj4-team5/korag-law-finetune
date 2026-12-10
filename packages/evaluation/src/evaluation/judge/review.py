"""LLM 심판 판정 시트(judge_{stage}_llm.csv): 심판 값과 사람 검수 칸을 한 시트에 두고, 최종 판정과 일치율을 낸다.

시트 칸
- judge_<라벨>_<기준>: 심판 값 (Y/N, 심판이 정하지 못했으면 빈칸). 시트를 다시 만들면 덮어쓰므로 고치지 않는다
- review_<라벨>_<기준>: 사람 검수 값. 비워 두면 심판 값, Y/N 을 적으면 사람 값이 최종이다
- review_target: 검수 문항이면 Y (심판 판정이 끝난 뒤, 사람이 보기 전에 시드로 고른 문항)

일치율은 검수 문항에서만 낸다. 검수 문항은 파인튜닝 비교가 갈린 문항을 먼저 고르므로, 갈린 문항과 나머지를 따로 집계한다.
검수 문항 밖에 적은 사람 값은 최종 판정에는 쓰지만 일치율에는 넣지 않는다 (고른 표본이 아니다).

해당 기준은 해당 기준 시트(judge/applies.py)에서 오고 잠겨 있다. 검수자는 대응표를 보지 않는다 (모델 가림).
시트를 다시 만들어도 검수 값은 이전 대응표로 실행별로 되돌려 옮긴다. 옮길 수 없으면 지우지 않고 멈춘다.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from common.errors import DataValidationError
from common.types import Stage
from evaluation.criteria import CRITERIA
from evaluation.files import key_path, llm_meta_path, llm_sheet_path, read_csv, read_json, write_csv
from evaluation.judge.applies import Applies, normalize
from evaluation.judge.merge import Judgment, is_complete
from evaluation.judge.plan import JudgePlan, Key
from evaluation.judge.sheet import input_context, inputs_differ
from evaluation.record import RunRecord, gold_label
from evaluation.run.conditions import comparisons
from evaluation.settings import JUDGE_SEED, LABELS, REVIEW_DISCORDANT, REVIEW_OTHERS, YES_NO

Index = Mapping[str, Mapping[str, RunRecord]]
"""실행 이름 → {문항: 실행 결과 행}."""

DISCORDANT = "갈린 문항"
"""검수 문항 중 심판 기준으로 파인튜닝 비교(B-1 대 B-2)가 갈린 문항 묶음."""
OTHERS = "나머지"
"""검수 문항 중 나머지 묶음."""


@dataclass(frozen=True)
class Verdict:
    """심판이 한 문항의 답들을 판정한 결과. 라벨로 적는다 (대응표로 실행 이름을 찾는다)."""

    values: Mapping[str, Mapping[str, str]]
    """라벨 → {해당 기준: Y / N}."""
    reasons: Mapping[str, str] = field(default_factory=dict)
    """라벨 → 판정 이유 한 줄."""
    evidence_sentence: str = ""
    """근거 쪽 원문에서 판정 근거가 된 문장."""


@dataclass(frozen=True)
class ReviewStats:
    """판정 출처와 사람-심판 일치율."""

    review_target: int
    """검수 문항 수."""
    review_done: int
    """검수 문항 중 응답한 답의 해당 기준 칸을 모두 사람이 적은 문항 수."""
    reviewed: int
    """사람 값이 하나라도 있는 문항 수 (검수 문항 밖 포함)."""
    judge_only: int
    """판정이 끝난 문항 중 사람 값이 하나도 없는 문항 수."""
    agreement: Mapping[str, Mapping[str, tuple[int, int]]]
    """기준 → {묶음(DISCORDANT · OTHERS): (사람과 심판이 같은 칸 수, 둘 다 적은 칸 수)}. 검수 문항만 집계한다."""
    judged_by: Mapping[str, str]
    """문항 → '<심판 모델>' 또는 '<심판 모델> + 검수' (가림을 푼 판정 파일에 적는다)."""


def _labels(n: int) -> str:
    return LABELS[:n]


def _header(labels: str, *, per_label_input: bool) -> list[str]:
    header = ["qid", "review_target", "question", "reference_answer", "gold"]
    header += [] if per_label_input else ["input_context"]
    header += [f"applies_{c}" for c in CRITERIA]
    for lab in labels:
        header += [f"{lab}_status", *([f"{lab}_input"] if per_label_input else []), f"{lab}_answer"]
        header += [f"judge_{lab}_{c}" for c in CRITERIA]
        header += [f"review_{lab}_{c}" for c in CRITERIA]
        header += [f"{lab}_judge_reason"]
    return [*header, "evidence_sentence", "judge_error", "note"]


def write_llm_sheet(
    stage: Stage,
    plan: JudgePlan,
    index: Index,
    versions: Sequence[str],
    *,
    applies: Applies,
    key: Key,
    old_key: Key,
    verdicts: Mapping[str, Verdict | None],
    errors: Mapping[str, str],
    review_qids: Sequence[str],
) -> None:
    """판정 시트를 (다시) 쓴다. 이미 적은 검수 값과 메모는 이전 대응표로 실행별로 옮긴다.

    Raises:
      DataValidationError: 적힌 검수 값을 옮길 수 없을 때 (대응표가 없거나 qid 가 바뀜).
    """
    reviews, notes = _previous_reviews(stage, plan, old_key)
    per_label = inputs_differ(versions)
    targets = set(review_qids)
    rows = []
    for q in plan.judged_qids:
        by_version = {v: index[v][q] for v in versions}
        ref = by_version[versions[0]]
        verdict = verdicts.get(q)
        row = {
            "qid": q,
            "review_target": "Y" if q in targets else "",
            "question": ref.question,
            "reference_answer": ref.reference_answer,
            "gold": gold_label(ref.gold),
            **{f"applies_{c}": v for c, v in applies[q].items()},
            "evidence_sentence": verdict.evidence_sentence if verdict else "",
            "judge_error": errors.get(q, ""),
            "note": notes.get(q, ""),
        }
        if not per_label:
            row["input_context"] = input_context(by_version.values())
        for lab, v in key[q].items():
            r = by_version[v]
            row[f"{lab}_status"] = r.status
            if per_label:
                row[f"{lab}_input"] = input_context([r])
            row[f"{lab}_answer"] = r.answer or ""
            values = verdict.values.get(lab, {}) if verdict else {}
            row.update({f"judge_{lab}_{c}": values.get(c, "") for c in CRITERIA})
            row.update({f"review_{lab}_{c}": reviews.get((q, v, c), "") for c in CRITERIA})
            row[f"{lab}_judge_reason"] = verdict.reasons.get(lab, "") if verdict else ""
        rows.append(row)
    write_csv(llm_sheet_path(stage), _header(_labels(len(versions)), per_label_input=per_label), rows)


def _previous_reviews(
    stage: Stage, plan: JudgePlan, old_key: Key
) -> tuple[dict[tuple[str, str, str], str], dict[str, str]]:
    """이전 시트의 검수 값 (문항, 실행, 기준) → 값, 메모 문항 → 값."""
    path = llm_sheet_path(stage)
    if not path.exists():
        return {}, {}
    header, rows = read_csv(path)
    labels = [lab for lab in LABELS if f"{lab}_answer" in header]
    reviews: dict[tuple[str, str, str], str] = {}
    notes: dict[str, str] = {}
    for r in rows:
        q = r["qid"]
        written: list[tuple[str, str]] = []
        for lab in labels:
            written += [(lab, c) for c in CRITERIA if (r.get(f"review_{lab}_{c}") or "").strip()]
        if (r.get("note") or "").strip():
            notes[q] = r["note"].strip()
        if not written:
            continue
        mapping = old_key.get(q, {})
        unmapped = [f"review_{lab}_{c}" for lab, c in written if lab not in mapping]
        if q not in plan.assignment or unmapped:
            raise DataValidationError(
                f"{path} qid={q} 의 검수 값 {unmapped or written} 을 옮길 수 없습니다 "
                f"(대응표 {key_path(stage)} 를 되돌리거나, 엑셀이 qid 를 바꿨는지 확인)"
            )
        for lab, c in written:
            reviews[(q, mapping[lab], c)] = normalize(r[f"review_{lab}_{c}"], YES_NO, f"{path.name} qid={q}")
    return reviews, notes


# ---------- 검수 문항 고르기 ----------


def judge_satisfied(verdict: Verdict, label: str, applies: Mapping[str, str]) -> bool | None:
    """심판 값으로 본 문항 충족 (해당 기준이 모두 Y). 해당 기준이 없거나 심판 값이 비었으면 None."""
    applicable = [c for c in CRITERIA if applies[c] == "Y"]
    values = verdict.values.get(label, {})
    if not applicable or any(values.get(c) not in YES_NO for c in applicable):
        return None
    return all(values[c] == "Y" for c in applicable)


def answers_fingerprint(plan: JudgePlan, index: Index, versions: Sequence[str]) -> str:
    """판정 문항의 답 지문. 검수 문항을 고른 뒤 답이 바뀌었는지 볼 때 쓴다."""
    rows: list[list[str]] = []
    for q in plan.judged_qids:
        rows += [[q, v, index[v][q].status, index[v][q].answer or ""] for v in sorted(versions)]
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()[:16]


def discordant_qids(
    plan: JudgePlan,
    versions: Sequence[str],
    key: Key,
    verdicts: Mapping[str, Verdict | None],
    applies: Applies,
) -> list[str]:
    """심판 판정으로 파인튜닝 비교(B-1 대 B-2)의 충족이 갈린 문항 (판정 계획 순서). 비교가 없으면 빈 목록."""
    comp = next((c for c in comparisons(versions) if c.kind == "파인튜닝"), None)
    discordant = []
    for q in plan.judged_qids:
        verdict = verdicts.get(q)
        if comp is None or verdict is None:
            continue
        label_of = {v: lab for lab, v in key[q].items()}
        before = judge_satisfied(verdict, label_of[comp.before], applies[q])
        after = judge_satisfied(verdict, label_of[comp.after], applies[q])
        if before is not None and after is not None and before != after:
            discordant.append(q)
    return discordant


def select_review(
    stage: Stage,
    plan: JudgePlan,
    versions: Sequence[str],
    key: Key,
    verdicts: Mapping[str, Verdict | None],
    applies: Applies,
) -> tuple[list[str], list[str]]:
    """검수 문항을 시드로 고른다. 심판 기준으로 파인튜닝 비교(B-1 대 B-2)가 갈린 문항에서 먼저, 나머지에서 채운다.

    Returns:
      (검수 문항, 그중 갈린 문항). 둘 다 판정 계획 순서. 파인튜닝 비교가 없으면 전체에서 고르고 갈린 문항은 없다.
    """
    discordant = discordant_qids(plan, versions, key, verdicts, applies)
    rng = random.Random(f"{JUDGE_SEED}:{stage}:review")
    picked = rng.sample(discordant, min(REVIEW_DISCORDANT, len(discordant)))
    rest = [q for q in plan.judged_qids if q not in picked]
    picked += rng.sample(rest, min(REVIEW_DISCORDANT + REVIEW_OTHERS - len(picked), len(rest)))
    chosen = set(picked)
    discordant_picked = set(picked) & set(discordant)
    return [q for q in plan.judged_qids if q in chosen], [q for q in plan.judged_qids if q in discordant_picked]


# ---------- 비교표가 읽는 최종 판정 ----------


def llm_judgments(
    stage: Stage,
    plan: JudgePlan,
    key: Key,
    applies: Applies,
    ok_versions: Mapping[str, Sequence[str]],
) -> tuple[dict[str, Judgment | None], ReviewStats]:
    """판정 시트를 읽어 문항별 최종 판정(사람 값 우선, 없으면 심판 값)과 판정 출처 · 일치율을 돌려준다.

    응답한 답의 해당 기준이 하나라도 비어 있으면(심판 실패 · 사람도 안 적음) 그 문항은 None (판정 미완료).

    Raises:
      FileNotFoundError: 판정 시트가 없을 때.
      DataValidationError: 쓸 수 없는 값이 있거나, 해당 없음(N) 기준에 값이 있거나, 판정 계획에 없는 qid 가 있거나,
        대응표에 시트의 문항이 없을 때.
    """
    path = llm_sheet_path(stage)
    if not path.exists():
        raise FileNotFoundError(f"{path} 가 없습니다. python -m evaluation.judge.llm --stage {stage} 를 실행하세요")
    rows = {}
    for r in read_csv(path)[1]:
        if r["qid"] not in plan.assignment:
            raise DataValidationError(f"{path} qid={r['qid']} 는 판정 계획에 없습니다 (엑셀이 qid 를 바꿨는지 확인)")
        rows[r["qid"]] = r
    if unmapped := [q for q in plan.judged_qids if q in rows and q not in key]:
        raise DataValidationError(
            f"대응표 {key_path(stage)} 에 판정 시트의 문항 {unmapped[:5]} 이 없습니다 "
            f"(시트와 함께 옮기거나 python -m evaluation.judge.llm --stage {stage} 를 다시 실행)"
        )
    meta = read_json(llm_meta_path(stage))
    discordant = set(meta.get("review_discordant") or [])
    model = meta.get("judge", {}).get("model") or "심판"
    final: dict[str, Judgment | None] = {}
    judged_by: dict[str, str] = {}
    agree = {c: {DISCORDANT: [0, 0], OTHERS: [0, 0]} for c in CRITERIA}
    targets = done = reviewed = judge_only = 0
    for q in plan.judged_qids:
        row = rows.get(q)
        if row is None:
            final[q] = None
            continue
        target = row.get("review_target") == "Y"
        counts = (
            {c: groups[DISCORDANT if q in discordant else OTHERS] for c, groups in agree.items()} if target else None
        )
        jd, human = _row_judgment(row, key[q], applies[q], f"{path.name} qid={q}", counts)
        final[q] = jd if is_complete(jd, ok_versions[q]) else None
        targets += target
        written = sum(human.values())
        needed = sum(applies[q][c] == "Y" for c in CRITERIA) * len(ok_versions[q])
        if target and needed and written >= needed:
            done += 1
        reviewed += written > 0
        judge_only += final[q] is not None and written == 0
        judged_by[q] = f"{model} + 검수" if written else model
    stats = ReviewStats(
        review_target=targets,
        review_done=done,
        reviewed=reviewed,
        judge_only=judge_only,
        agreement={c: {g: (a, n) for g, (a, n) in groups.items()} for c, groups in agree.items()},
        judged_by=judged_by,
    )
    return final, stats


def _row_judgment(
    row: Mapping[str, str],
    labels: Mapping[str, str],
    applies: Mapping[str, str],
    where: str,
    agree: dict[str, list[int]] | None,
) -> tuple[Judgment, dict[str, int]]:
    """시트 한 행 → 판정. agree 를 주면(검수 문항) 기준별 (일치, 비교) 칸 수를 더한다.

    Returns:
      (판정, 실행 → 사람이 적은 해당 기준 칸 수)
    """
    answers: dict[str, dict[str, str]] = {}
    human: dict[str, int] = {}
    for lab, v in labels.items():
        ans = {"no_evidence": ""}  # 심판은 근거 없음 행동을 적지 않는다 (최종 평가 직접 대조에서 사람이 적는다)
        human[v] = 0
        for c in CRITERIA:
            judged = normalize(row.get(f"judge_{lab}_{c}"), YES_NO, f"{where} judge_{lab}_{c}")
            reviewed = normalize(row.get(f"review_{lab}_{c}"), YES_NO, f"{where} review_{lab}_{c}")
            if applies[c] == "N":
                if reviewed:
                    raise DataValidationError(
                        f"{where}: 해당 기준 시트에서 해당 없음(N)인 기준 {c} 에 검수 값이 있습니다"
                    )
                ans[c] = ""
                continue
            if agree is not None and reviewed and judged:
                agree[c][0] += reviewed == judged
                agree[c][1] += 1
            human[v] += bool(reviewed)
            ans[c] = reviewed or judged
        answers[v] = ans
    judgment = Judgment(
        applies=dict(applies),
        answers=answers,
        evidence_sentence=(row.get("evidence_sentence") or "").strip(),
        note=(row.get("note") or "").strip(),
    )
    return judgment, human
