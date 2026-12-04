"""판정 읽기와 합치기: 판정자 시트를 대응표로 풀어 버전별 판정으로 바꾸고, 겹쳐 판정한 문항을 하나로 합친다.

해당 기준(applies)은 판정자 시트가 아니라 해당 기준 시트(judge/applies.py)에서 읽는다. 판정자 시트의 applies 칸을
고쳐도 쓰지 않고 경고만 남긴다. 그래서 겹쳐 판정은 답 판정 칸만 비교한다.

합의 파일(judge_{stage}_consensus.csv): 겹쳐 판정이 다른 칸. 두 판정자가 원문을 보고 final 칸에 합의값을 적는다.
칸 이름은 라벨(A_c1)로 적어 모델명을 가리고, key 칸(대응 서명)으로 라벨이 바뀐 뒤의 예전 합의를 걸러낸다.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from common.errors import DataValidationError
from common.types import Stage
from evaluation.criteria import CRITERIA
from evaluation.files import consensus_path, read_csv, sheet_path, write_csv
from evaluation.judge.applies import Applies, normalize
from evaluation.judge.plan import JudgePlan, Key, key_signature
from evaluation.settings import ANSWER_FIELDS, NO_EVIDENCE_CHOICES, YES_NO

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Judgment:
    """한 문항에 대한 한 판정자(또는 합의)의 판정. 라벨이 아니라 버전으로 적는다."""

    applies: Mapping[str, str]
    """기준 → Y / N (그 문항에 해당하는 기준인지). 해당 기준 시트에서 온다."""
    answers: Mapping[str, Mapping[str, str]]
    """버전 → {ANSWER_FIELDS 칸: 값} (기준별 Y / N / 빈칸, no_evidence)."""
    evidence_sentence: str
    note: str


@dataclass(frozen=True)
class OverlapStats:
    """겹쳐 판정 기록."""

    compared: int
    """두 판정자가 모두 판정을 끝낸 문항 수."""
    agreed: int
    """그중 모든 칸이 같은 문항 수."""
    conflict_fields: int
    """다르게 적은 칸 수 (합의 전)."""
    pending_consensus: int
    """다른 칸이 있는데 합의값이 아직 없는 문항 수."""


def _allowed(field_name: str) -> Sequence[str]:
    return NO_EVIDENCE_CHOICES if field_name.endswith("_no_evidence") else YES_NO


def _row_judgment(
    row: Mapping[str, str], labels: Mapping[str, str], applies: Mapping[str, str], where: str
) -> tuple[Judgment, bool]:
    """시트 한 행 → 판정. labels 는 그 문항의 라벨 → 버전, applies 는 해당 기준 시트의 값.

    Returns:
      (판정, 판정자 시트의 applies 칸이 해당 기준 시트와 달랐는지)
    """
    sheet_applies = {c: normalize(row.get(f"applies_{c}"), YES_NO, f"{where} applies_{c}") for c in CRITERIA}
    edited = any(sheet_applies[c] and sheet_applies[c] != applies[c] for c in CRITERIA)
    answers = {}
    for lab, v in labels.items():
        ans = {c: normalize(row.get(f"{lab}_{c}"), YES_NO, f"{where} {lab}_{c}") for c in CRITERIA}
        ans["no_evidence"] = normalize(row.get(f"{lab}_no_evidence"), NO_EVIDENCE_CHOICES, f"{where} {lab}_no_evidence")
        wrong = [c for c in CRITERIA if applies[c] == "N" and ans[c]]
        if wrong:
            raise DataValidationError(
                f"{where}: 해당 기준 시트에서 해당 없음(N)인 기준 {wrong} 에 {lab} 판정이 적혀 있습니다"
            )
        answers[v] = ans
    judgment = Judgment(
        applies=dict(applies),
        answers=answers,
        evidence_sentence=(row.get("evidence_sentence") or "").strip(),
        note=(row.get("note") or "").strip(),
    )
    return judgment, edited


def _read_judgments(stage: Stage, plan: JudgePlan, key: Key, applies: Applies) -> dict[str, dict[int, Judgment]]:
    """판정자 시트를 읽어 문항 → {판정자 번호: 판정} 으로 돌려준다.

    Raises:
      FileNotFoundError: 판정자 시트가 없을 때.
      DataValidationError: 대응표에 없는 qid 이거나 쓸 수 없는 값이 있을 때.
    """
    out: dict[str, dict[int, Judgment]] = {}
    for j in range(len(plan.judges)):
        path = sheet_path(stage, j)
        if not path.exists():
            raise FileNotFoundError(f"{path} 가 없습니다. eval-sheet 를 다시 실행하세요")
        edited = []
        for r in read_csv(path)[1]:
            q = r["qid"]
            if q not in key:
                raise DataValidationError(f"{path} qid={q} 가 대응표에 없습니다 (엑셀이 qid 를 바꿨는지 확인)")
            out.setdefault(q, {})[j], changed = _row_judgment(r, key[q], applies[q], f"{path.name} qid={q}")
            if changed:
                edited.append(q)
        if edited:
            logger.warning("%s 에서 applies 칸을 바꾼 문항 %s 는 해당 기준 시트 값으로 집계합니다", path, edited)
    return out


def is_complete(judgment: Judgment, ok_versions: Sequence[str]) -> bool:
    """응답에 성공한 버전마다, 그 문항에 해당하는 기준을 모두 Y/N 으로 적었는가."""
    if any(v not in YES_NO for v in judgment.applies.values()):
        return False
    applicable = [c for c in CRITERIA if judgment.applies[c] == "Y"]
    # 호출에 실패한 버전은 판정할 답이 없으므로 빈칸이어도 된다
    return all(_answered(judgment, v, applicable) for v in ok_versions)


def _answered(judgment: Judgment, version: str, criteria: Sequence[str]) -> bool:
    return all(judgment.answers[version][c] in YES_NO for c in criteria)


def _fields(judgment: Judgment, labels: Mapping[str, str]) -> dict[str, str]:
    """겹쳐 판정 비교용 칸 → 값 (라벨 이름으로 적어 합의 파일에서도 모델명을 가린다)."""
    out: dict[str, str] = {}  # 해당 기준은 두 판정자가 같은 값(해당 기준 시트)을 쓰므로 비교하지 않는다
    for lab, v in labels.items():
        out.update({f"{lab}_{f}": judgment.answers[v][f] for f in ANSWER_FIELDS})
    return out


def _with_fields(judgment: Judgment, fields: Mapping[str, str], labels: Mapping[str, str]) -> Judgment:
    """fields(라벨 이름 칸 → 값, 예: A_c1)를 덮어쓴 새 판정."""
    answers = {v: dict(a) for v, a in judgment.answers.items()}
    for name, value in fields.items():
        lab, f = name.split("_", 1)
        answers[labels[lab]][f] = value
    return replace(judgment, answers=answers)


def _read_consensus(stage: Stage, key: Key) -> dict[tuple[str, str], str]:
    """합의값 (qid, 칸) → 값. 값은 시트와 같은 규칙으로 검사하고, 지금 대응표와 다른 대응으로 적은 합의는 버린다.

    Raises:
      DataValidationError: final 칸에 쓸 수 없는 값이 있을 때.
    """
    path = consensus_path(stage)
    if not path.exists():
        return {}
    out: dict[tuple[str, str], str] = {}
    stale = 0
    for r in read_csv(path)[1]:
        q, name = r["qid"], r["field"]
        if name.startswith("applies_"):  # 해당 기준은 이제 합의 대상이 아니다 (해당 기준 시트에서 정한다)
            continue
        # 합의 칸 이름은 라벨(A_c1)이다. 시트를 다시 만들어 A 가 다른 모델이 됐다면 그 합의는 다른 모델 것이라 쓰지 않는다
        if q not in key or r.get("key") != key_signature(key[q]):
            stale += bool((r.get("final") or "").strip())
            continue
        out[(q, name)] = normalize(r.get("final"), _allowed(name), f"{path.name} qid={q} {name}")
    if stale:
        logger.warning(
            "%s: 판정 시트를 다시 만들어 라벨이 바뀐 합의 %d칸은 쓰지 않습니다. 다시 합의하세요", path, stale
        )
    return out


def _write_conflicts(stage: Stage, plan: JudgePlan, rows: Sequence[Mapping[str, str]]) -> None:
    write_csv(consensus_path(stage), ["qid", "key", "field", *plan.judges, "final"], rows)


def _merge_pair(
    qid: str,
    first: Judgment,
    second: Judgment,
    labels: Mapping[str, str],
    consensus: Mapping[tuple[str, str], str],
    judges: Sequence[str],
) -> tuple[Judgment | None, list[dict[str, str]]]:
    """겹쳐 판정한 두 판정을 합친다.

    Returns:
      (합친 판정, 다른 칸 행 목록). 다른 칸이 없으면 첫 판정, 다른 칸이 모두 합의됐으면 합의값을 덮어쓴 판정,
      합의가 하나라도 비어 있으면 None (합의 대기).
    """
    f1, f2 = _fields(first, labels), _fields(second, labels)
    diff = [name for name in f1 if f1[name] != f2[name]]
    if not diff:
        return first, []
    # 다른 칸마다 합의 파일의 final 값을 찾는다. 하나라도 비어 있으면 그 문항은 합의 대기로 둔다
    decided = {name: consensus.get((qid, name), "") for name in diff}
    signature = key_signature(labels)
    rows = [
        {"qid": qid, "key": signature, "field": name, judges[0]: f1[name], judges[1]: f2[name], "final": decided[name]}
        for name in diff
    ]
    if not all(decided.values()):
        return None, rows
    # 합의가 끝났으면 첫 판정에 합의값을 덮어쓰고 두 사람의 메모를 잇는다
    note = " / ".join(x for x in (first.note, second.note) if x)
    return replace(_with_fields(first, decided, labels), note=note), rows


def merge_judgments(
    stage: Stage, plan: JudgePlan, key: Key, applies: Applies, ok_versions: Mapping[str, Sequence[str]]
) -> tuple[dict[str, Judgment | None], OverlapStats]:
    """문항별 최종 판정과 겹쳐 판정 기록.

    한 사람만 판정한 문항은 그 판정, 겹쳐 판정한 문항은 두 판정이 같으면 그대로, 다르면 합의 파일의 final 값을 쓴다.
    판정이 덜 됐거나 합의가 아직 없으면 None. 다른 칸이 있으면 합의 파일을 (다시) 쓴다.

    Args:
      stage: dev 또는 final.
      plan: 판정 계획.
      key: 대응표.
      applies: 해당 기준 (문항 → {기준: Y/N}).
      ok_versions: 문항 → 응답에 성공한 버전.

    Returns:
      (문항 → 최종 판정 또는 None, 겹쳐 판정 기록)
    """
    judgments = _read_judgments(stage, plan, key, applies)
    consensus = _read_consensus(stage, key)
    final: dict[str, Judgment | None] = {}
    compared = agreed = conflict_fields = pending = 0
    conflict_rows: list[dict[str, str]] = []
    for q in plan.judged_qids:
        by_judge = judgments.get(q, {})
        complete = [j for j, jd in by_judge.items() if is_complete(jd, ok_versions[q])]
        if q not in plan.overlap_qids:  # 한 사람만 판정하는 문항: 다 적었으면 그 판정을 쓴다
            final[q] = by_judge[complete[0]] if complete else None
            continue
        if len(complete) < len(plan.judges):  # 겹쳐 판정 문항인데 한 사람이라도 덜 적었으면 아직 비교하지 않는다
            final[q] = None
            continue
        first, second = (by_judge[j] for j in complete[:2])
        final[q], rows = _merge_pair(q, first, second, key[q], consensus, plan.judges)
        compared += 1
        conflict_fields += len(rows)
        conflict_rows += rows
        if not rows:
            agreed += 1
        elif final[q] is None:
            pending += 1
    if conflict_rows:
        _write_conflicts(stage, plan, conflict_rows)
    return final, OverlapStats(
        compared=compared, agreed=agreed, conflict_fields=conflict_fields, pending_consensus=pending
    )
