"""판정자 시트: 모델명을 가리고 답변 순서를 섞은 판정자별 시트(judge_{stage}_j1.csv ...)를 쓴다.

eval-sheet 는 두 번 실행한다. 처음에는 해당 기준 시트만 만들고(judge/applies.py), 해당 기준이 다 채워진 뒤에
판정자 시트를 만든다. 판정자 시트의 applies 칸은 해당 기준 시트 값을 보여 주기만 한다 (고쳐도 집계에 쓰지 않는다).

시트를 다시 만들어도(예: STEP 1 base → STEP 4 sft 추가) 사람이 적은 판정은 이전 대응표로 실행별로 되돌려
새 시트의 같은 실행 칸에 옮긴다. 옮길 수 없으면 지우지 않고 멈춘다.

입력 조건이 다른 실행(A 와 B)을 함께 판정하면 답마다 받은 지문이 다르다. c4 는 그 답이 받은 지문과 대조하므로
이때는 input_context 한 칸 대신 라벨마다 <라벨>_input 칸을 둔다. 입력이 다른 답은 라벨을 섞어도 구별되므로,
모델 가림은 같은 입력을 받은 실행끼리(B-1 · B-2)만 지켜진다.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from common.errors import DataValidationError
from common.types import Stage
from evaluation.criteria import CRITERIA
from evaluation.files import applies_path, key_path, read_csv, sheet_path, split_run, write_csv
from evaluation.judge.applies import load_applies, lock_applies, write_applies_sheet
from evaluation.judge.plan import JudgePlan, ensure_plan, label_versions, load_key, write_key
from evaluation.record import RunRecord, gold_label
from evaluation.run.checks import coverage_record, gold_coverage
from evaluation.run.conditions import check_same_conditions
from evaluation.run.runner import by_qid, judged_versions, load_runs
from evaluation.settings import (
    ANSWER_FIELDS,
    APPLIES_FIELDS,
    FINAL_JUDGED_COUNT,
    ITEM_FIELDS,
    LABELS,
    MISSING,
    OVERLAP_COUNT,
)

logger = logging.getLogger(__name__)

_FIXED_COLUMNS = ("qid", "question", "reference_answer", "gold", "gold_in_input", "input_context")
"""판정자가 읽기만 하는 칸."""


@dataclass(frozen=True)
class CarriedJudgment:
    """이전 시트에 적힌 판정을 버전 기준으로 되돌린 것 (새 시트에 옮길 값)."""

    item: Mapping[str, str] = field(default_factory=dict)
    """ITEM_FIELDS 칸 → 값."""
    versions: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    """실행 이름 → {ANSWER_FIELDS 칸: 값}."""


def make_sheets(
    stage: Stage, *, overlap_count: int = OVERLAP_COUNT, final_judged_count: int = FINAL_JUDGED_COUNT
) -> JudgePlan:
    """판정 계획 · 해당 기준 시트 · 대응표 · 판정자별 시트를 만든다.

    해당 기준 시트가 없으면 그것만 만들고 끝낸다 (모델 답을 보기 전에 채운다). 해당 기준이 다 채워져 있으면
    판정자 시트를 만든다. 이미 있으면 계획은 그대로 두고 사람이 적은 판정을 옮긴다.

    Args:
      stage: dev 또는 final.
      overlap_count: 판정 계획을 처음 만들 때 두 판정자가 함께 판정할 문항 수.
      final_judged_count: 판정 계획을 처음 만들 때 final 에서 직접 판정할 문항 수.

    Raises:
      DataValidationError: 버전 간 입력이나 실행 환경이 다르거나, 판정 계획을 만든 뒤 평가 문항이 바뀌었거나, 해당 기준을 다 채우지 않았거나,
        판정자 시트를 만든 뒤 해당 기준이 바뀌었거나, 옮길 수 없는 판정이 있을 때.
    """
    runs = load_runs(stage)
    check_same_conditions(stage, runs)  # 입력 · 실행 환경이 다른 버전을 판정하면 그 판정은 비교에 쓸 수 없다
    versions = judged_versions(runs)
    if len(versions) > len(LABELS):
        raise DataValidationError(f"판정할 실행이 {len(versions)}개입니다 ({versions}). 최대 {len(LABELS)}개")
    qids = [r.qid for r in runs[versions[0]]]
    plan = ensure_plan(stage, qids, overlap_count=overlap_count, final_judged_count=final_judged_count)
    index = by_qid(runs, versions)
    # 1단계: 해당 기준 시트. 판정자가 모델 답을 보기 전에 문항마다 해당 기준을 정한다
    loaded = load_applies(stage, plan)
    if loaded is None:
        write_applies_sheet(stage, plan, index[versions[0]])
        logger.info(
            "해당 기준 시트 %s 를 만들었습니다. applies 칸을 채운 뒤 eval-sheet 를 다시 실행하세요", applies_path(stage)
        )
        return plan
    applies, missing = loaded
    if missing:
        raise DataValidationError(
            f"{applies_path(stage)} 에 해당 기준을 다 채우지 않은 문항이 {len(missing)}개 있습니다 (예: {missing[:3]}). "
            f"모든 applies 칸에 Y 나 N 을 적은 뒤 eval-sheet 를 다시 실행하세요"
        )
    lock_applies(stage, applies)  # 판정자 시트를 만드는 순간의 해당 기준을 잠근다 (답을 본 뒤 바꾸지 않게)
    # 2단계: 판정자 시트
    _write_judge_sheets(stage, plan, index, versions, applies)
    return plan


def _write_judge_sheets(
    stage: Stage,
    plan: JudgePlan,
    index: Mapping[str, Mapping[str, RunRecord]],
    versions: Sequence[str],
    applies: Mapping[str, Mapping[str, str]],
) -> None:
    """대응표와 판정자별 시트를 (다시) 쓴다. 이전 시트에 적힌 판정은 버전 기준으로 옮긴다."""
    previous = _previous_judgments(stage, plan)  # 반드시 write_key 보다 먼저 (이전 대응표로 읽는다)
    # 실행이 늘면(base → base + sft) 라벨이 다시 섞인다. 이전 판정은 위에서 실행 기준으로 되돌려 두었다
    key = {q: label_versions(stage, q, versions) for q in plan.judged_qids}
    write_key(stage, key)

    per_label = inputs_differ(versions)
    header = _sheet_header(stage, LABELS[: len(versions)], per_label_input=per_label)
    for j in range(len(plan.judges)):
        rows = []
        for q in plan.judged_qids:
            if j in plan.assignment[q]:
                by_version = {v: index[v][q] for v in versions}
                carried = previous.get((j, q), CarriedJudgment())
                rows.append(_sheet_row(stage, q, by_version, key[q], applies[q], carried, per_label_input=per_label))
        write_csv(sheet_path(stage, j), header, rows)
    logger.info(
        "판정 시트: %s 판정자 %s, 판정 문항 %d (겹침 %d), 옮긴 판정 %d건. 대응표 %s 는 판정이 끝날 때까지 판정자에게 주지 않습니다",
        stage,
        ", ".join(plan.judges),
        len(plan.judged_qids),
        len(plan.overlap_qids),
        len(previous),
        key_path(stage),
    )


# ---------- 시트 한 장 만들기 ----------


def inputs_differ(versions: Sequence[str]) -> bool:
    """판정할 실행에 입력 조건이 둘 이상 섞였는가 (그러면 답마다 받은 지문을 따로 보여 준다)."""
    return len({split_run(v)[1] for v in versions}) > 1


def _sheet_header(stage: Stage, labels: str, *, per_label_input: bool) -> list[str]:
    header = [*_FIXED_COLUMNS[:4], *(["gold_in_input"] if stage == "final" else [])]
    header += [] if per_label_input else ["input_context"]
    header += [f"applies_{c}" for c in CRITERIA]
    for lab in labels:
        header += [f"{lab}_status", *([f"{lab}_input"] if per_label_input else []), f"{lab}_answer"]
        header += [f"{lab}_{f}" for f in ANSWER_FIELDS]
    return [*header, "evidence_sentence", "note"]


def _sheet_row(
    stage: Stage,
    qid: str,
    by_version: Mapping[str, RunRecord],
    labels: Mapping[str, str],
    applies: Mapping[str, str],
    prev: CarriedJudgment,
    *,
    per_label_input: bool,
) -> dict[str, str]:
    """판정자 시트 한 행. labels 는 라벨 → 실행 이름, applies 는 해당 기준 시트의 그 문항 값 (보여 주기만 한다)."""
    ref = next(iter(by_version.values()))
    row = {
        "qid": qid,
        "question": ref.question,
        "reference_answer": ref.reference_answer,
        "gold": gold_label(ref.gold),
        **{f"applies_{c}": v for c, v in applies.items()},
        **{f: prev.item.get(f, "") for f in ITEM_FIELDS},
    }
    if not per_label_input:
        row["input_context"] = input_context(by_version.values())
    if stage == "final":
        row["gold_in_input"] = gold_coverage(coverage_record(by_version)) or MISSING
    for lab, v in labels.items():
        r = by_version[v]
        row[f"{lab}_status"] = r.status
        if per_label_input:
            row[f"{lab}_input"] = input_context([r])
        row[f"{lab}_answer"] = r.answer or ""
        row.update({f"{lab}_{f}": prev.versions.get(v, {}).get(f, "") for f in ANSWER_FIELDS})
    return row


def input_context(records: Iterable[RunRecord]) -> str:
    """응답한 첫 실행의 실제 모델 입력 user 부분 (지문 + 질문). 응답한 실행이 없으면 빈칸."""
    for r in records:
        if r.ok:
            return next((m.content for m in r.messages or () if m.role == "user"), "")
    return ""


# ---------- 이전 판정 옮기기 ----------


def _human_columns(labels: Sequence[str]) -> list[str]:
    columns = list(ITEM_FIELDS)
    for lab in labels:
        columns += [f"{lab}_{f}" for f in ANSWER_FIELDS]
    return columns


def _previous_judgments(stage: Stage, plan: JudgePlan) -> dict[tuple[int, str], CarriedJudgment]:
    """이전 시트에 적힌 판정을 (판정자, 문항) → 버전 기준 판정으로 되돌린다.

    Raises:
      DataValidationError: 적힌 값을 새 시트에 옮길 수 없을 때 (기준 이름 변경, 대응표 없음, qid 변경).
    """
    # 새 대응표를 쓰기 전에 불러야 한다. 이전 시트의 A · B 는 이전 대응표 기준이다
    old_key = load_key(stage)
    out: dict[tuple[int, str], CarriedJudgment] = {}
    for j in range(len(plan.judges)):
        path = sheet_path(stage, j)
        if not path.exists():
            continue
        header, rows = read_csv(path)
        # 라벨은 정해진 목록(A, B …)에서 찾는다. 칸 이름 끝('_answer')으로 추측하면 reference_answer 나
        # 이름이 _answer 로 끝나는 판정 기준 칸까지 라벨로 잡는다
        labels = [lab for lab in LABELS if f"{lab}_answer" in header]
        for r in rows:
            mapping = old_key.get(r["qid"], {})
            _check_carry(path, stage, plan, r, labels, mapping)
            versions = {}
            for lab in labels:
                if lab in mapping:
                    versions[mapping[lab]] = {f: r.get(f"{lab}_{f}", "") for f in ANSWER_FIELDS}
            out[(j, r["qid"])] = CarriedJudgment(item={f: r.get(f, "") for f in ITEM_FIELDS}, versions=versions)
    return out


def _check_carry(
    path: Path,
    stage: Stage,
    plan: JudgePlan,
    row: Mapping[str, str],
    header_labels: Sequence[str],
    mapping: Mapping[str, str],
) -> None:
    """이 행의 판정을 새 시트에 빠짐없이 옮길 수 있는지 확인한다."""
    # 1) 새 시트에 없는 칸에 값이 있으면 (판정 기준 이름을 바꾼 경우) 옮길 곳이 없다
    model_columns = set()  # 시트를 만들 때 채우는 칸 (판정자가 적는 칸이 아니다)
    for lab in header_labels:
        model_columns |= {f"{lab}_answer", f"{lab}_status", f"{lab}_input"}
    known = set(_human_columns(header_labels)) | set(_FIXED_COLUMNS) | set(APPLIES_FIELDS) | model_columns
    lost = [c for c, v in row.items() if c not in known and (v or "").strip()]
    if lost:
        raise DataValidationError(
            f"{path} qid={row['qid']} 의 {lost} 칸에 적힌 판정이 새 시트에 들어갈 자리가 없습니다 "
            f"(판정 기준 이름을 바꿨는지 확인)"
        )
    # 2) A · B 칸 판정은 대응표로 모델을 알아야 옮길 수 있다. 대응표가 없거나 qid 가 바뀌었으면 조용히 버리지 않고 멈춘다
    written = [c for c in _human_columns(header_labels) if (row.get(c) or "").strip()]
    unmapped = [c for c in written if c.split("_", 1)[0] in header_labels and c.split("_", 1)[0] not in mapping]
    if written and (row["qid"] not in plan.assignment or unmapped):
        reason = f"대응표 {key_path(stage)} 에 이 문항 · 라벨이 없음" if unmapped else "판정 계획에 없는 qid"
        raise DataValidationError(
            f"{path} qid={row['qid']} 의 판정 {unmapped or written} 을 옮길 수 없습니다 ({reason}). "
            f"대응표를 되돌리거나, 엑셀이 qid 를 바꿨는지(앞자리 0) 확인하세요"
        )
