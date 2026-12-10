"""해당 기준 시트: 문항마다 어떤 판정 기준이 해당하는지를 **모델 답을 보기 전에** 정한다.

순서 (eval-sheet 를 두 번 실행한다)
1. 처음 eval-sheet: 해당 기준 시트(judge_{stage}_applies.csv)만 만든다. 질문 · 참고 답변 · 근거 페이지만 있고 모델 답은 없다
2. 판정자가 applies_<기준> 칸을 Y/N 으로 채운다 (문항마다 한 번, 판정자 전원이 같은 값을 쓴다)
3. 다시 eval-sheet: 해당 기준이 다 채워졌으면 판정자 시트를 만들고, 그때의 해당 기준을 지문(해시)으로 잠가 둔다

해당 여부는 질문과 원문만으로 정할 수 있다. 답을 본 뒤 "이 기준은 해당 없음"으로 바꾸면 판정이 기울 수 있어서 먼저 정해 둔다.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping, Sequence

from common.errors import DataValidationError
from common.types import Stage
from evaluation.criteria import CRITERIA
from evaluation.files import applies_lock_path, applies_path, now, read_csv, read_json, write_csv, write_json
from evaluation.judge.plan import JudgePlan
from evaluation.record import RunRecord, gold_label
from evaluation.settings import APPLIES_FIELDS, YES_NO

logger = logging.getLogger(__name__)

Applies = Mapping[str, Mapping[str, str]]
"""문항 → {기준: Y / N}."""


def normalize(value: str | None, allowed: Sequence[str], where: str) -> str:
    """판정 칸 값을 검사해 정리한다. Y / N 은 대소문자를 가리지 않는다. 빈칸은 빈 문자열.

    Raises:
      DataValidationError: allowed 에 없는 값일 때.
    """
    v = (value or "").strip()
    if not v:
        return ""
    if tuple(allowed) == YES_NO:
        v = v.upper()
    if v not in allowed:
        raise DataValidationError(
            f"{where}: {value!r} 는 쓸 수 없는 값입니다 (가능한 값: {', '.join(allowed)}, 또는 빈칸)"
        )
    return v


def write_applies_sheet(
    stage: Stage, plan: JudgePlan, records_by_qid: Mapping[str, RunRecord], values: Applies | None = None
) -> None:
    """해당 기준 시트를 만든다. 판정할 문항마다 한 행, 모델 답은 넣지 않는다. values 를 주면 그 값을 채워 쓴다 (LLM 심판)."""
    header = ["qid", "question", "reference_answer", "gold", *APPLIES_FIELDS]
    rows = []
    for q in plan.judged_qids:
        r = records_by_qid[q]
        row = {"qid": q, "question": r.question, "reference_answer": r.reference_answer, "gold": gold_label(r.gold)}
        row.update({f"applies_{c}": v for c, v in (values or {}).get(q, {}).items()})
        rows.append(row)
    write_csv(applies_path(stage), header, rows)


def load_applies(stage: Stage, plan: JudgePlan) -> tuple[dict[str, dict[str, str]], list[str]] | None:
    """해당 기준 시트를 읽는다. 시트가 없으면 None.

    Returns:
      (문항 → {기준: Y/N}, 아직 다 채우지 않은 문항 목록)

    Raises:
      DataValidationError: 쓸 수 없는 값이 있거나, 판정 계획에 없는 문항이 있을 때.
    """
    path = applies_path(stage)
    if not path.exists():
        return None
    applies: dict[str, dict[str, str]] = {}
    for r in read_csv(path)[1]:
        q = r["qid"]
        if q not in plan.assignment:
            raise DataValidationError(f"{path} qid={q} 는 판정 계획에 없습니다 (엑셀이 qid 를 바꿨는지 확인)")
        applies[q] = {c: normalize(r.get(f"applies_{c}"), YES_NO, f"{path.name} qid={q} applies_{c}") for c in CRITERIA}
    missing = [q for q in plan.judged_qids if q not in applies or any(v not in YES_NO for v in applies[q].values())]
    return applies, missing


def _sha(applies: Applies) -> str:
    return hashlib.sha256(json.dumps(applies, sort_keys=True).encode()).hexdigest()


def lock_applies(stage: Stage, applies: Applies) -> None:
    """판정자 시트를 처음 만들 때 해당 기준을 잠근다. 이미 잠겨 있으면 같은지 확인한다.

    Raises:
      DataValidationError: 판정자 시트를 만든 뒤 해당 기준이 바뀌었을 때.
    """
    lock = read_json(applies_lock_path(stage))
    if not lock:
        write_json(applies_lock_path(stage), {"sha256": _sha(applies), "locked_at": now()})
        return
    check_applies_lock(stage, applies)


def check_applies_lock(stage: Stage, applies: Applies) -> None:
    """잠근 뒤 해당 기준이 바뀌지 않았는지 확인한다. 잠그기 전이면 아무것도 하지 않는다.

    Raises:
      DataValidationError: 잠근 뒤 해당 기준이 바뀌었을 때.
    """
    lock = read_json(applies_lock_path(stage))
    if lock and lock["sha256"] != _sha(applies):
        raise DataValidationError(
            f"{applies_path(stage)} 의 해당 기준이 판정자 시트를 만든 뒤({lock['locked_at']}) 바뀌었습니다. "
            f"답을 본 뒤에는 해당 기준을 바꾸지 않습니다. 의도한 수정이면 두 판정자가 합의한 뒤 "
            f"{applies_lock_path(stage).name} 을 지우고 eval-sheet 를 다시 실행하세요"
        )
