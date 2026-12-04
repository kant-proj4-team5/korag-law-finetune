"""판정 계획과 대응표.

- 판정 계획(judge_{stage}_plan.json): 직접 판정할 문항, 겹쳐 판정할 문항, 판정자 배정, 시드. 판정자도 본다.
  한 번 만든 뒤에는 평가 문항이 같으면 그대로 쓰고, 바뀌었으면 멈춘다 (답을 본 뒤 목록을 바꾸지 않는다)
- 대응표(judge_{stage}_key.csv): 문항별로 A · B 가 어느 모델인지. 판정이 끝날 때까지 판정자가 보지 않는다
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from common.errors import DataValidationError
from common.types import Stage
from evaluation.files import key_path, plan_path, read_csv, read_json, write_csv, write_json
from evaluation.settings import JUDGE_SEED, JUDGES, LABELS

Key = Mapping[str, Mapping[str, str]]
"""대응표: 문항 → {라벨: 버전}."""


@dataclass(frozen=True)
class JudgePlan:
    """누가 어떤 문항을 판정하는지."""

    stage: Stage
    seed: int
    judges: tuple[str, ...]
    qids: tuple[str, ...]
    """평가 문항 전체 (실행 순서)."""
    judged_qids: tuple[str, ...]
    """직접 판정할 문항 (실행 순서). dev 는 전체, final 은 시드로 뽑은 문항."""
    overlap_qids: tuple[str, ...]
    """두 판정자가 함께 판정할 문항."""
    assignment: Mapping[str, tuple[int, ...]]
    """문항 → 판정자 번호 (0부터)."""

    def to_json(self) -> dict[str, object]:
        """판정 계획 파일에 쓰는 형식. 판정자는 번호 대신 이름으로 적는다."""
        return {
            "stage": self.stage,
            "seed": self.seed,
            "judges": list(self.judges),
            "qids": list(self.qids),
            "judged_qids": list(self.judged_qids),
            "overlap_qids": list(self.overlap_qids),
            "assignment": {q: [self.judges[j] for j in js] for q, js in self.assignment.items()},
        }

    @classmethod
    def from_json(cls, obj: Mapping[str, object]) -> JudgePlan:
        """판정 계획 파일에서 읽는다."""
        judges = tuple(obj["judges"])
        assignment = {q: tuple(judges.index(n) for n in names) for q, names in obj["assignment"].items()}
        return cls(
            stage=obj["stage"],
            seed=obj["seed"],
            judges=judges,
            qids=tuple(obj["qids"]),
            judged_qids=tuple(obj["judged_qids"]),
            overlap_qids=tuple(obj["overlap_qids"]),
            assignment=assignment,
        )


def make_plan(stage: Stage, qids: Sequence[str], *, overlap_count: int, final_judged_count: int) -> JudgePlan:
    """시드로 판정할 문항과 겹쳐 판정할 문항을 정하고, 나머지는 판정자에게 번갈아 나눈다."""
    # 용도마다 시드 문자열을 따로 둔다. 하나를 바꿔도 다른 추첨 결과는 그대로이고, 언제 다시 돌려도 같은 결과가 나온다
    if stage == "dev":
        judged = list(qids)  # 개발 문항은 전부 판정한다
    else:
        n = min(final_judged_count, len(qids))
        picked = set(random.Random(f"{JUDGE_SEED}:{stage}:select").sample(list(qids), n))
        judged = [q for q in qids if q in picked]  # 뽑은 문항을 실행 순서대로 둔다
    shuffled = judged[:]
    random.Random(f"{JUDGE_SEED}:{stage}:overlap").shuffle(shuffled)
    overlap = set(shuffled[: min(overlap_count, len(judged))])
    # 겹쳐 판정 문항은 두 판정자 모두에게, 나머지는 번갈아 한 명씩 준다
    assignment: dict[str, tuple[int, ...]] = {}
    turn = 0
    for q in judged:
        if q in overlap:
            assignment[q] = tuple(range(len(JUDGES)))
        else:
            assignment[q] = (turn % len(JUDGES),)
            turn += 1
    return JudgePlan(
        stage=stage,
        seed=JUDGE_SEED,
        judges=JUDGES,
        qids=tuple(qids),
        judged_qids=tuple(judged),
        overlap_qids=tuple(q for q in judged if q in overlap),
        assignment=assignment,
    )


def load_plan(stage: Stage) -> JudgePlan | None:
    """저장된 판정 계획. 없으면 None."""
    obj = read_json(plan_path(stage))
    return JudgePlan.from_json(obj) if obj else None


def ensure_plan(stage: Stage, qids: Sequence[str], *, overlap_count: int, final_judged_count: int) -> JudgePlan:
    """저장된 판정 계획을 쓰고, 없으면 만들어 저장한다.

    Raises:
      DataValidationError: 계획을 만든 뒤 평가 문항이 바뀌었을 때.
    """
    plan = load_plan(stage)
    if plan is None:
        plan = make_plan(stage, qids, overlap_count=overlap_count, final_judged_count=final_judged_count)
        write_json(plan_path(stage), plan.to_json())
    elif list(plan.qids) != list(qids):
        raise DataValidationError(
            f"{plan_path(stage)} 를 만든 뒤 평가 문항이 바뀌었습니다. 답을 본 뒤 목록을 바꾸지 않습니다"
        )
    return plan


def label_versions(stage: Stage, qid: str, versions: Sequence[str]) -> dict[str, str]:
    """문항별 라벨 → 버전. 문항마다 시드로 순서를 섞는다 (같은 버전 목록이면 늘 같은 결과)."""
    order = list(versions)
    # 문항마다 시드가 달라 A 가 늘 같은 모델이 되지 않는다. 판정자가 위치로 모델을 짐작하지 못하게 한다
    random.Random(f"{JUDGE_SEED}:{stage}:{qid}").shuffle(order)
    return dict(zip(LABELS[: len(order)], order, strict=True))


def load_key(stage: Stage) -> dict[str, dict[str, str]]:
    """대응표: 문항 → {라벨: 버전}. 없으면 빈 dict."""
    path = key_path(stage)
    if not path.exists():
        return {}
    key: dict[str, dict[str, str]] = {}
    for r in read_csv(path)[1]:
        key.setdefault(r["qid"], {})[r["label"]] = r["version"]
    return key


def write_key(stage: Stage, key: Key) -> None:
    """대응표를 쓴다 (문항 · 라벨마다 한 줄)."""
    rows = []
    for q, mapping in key.items():
        rows += [{"qid": q, "label": lab, "version": v} for lab, v in mapping.items()]
    write_csv(key_path(stage), ["qid", "label", "version"], rows)


def key_signature(mapping: Mapping[str, str]) -> str:
    """한 문항의 라벨 → 버전 대응을 가린 채로 구별하는 짧은 해시. 버전이 늘어 라벨이 바뀌면 달라진다."""
    return hashlib.sha256(json.dumps(sorted(mapping.items())).encode()).hexdigest()[:8]
