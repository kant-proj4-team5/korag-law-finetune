"""실행 간 비교 구성과 비교 조건 검사: 비교하는 두 실행이 바꾼 것 하나 말고는 같게 돌았는지.

비교는 한 가지만 바꾼 두 실행끼리 한다. 바꾼 것이 모델이면 입력이 같아야 하고, 입력 조건이면 모델이 같아야 한다.
판정 시트(eval-sheet)와 비교표(eval-compare)를 만들기 전에 확인하고, 하나라도 어긋나면 멈춘다.

- 문항 · 순서: load_runs 가 확인한다 (실행끼리 qid 목록이 같아야 읽힌다)
- 입력: 같은 입력 조건의 실행끼리(mock 포함) 문항마다 받은 지문 · 순서와 실제 모델 입력(messages)이 같아야 한다
- 모델: 같은 버전을 다른 입력 조건으로 돌린 실행끼리 모델명이 같아야 한다
- 실행 환경: {stage}_{run}.env.json (Colab 노트북이 쓴다). GPU · 라이브러리 버전 · 생성 설정 · 기본 모델. 모든 실행이 같아야 한다
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from common.errors import DataValidationError
from common.types import Stage
from evaluation.files import Runs, env_path, read_json, run_name, run_title, split_run
from evaluation.record import RunRecord
from evaluation.run.runner import judged_versions
from evaluation.settings import CONDITIONS

ENV_KEYS = ("base_model", "gpu", "packages", "generation")
"""버전끼리 같아야 하는 실행 환경 칸. 어댑터(모델명)는 버전마다 다르므로 넣지 않는다."""


ComparisonKind = Literal["파인튜닝", "컨텍스트 엔지니어링", "참고"]


@dataclass(frozen=True)
class Comparison:
    """비교 한 쌍. before 에서 after 로 한 가지만 바꾼 두 실행이다."""

    kind: ComparisonKind
    """비교 종류: "파인튜닝" (모델만 바꿈), "컨텍스트 엔지니어링" (입력 조건만 바꿈), "참고" (둘 다 바꿈)."""
    before: str
    """바꾸기 전 실행 이름."""
    after: str
    """바꾼 뒤 실행 이름."""

    @property
    def title(self) -> str:
        """비교표 제목에 쓰는 이름."""
        return f"{self.kind}: {run_title(self.before)} VS {run_title(self.after)}"


def comparisons(names: Sequence[str]) -> list[Comparison]:
    """실행 이름들로 만들 수 있는 비교. 결과가 있는 실행끼리만 만든다.

    - 파인튜닝: 같은 입력 조건에서 base 대 다른 버전 (개발 문항 B-1 대 B-2)
    - 컨텍스트 엔지니어링: 같은 버전에서 다른 입력 조건 대 기본 입력 (A 대 B-1)
    - 참고: 다른 입력 조건의 base 대 기본 입력의 다른 버전 (A 대 B-2). 두 효과가 섞여 결론에 쓰지 않는다
    """
    have = set(names)
    out: list[Comparison] = []
    for condition in (*CONDITIONS, None):
        base = run_name("base", condition)
        if base not in have:
            continue
        out += [Comparison("파인튜닝", base, n) for n in names if n != base and split_run(n)[1] == condition]
    for n in names:
        version, condition = split_run(n)
        if condition is None or version not in have:
            continue
        out.append(Comparison("컨텍스트 엔지니어링", n, version))
        if version == "base":
            out += [Comparison("참고", n, other) for other in names if other != "base" and split_run(other)[1] is None]
    return out


def check_same_conditions(stage: Stage, runs: Runs) -> None:
    """비교하는 실행끼리 바꾼 것 하나 말고는 같은지, 모든 실행이 같은 실행 환경에서 돌았는지 확인한다.

    Raises:
      DataValidationError: 같아야 하는 입력 · 모델이나 실행 환경이 한 곳이라도 다를 때 (어디가 다른지 메시지에 적는다).
    """
    # 같은 입력 조건으로 돌린 실행은 (mock 까지) 모두 같은 입력을 받아야 한다. 파인튜닝 비교의 두 실행이 여기 든다
    groups: dict[str | None, dict[str, list[RunRecord]]] = {}
    for n, records in runs.items():
        groups.setdefault(split_run(n)[1], {})[n] = records
    for group in groups.values():
        check_same_inputs(group)
    names = judged_versions(runs)
    for c in comparisons(names):
        if c.kind == "컨텍스트 엔지니어링":
            check_same_model(runs, c.before, c.after)
    # mock 은 노트북 밖(로컬 eval-run)에서만 돌아 환경 기록이 없다. 환경은 판정 · 비교하는 실행만 본다
    check_same_environment(stage, names)


def check_same_model(runs: Runs, before: str, after: str) -> None:
    """같은 버전을 다른 입력 조건으로 돌린 두 실행이 같은 모델로 답했는지 확인한다.

    Raises:
      DataValidationError: 두 실행의 답 모델명이 다를 때 (같은 이름의 버전에 다른 어댑터를 쓴 경우).
    """
    models = {n: {r.model_name for r in runs[n] if r.model_name} for n in (before, after)}
    if models[before] and models[after] and models[before] != models[after]:
        raise DataValidationError(
            f"{before} 와 {after} 는 입력 조건만 바꾼 비교인데 모델이 다릅니다 "
            f"({before}: {', '.join(sorted(models[before]))} / {after}: {', '.join(sorted(models[after]))})"
        )


def check_same_inputs(runs: Runs) -> None:
    """주어진 실행이 모두 같은 지문 · 순서와 같은 실제 모델 입력을 받았는지 확인한다.

    Raises:
      DataValidationError: 한 문항이라도 지문이나 실제 입력이 다를 때.
    """
    ref_v, ref = next(iter(runs.items()))
    for v, records in runs.items():
        for r, o in zip(records, ref, strict=True):
            if r.retrieved_ids != o.retrieved_ids:
                raise DataValidationError(f"qid={r.qid}: {v} 와 {ref_v} 가 다른 지문(순서)을 받았습니다")
            # 실제 입력은 두 버전 모두 응답했을 때만 기록되므로 그때만 비교한다
            if r.ok and o.ok and r.messages != o.messages:
                raise DataValidationError(f"qid={r.qid}: {v} 와 {ref_v} 의 실제 모델 입력이 다릅니다")


def check_same_environment(stage: Stage, versions: Sequence[str]) -> None:
    """실행마다 실행 환경 기록이 있으면 ENV_KEYS 가 모두 같은지 확인한다. 기록이 하나도 없으면 확인하지 않는다.

    Raises:
      DataValidationError: 일부 실행에만 기록이 있거나(실행 경로가 섞임), 기록끼리 다를 때.
    """
    envs = {v: read_json(env_path(stage, v)) for v in versions}
    have = [v for v, e in envs.items() if e]
    if not have:
        return
    if len(have) < len(versions):
        missing = [v for v in versions if v not in have]
        raise DataValidationError(
            f"실행 환경 기록({env_path(stage, missing[0]).name})이 {missing} 에 없습니다. "
            f"{have} 는 Colab 노트북으로 돌린 결과라, 다른 경로로 돌린 결과와 비교하지 않습니다"
        )
    ref_v = have[0]
    diffs: list[str] = []
    for v in have[1:]:
        diffs += [
            f"{key}: {ref_v}={_short(envs[ref_v].get(key))} / {v}={_short(envs[v].get(key))}"
            for key in ENV_KEYS
            if envs[v].get(key) != envs[ref_v].get(key)
        ]
    if diffs:
        raise DataValidationError("실행끼리 실행 환경이 다릅니다 (같은 환경에서 다시 실행하세요): " + "; ".join(diffs))


def environment_summary(stage: Stage, versions: Sequence[str]) -> str | None:
    """비교표에 적을 실행 환경 한 줄 (check_same_environment 를 통과한 뒤 부른다). 기록이 없으면 None."""
    env = read_json(env_path(stage, versions[0]))
    if not env:
        return None
    packages = ", ".join(f"{k} {v}" for k, v in (env.get("packages") or {}).items())
    return (
        f"GPU {env.get('gpu')} · {packages} · 기본 모델 {env.get('base_model')} · 생성 {_short(env.get('generation'))}"
    )


def _short(value: object) -> str:
    """메시지용 값 표기. dict 는 키=값 나열."""
    if isinstance(value, Mapping):
        return ", ".join(f"{k}={v}" for k, v in value.items())
    return str(value)
