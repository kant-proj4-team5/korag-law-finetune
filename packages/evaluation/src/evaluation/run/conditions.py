"""버전 간 비교 조건 검사: 같은 문항 · 같은 입력 · 같은 실행 환경에서 돌렸는지.

학습 전후 비교는 모델만 바꾸고 나머지를 모두 같게 둬야 차이를 학습으로 설명할 수 있다. 판정 시트(eval-sheet)와
비교표(eval-compare)를 만들기 전에 확인하고, 하나라도 다르면 멈춘다.

- 문항 · 순서: load_runs 가 확인한다 (버전끼리 qid 목록이 같아야 읽힌다)
- 입력: 문항마다 받은 지문 · 순서와 실제 모델 입력(messages)
- 실행 환경: {stage}_{version}.env.json (Colab 노트북이 쓴다). GPU · 라이브러리 버전 · 생성 설정 · 기본 모델
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from common.errors import DataValidationError
from common.types import Stage
from evaluation.files import Runs, env_path, read_json
from evaluation.run.runner import judged_versions

ENV_KEYS = ("base_model", "gpu", "packages", "generation")
"""버전끼리 같아야 하는 실행 환경 칸. 어댑터(모델명)는 버전마다 다르므로 넣지 않는다."""


def check_same_conditions(stage: Stage, runs: Runs) -> None:
    """모든 버전이 같은 입력과 같은 실행 환경에서 돌았는지 확인한다.

    Raises:
      DataValidationError: 입력이나 실행 환경이 한 곳이라도 다를 때 (어디가 다른지 메시지에 적는다).
    """
    check_same_inputs(runs)
    # mock 은 노트북 밖(로컬 eval-run)에서만 돌아 환경 기록이 없다. 환경은 판정 · 비교하는 버전만 본다
    check_same_environment(stage, judged_versions(runs))


def check_same_inputs(runs: Runs) -> None:
    """모든 버전이 같은 지문 · 순서와 같은 실제 모델 입력을 받았는지 확인한다.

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
    """버전마다 실행 환경 기록이 있으면 ENV_KEYS 가 모두 같은지 확인한다. 기록이 하나도 없으면 확인하지 않는다.

    Raises:
      DataValidationError: 일부 버전에만 기록이 있거나(실행 경로가 섞임), 기록끼리 다를 때.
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
        raise DataValidationError("버전끼리 실행 환경이 다릅니다 (같은 환경에서 다시 실행하세요): " + "; ".join(diffs))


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
