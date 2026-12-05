"""입력 지문 RAGAS (보조): 실행마다 모델이 실제로 받은 지문을 RAGAS 문맥 지표로 매겨 {stage}_{run}.ragas.jsonl 에 남긴다.

비교표(report.py)는 이 파일을 읽기만 하고 심판을 부르지 않는다. 파일이 없으면 그 표는 '확인 안 됨'이다.
지문은 실행 기록의 실제 입력(user 메시지)에서 `[S1] (문서 쪽)` 머리줄로 잘라 낸다
(생성 모듈 format_passages 와 A 형식 프롬프트가 같은 표기). 잘린 지문은 잘린 그대로 매긴다.
같은 심판이면 질문 · 참고 답 · 지문이 같은 문항은 다른 실행의 점수를 다시 쓴다 (B-1 · B-2 처럼 모델만 다른 실행).

실행 (ARTIFACTS_DIR 은 실행 폴더, 심판 값은 .env 의 EVAL_JUDGE_*, 선택 설치 [ragas]):
    uv run --env-file .env python -m evaluation.report.ragas_inputs --stage dev
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from common.io import read_jsonl
from common.types import Stage
from evaluation.files import ragas_prompts_path, ragas_run_path
from evaluation.progress import configure_logging
from evaluation.record import RunRecord, input_passages
from evaluation.run.contexts import sha
from evaluation.run.runner import judged_versions, load_runs
from evaluation.search.ragas_judge import ContextJob, ContextJudge, JudgeConfig, RagasJudge, Scores, score_jobs
from evaluation.settings import STAGES

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InputScores:
    """한 실행의 입력 지문 RAGAS 점수 (비교표가 읽는 모양)."""

    targets: int
    """매길 문항: 응답 성공 · 근거 문서 있음 · 지문을 잘라 낼 수 있는 답."""
    scores: Mapping[str, Scores]
    """문항 → 점수. 지금 실행 기록의 입력과 같은 입력으로 매긴 것만."""
    failed: int
    """마지막 시도에서 심판이 실패한 문항 수 (0점으로 섞지 않는다)."""
    unreadable: int
    """응답 성공 · 근거 문서 있음인데 입력에서 지문을 잘라 내지 못한 답 수."""
    judge: Mapping[str, object] | None
    """점수를 매긴 심판 (파일 마지막 줄의 심판). 파일이 비어 있으면 None."""


@dataclass(frozen=True)
class ScoringSummary:
    """한 실행을 매긴 결과."""

    sent: int
    """심판에게 보낸 문항 수."""
    failed: int
    """그중 심판이 실패한 문항 수."""
    reused: int
    """같은 입력의 점수를 다시 쓴 문항 수."""
    unreadable: int
    """지문을 잘라 내지 못해 보내지 않은 답 수."""
    imported: int
    """다른 실행 폴더에서 가져온 점수 줄 수 (같은 심판의 것만)."""


def import_prompts(eval_dirs: Sequence[Path]) -> Path | None:
    """이 폴더에 언어를 바꾼 RAGAS 프롬프트 파일이 없으면 다른 실행 폴더(eval/)의 것을 복사하고 그 원본을 돌려준다.

    심판 키에 프롬프트 해시가 들어가므로, 폴더마다 따로 번역하면 다른 폴더의 점수를 다시 쓰지 못한다.
    복사하지 않았으면 None.
    """
    prompts = ragas_prompts_path()
    if prompts.exists():
        return None
    for eval_dir in eval_dirs:
        src = eval_dir / prompts.relative_to(prompts.parents[1])
        if src.exists() and src.resolve() != prompts.resolve():
            prompts.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, prompts)
            return src
    return None


def input_sha(job: ContextJob) -> str:
    """질문 · 참고 답 · 지문의 해시. 같으면 실행이 달라도 같은 점수를 쓴다."""
    return sha([job.question, job.reference, list(job.contexts)])


def load_input_scores(stage: Stage, run: str, records: Sequence[RunRecord]) -> InputScores | None:
    """저장된 점수를 지금 실행 기록과 맞춰 읽는다. 점수 파일이 없으면 None.

    입력이 바뀐 문항(실행을 다시 돌림)의 예전 점수는 쓰지 않는다. 심판이 여럿이면 마지막 줄의 심판 점수만 쓴다.
    """
    path = ragas_run_path(stage, run)
    if not path.exists():
        return None
    rows = read_jsonl(path)
    judge = rows[-1]["judge"] if rows else None
    latest = {(r["qid"], r["input_sha256"]): r for r in rows if r["judge"] == judge}
    targets = failed = unreadable = 0
    scores: dict[str, Scores] = {}
    for record in records:
        target, job = _target(record)
        if not target:
            continue
        if job is None:
            unreadable += 1
            continue
        targets += 1
        row = latest.get((record.qid, input_sha(job)))
        if row is None:
            continue
        if "scores" in row:
            scores[record.qid] = row["scores"]
        else:
            failed += 1
    return InputScores(targets=targets, scores=scores, failed=failed, unreadable=unreadable, judge=judge)


async def score_inputs(
    stage: Stage,
    judge: ContextJudge,
    runs: Sequence[str] | None = None,
    shared: Sequence[Path] = (),
) -> dict[str, ScoringSummary]:
    """실행마다 아직 매기지 않은 입력을 심판에게 보내고 점수 파일에 덧붙인다. 실행 이름 → 결과.

    Args:
      stage: 평가 단계.
      judge: 심판.
      runs: 매길 실행 이름. None 이면 비교하는 실행 전부.
      shared: 다른 실행 폴더의 eval/. 그 폴더의 같은 실행 점수 파일에서 이 심판의 점수 줄을 먼저 가져온다
        (에포크 폴더처럼 같은 A · B-1 입력이 든 폴더끼리 다시 매기지 않게). 다른 심판의 줄은 가져오지 않는다
        (비교표는 파일 마지막 줄의 심판 점수를 읽는다).

    Raises:
      ValueError: 실행 결과가 없는 실행 이름을 줬을 때.
    """
    loaded = load_runs(stage)
    names = list(runs or judged_versions(loaded))
    if unknown := [n for n in names if n not in loaded]:
        raise ValueError(f"실행 결과가 없는 실행: {unknown} (있는 실행: {list(loaded)})")
    key = judge.key()
    imported = {name: _import_scores(ragas_run_path(stage, name), shared, key) for name in names}
    known: dict[str, Scores] = {}  # 입력 해시 → 점수 (같은 심판, 모든 실행)
    for name in names:
        for row in _rows(ragas_run_path(stage, name)):
            if _scored_by(row, key):
                known[row["input_sha256"]] = row["scores"]
    out: dict[str, ScoringSummary] = {}
    for name in names:
        out[name] = await _score_run(
            ragas_run_path(stage, name), loaded[name], judge, key, known, imported=imported[name]
        )
    return out


def _import_scores(dest: Path, eval_dirs: Sequence[Path], key: Mapping[str, object]) -> int:
    """다른 폴더(eval/)의 같은 이름 점수 파일에서 key 심판이 매긴 줄 중 dest 에 없는 것을 덧붙이고 그 수를 돌려준다."""
    have = {(r["qid"], r["input_sha256"]) for r in _rows(dest) if _scored_by(r, key)}
    added = 0
    for eval_dir in eval_dirs:
        src = eval_dir / dest.name
        if src.resolve() == dest.resolve():
            continue
        for row in _rows(src):
            if _scored_by(row, key) and (row["qid"], row["input_sha256"]) not in have:
                have.add((row["qid"], row["input_sha256"]))
                _append(dest, row)
                added += 1
    return added


async def _score_run(
    path: Path,
    records: Sequence[RunRecord],
    judge: ContextJudge,
    key: Mapping[str, object],
    known: dict[str, Scores],
    *,
    imported: int,
) -> ScoringSummary:
    done = {(r["qid"], r["input_sha256"]) for r in _rows(path) if _scored_by(r, key)}
    jobs: list[ContextJob] = []
    hashes: dict[str, str] = {}
    reused = unreadable = 0
    for record in records:
        target, job = _target(record)
        if job is None:
            unreadable += target
            continue
        h = input_sha(job)
        if (job.qid, h) in done:
            continue
        if h in known:
            _append(path, {"qid": job.qid, "input_sha256": h, "judge": key, "scores": known[h]})
            reused += 1
            continue
        jobs.append(job)
        hashes[job.qid] = h

    def save(job: ContextJob, scores: Scores | None, error: str | None) -> None:
        row: dict[str, object] = {"qid": job.qid, "input_sha256": hashes[job.qid], "judge": key}
        if scores is None:
            row["error"] = error
        else:
            known[hashes[job.qid]] = scores
            row["scores"] = dict(scores)
        _append(path, row)  # 한 문항씩 바로 남겨 중간에 끊겨도 이어서 쓴다

    failed = await score_jobs(judge, jobs, save)
    return ScoringSummary(sent=len(jobs), failed=failed, reused=reused, unreadable=unreadable, imported=imported)


def _target(record: RunRecord) -> tuple[bool, ContextJob | None]:
    """(매길 문항인가, 심판에게 보낼 문항). 응답에 실패했거나 근거 문서가 없는 예외 문항(참고 답이 거절문)은 매기지 않는다.

    매길 문항인데 지문을 잘라 내지 못했으면 (True, None). 심판에게는 지문 본문만 준다 (머리줄 뺌).
    """
    if not record.ok or not record.gold:
        return False, None
    passages = input_passages(record)
    if not passages:
        return True, None
    contexts = tuple(body for _, body in passages)
    return True, ContextJob(record.qid, record.question, record.reference_answer, contexts)


def _scored_by(row: Mapping[str, Any], key: Mapping[str, object]) -> bool:
    """주어진 심판(key)이 점수를 매긴 줄인가 (실패 줄 · 다른 심판의 줄이 아닌가)."""
    return row["judge"] == key and "scores" in row


def _rows(path: Path) -> list[dict[str, Any]]:
    return read_jsonl(path) if path.exists() else []


def _append(path: Path, row: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def score_stage(
    stage: Stage, runs: Sequence[str] | None = None, shared: Sequence[Path] = ()
) -> dict[str, ScoringSummary]:
    """.env 의 심판(EVAL_JUDGE_*)으로 실행마다 입력 지문을 매긴다. 실행 이름 → 결과.

    shared 는 다른 실행 폴더의 eval/ 이다. 이 폴더에 번역한 프롬프트가 없으면 그 폴더의 것을 쓰고,
    같은 심판의 점수를 가져와 다시 매기지 않는다 (score_inputs).

    Raises:
      ValueError: 심판 설정이 비었거나 실행 결과가 없는 실행 이름을 줬을 때.
      ImportError: 선택 설치 [ragas] 가 없을 때.
    """
    if src := import_prompts(shared):
        logger.info("번역한 RAGAS 프롬프트를 %s 에서 가져왔습니다", src)
    return asyncio.run(_score(stage, runs, shared))


async def _score(stage: Stage, runs: Sequence[str] | None, shared: Sequence[Path]) -> dict[str, ScoringSummary]:
    # 심판 클라이언트가 이벤트 루프에 묶이므로 프롬프트 준비와 채점을 한 루프에서 한다
    judge = RagasJudge.from_config(JudgeConfig.from_env())
    await judge.load_prompts()
    return await score_inputs(stage, judge, runs, shared)


def main() -> None:
    """커맨드라인 진입점."""
    sys.stdout.reconfigure(encoding="utf-8")  # 한글 Windows 콘솔
    configure_logging()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stage", choices=STAGES, required=True)
    p.add_argument("--runs", nargs="*", help="매길 실행 이름 (기본: 비교하는 실행 전부)")
    args = p.parse_args()
    for name, s in score_stage(args.stage, args.runs).items():
        logger.info(
            "%s: 새로 매김 %d · 심판 실패 %d, 같은 입력 점수 다시 씀 %d, 지문을 잘라 내지 못함 %d. 파일 %s",
            name,
            s.sent - s.failed,
            s.failed,
            s.reused,
            s.unreadable,
            ragas_run_path(args.stage, name),
        )
    logger.info("비교표에 넣으려면 eval-compare 를 다시 실행한다")


if __name__ == "__main__":
    main()
