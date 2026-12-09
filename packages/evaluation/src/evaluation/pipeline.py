"""내려받은 Colab 실행 폴더로 질문 유형 → LLM 심판 판정 → 입력 지문 RAGAS → 비교표를 차례로 만든다.

Drive 에서 받은 zip 은 실행 폴더 자리(EVAL_ROOT)에 풀고, 폴더를 주면 그 안의 실행 폴더를 그 자리에서 쓴다.
zip 을 풀 때 Drive 가 덧씌운 겉 폴더는 버리고 실행 폴더만 남긴다. 여러 개를 주면 실행 폴더마다 차례로 처리하고,
같이 준 폴더끼리 저장된 심판 응답 · RAGAS 점수를 나눠 써서 같은 A · B-1 답을 폴더마다 다시 판정하지 않는다.
팀 기준 판정 파일(judge/standard.py 가 내보낸 것, settings.STANDARD_PATHS 자리)로 같은 답에 누구나 같은 판정을 쓴다.
단계마다 저장된 결과를 이어 쓰므로, 끊기거나 실패가 남으면 같은 명령을 다시 실행한다.
심판 판정 · RAGAS 는 개발 문항 · 참고 답 · 모델 답 · 지문을 gpt-5.6-luna 에게 보낸다 (--skip-judge · --skip-ragas 로 뺀다).

실행 (저장소 루트, 심판 값은 .env 의 EVAL_JUDGE_*, RAGAS 는 선택 설치 [ragas]):
    uv run --env-file .env python -m evaluation.pipeline <zip 또는 실행 폴더> [...] --open
    (개발 문항은 settings.STANDARD_PATHS 자리의 팀 기준 판정 파일을 자동으로 쓴다. 팀 기준과 다른 파일이면 멈춘다)
"""

from __future__ import annotations

import argparse
import contextlib
import filecmp
import importlib.util
import logging
import os
import shutil
import sys
import webbrowser
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from common.errors import DataValidationError
from common.types import Stage
from evaluation.files import llm_sheet_path, report_html_path, report_path, run_file_name
from evaluation.judge.client import ChatClient, OpenAIChatClient
from evaluation.judge.llm import JudgeSummary, cli_standard, judge_stage
from evaluation.progress import configure_logging
from evaluation.question_types import QA_DIR, write_question_types
from evaluation.report.ragas_inputs import ScoringSummary, score_stage
from evaluation.report.report import build_report
from evaluation.search.ragas_judge import JudgeConfig
from evaluation.settings import RUN_NAMES, STAGES

logger = logging.getLogger(__name__)

EVAL_ROOT = Path("artifacts/evaluation/colab_evaluation/eval")
"""zip 을 풀 자리. notebooks/yps/make_upload.py 가 만드는 업로드 폴더의 eval/ (Drive 와 같은 구조)."""


@dataclass(frozen=True)
class RunResult:
    """실행 폴더 하나를 처리한 결과."""

    run_dir: Path
    judge: JudgeSummary | None
    """심판 판정 건수. 건너뛰었으면 None."""
    ragas: Mapping[str, ScoringSummary] | None
    """실행 이름 → 입력 지문 RAGAS 건수. 건너뛰었으면 None."""
    report: Path
    """비교표(markdown). 같은 폴더에 HTML 보고서도 있다."""
    html: Path


def find_run_dirs(root: Path, stage: Stage) -> list[Path]:
    """실행 결과(eval/{stage}_{실행}.jsonl)가 든 실행 폴더 (root 와 그 아래, 경로순).

    숨김 폴더(zip 을 풀다 남은 .unzip-* 등) 아래는 보지 않는다. 같은 이름의 실행 폴더가 여러 곳에 있으면
    (Drive 겉 폴더 안에 남은 사본 등) root 에 가까운 것 하나만 쓰고 나머지는 경고한다.
    """
    eval_dirs = [root / "eval", *(d for d in root.rglob("eval") if not _hidden(d.relative_to(root)))]
    runs = sorted({d.parent for d in eval_dirs if _has_runs(d, stage)}, key=lambda d: (len(d.parts), d))
    found: dict[str, Path] = {}
    for run in runs:
        if (kept := found.setdefault(run.name, run)) != run:
            logger.warning("%s 는 %s 와 이름이 같은 사본이라 건너뜁니다", run, kept)
    return sorted(found.values())


def unzip_runs(zip_path: Path, root: Path, stage: Stage) -> list[Path]:
    """풀어 둔 실행 폴더 경로들. zip 을 풀고 그 안의 실행 폴더를 root 바로 아래로 옮긴다.

    root 에 같은 이름의 폴더가 이미 있고 실행 결과 파일이 zip 의 것과 같으면 덮어쓰지 않고 있는 폴더를 쓴다
    (저장된 판정을 이어서 쓴다).

    Raises:
      DataValidationError: zip 안 경로가 풀 자리 밖을 가리키거나, 실행 결과가 든 폴더가 없거나,
        같은 이름의 폴더가 이미 있는데 실행 결과 파일이 zip 의 것과 다를 때.
    """
    tmp = root / f".unzip-{zip_path.stem}"
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        with zipfile.ZipFile(zip_path) as z:
            for name in z.namelist():
                if not (tmp / name).resolve().is_relative_to(tmp.resolve()):
                    raise DataValidationError(f"{zip_path.name} 안 경로가 풀 자리 밖을 가리킵니다: {name}")
            z.extractall(tmp)
        out: list[Path] = []
        for src in find_run_dirs(tmp, stage):
            dest = root / (zip_path.stem if src == tmp else src.name)
            if dest.exists():
                if not _same_runs(src, dest, stage):
                    raise DataValidationError(
                        f"{dest} 가 이미 있는데 실행 결과가 {zip_path.name} 의 것과 다릅니다. "
                        "예전 폴더를 지우거나 옮긴 뒤 다시 실행하세요"
                    )
                logger.info("%s 가 이미 있어 그대로 씁니다 (실행 결과가 zip 과 같다)", dest)
            else:
                shutil.move(src, dest)
            out.append(dest)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if not out:
        raise DataValidationError(f"{zip_path.name} 에 {stage} 실행 결과(eval/{stage}_*.jsonl)가 든 폴더가 없습니다")
    return out


def resolve_inputs(paths: Sequence[Path], root: Path, stage: Stage) -> list[Path]:
    """처리할 실행 폴더 목록. zip 은 풀고 폴더는 그 안의 실행 폴더를 찾는다 (준 순서, 중복 뺌).

    Raises:
      DataValidationError: 없는 경로이거나 실행 결과가 든 폴더를 찾지 못했을 때.
    """
    out: list[Path] = []
    for path in paths:
        if path.is_file() and path.suffix.lower() == ".zip":
            dirs = unzip_runs(path, root, stage)
        elif path.is_dir():
            dirs = find_run_dirs(path, stage)
            if not dirs:
                raise DataValidationError(f"{path} 아래에 {stage} 실행 결과(eval/{stage}_*.jsonl)가 없습니다")
        else:
            raise DataValidationError(f"zip 도 폴더도 아닙니다: {path}")
        out += [d for d in dirs if d not in out]
    return out


def process(
    run_dir: Path,
    stage: Stage,
    *,
    client: ChatClient | None,
    ragas: bool,
    shared: Sequence[Path] = (),
    standard: Path | None = None,
    qa_dir: Path | None = QA_DIR,
) -> RunResult:
    """실행 폴더 하나를 질문 유형 → 심판 판정 → 입력 지문 RAGAS → 비교표 순서로 처리한다.

    처리하는 동안만 ARTIFACTS_DIR 을 run_dir 로 바꾸고 (평가 모듈은 그 아래 eval/ 을 읽고 쓴다) 끝나면 되돌린다.

    Args:
      run_dir: 실행 폴더 (그 안의 eval/ 에 실행 결과).
      stage: 평가 단계.
      client: 심판. None 이면 심판 판정을 건너뛴다.
      ragas: 입력 지문 RAGAS 를 매길지.
      shared: 다른 실행 폴더. 그 폴더에 저장된 심판 응답 · RAGAS 점수 중 같은 요청 · 입력의 것을 다시 쓴다
        (에포크 폴더끼리 같은 A · B-1 답을 다시 판정하지 않게).
      standard: 기준 판정 파일. 같은 요청은 다른 폴더보다 먼저 이 파일의 응답을 쓴다.
      qa_dir: 질문 유형을 읽을 골든데이터셋 폴더. None 이거나 없으면 건너뛴다.

    Raises:
      FileNotFoundError: 기준 판정 파일이 없을 때 (judge_stage).
      DataValidationError: 실행끼리 입력 · 환경이 다르거나 심판이 해당 기준을 다 정하지 못했거나,
        이 폴더에 기준 판정 파일과 다른 심판 응답이 있을 때 (judge_stage).
    """
    with _artifacts_dir(run_dir):
        if qa_dir is not None and qa_dir.is_dir():
            logger.info("질문 유형: %s", write_question_types(stage, qa_dir))
        else:
            logger.warning("골든데이터셋 폴더(%s)가 없어 질문 유형 집계를 건너뜁니다", qa_dir)
        judge = None
        shared_eval = [d / "eval" for d in shared if d != run_dir]
        if client is not None:
            judge = judge_stage(stage, client, shared=shared_eval, standard=standard)
            logger.info(
                "심판 판정: 문항 %d, 답변 판정 성공 %d · 실패 %d, 보낸 요청 %d "
                "(기준 판정 파일의 판정을 쓴 요청 %d, 다른 실행 폴더에서 가져온 응답 %d), 검수 문항 %s. 시트 %s",
                judge.judged,
                judge.answers_ok,
                judge.answers_failed,
                judge.called,
                judge.from_standard,
                judge.imported,
                judge.review if judge.review is not None else "아직 안 고름",
                llm_sheet_path(stage),
            )
        scores = None
        if ragas:
            scores = score_stage(stage, shared=shared_eval)
        for name, s in (scores or {}).items():
            logger.info(
                "RAGAS %s: 새로 매김 %d · 심판 실패 %d, 같은 입력 점수 다시 씀 %d (다른 실행 폴더에서 가져옴 %d), "
                "지문을 잘라 내지 못함 %d",
                name,
                s.sent - s.failed,
                s.failed,
                s.reused,
                s.imported,
                s.unreadable,
            )
        build_report(stage)
        return RunResult(run_dir, judge, scores, report_path(stage), report_html_path(stage))


def process_all(
    run_dirs: Sequence[Path],
    stage: Stage,
    *,
    client: ChatClient | None,
    ragas: bool,
    standard: Path | None = None,
    qa_dir: Path | None = QA_DIR,
) -> tuple[list[RunResult], list[Path]]:
    """실행 폴더를 차례로 처리한다 (서로 저장된 응답 · 점수를 나눠 쓴다). (처리한 결과, 실패한 폴더).

    폴더 하나가 실패해도 나머지 폴더는 처리한다. 실패 원인은 로그에 남기고, 고친 뒤 다시 실행하면 이어서 한다.
    인자는 process 와 같다.
    """
    results: list[RunResult] = []
    failed: list[Path] = []
    for run_dir in run_dirs:
        logger.info("── %s", run_dir)
        try:
            results.append(
                process(
                    run_dir, stage, client=client, ragas=ragas, shared=run_dirs, standard=standard, qa_dir=qa_dir
                )
            )
        except Exception:  # 폴더 단위 최외곽: 기록하고 다음 폴더로
            logger.exception("%s 처리 실패", run_dir)
            failed.append(run_dir)
    return results, failed


@contextlib.contextmanager
def _artifacts_dir(run_dir: Path) -> Iterator[None]:
    old = os.environ.get("ARTIFACTS_DIR")
    os.environ["ARTIFACTS_DIR"] = str(run_dir.resolve())
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("ARTIFACTS_DIR", None)
        else:
            os.environ["ARTIFACTS_DIR"] = old


def _run_files(eval_dir: Path, stage: Stage) -> list[Path]:
    return [p for n in RUN_NAMES if (p := eval_dir / run_file_name(stage, n)).is_file()]


def _has_runs(eval_dir: Path, stage: Stage) -> bool:
    return eval_dir.is_dir() and bool(_run_files(eval_dir, stage))


def _same_runs(a: Path, b: Path, stage: Stage) -> bool:
    """두 실행 폴더의 실행 결과 파일(이름 · 내용)이 같은가."""
    names_a = [p.name for p in _run_files(a / "eval", stage)]
    names_b = [p.name for p in _run_files(b / "eval", stage)]
    return names_a == names_b and all(filecmp.cmp(a / "eval" / n, b / "eval" / n, shallow=False) for n in names_a)


def _hidden(path: Path) -> bool:
    return any(part.startswith(".") for part in path.parts)


def _ragas_installed() -> bool:
    if importlib.util.find_spec("ragas") is not None:
        return True
    logger.warning("선택 설치 [ragas] 가 없어 입력 지문 RAGAS 를 건너뜁니다 (uv sync --all-packages --extra ragas)")
    return False


def main() -> None:
    """커맨드라인 진입점."""
    sys.stdout.reconfigure(encoding="utf-8")  # 한글 Windows 콘솔
    configure_logging()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("paths", nargs="+", type=Path, help="Drive 에서 받은 zip 또는 실행 폴더 (여러 개 가능)")
    p.add_argument("--stage", choices=STAGES, default="dev")
    p.add_argument("--root", type=Path, default=EVAL_ROOT, help=f"zip 을 풀 자리 (기본: {EVAL_ROOT})")
    p.add_argument("--skip-judge", action="store_true", help="LLM 심판 판정을 하지 않는다")
    p.add_argument("--skip-ragas", action="store_true", help="입력 지문 RAGAS 를 매기지 않는다")
    p.add_argument("--open", action="store_true", help="끝나면 실행 폴더마다 HTML 보고서를 브라우저로 연다")
    p.add_argument(
        "--standard", type=Path, help="팀 기준 판정 파일. 주지 않으면 settings.STANDARD_PATHS 자리의 파일을 쓴다"
    )
    p.add_argument("--no-standard", action="store_true", help="팀 기준 판정 파일 없이 판정한다 (새 기준을 만들 때만)")
    args = p.parse_args()
    if args.standard is not None and args.skip_judge:
        p.error("--standard 는 심판 판정에 쓰므로 --skip-judge 와 함께 줄 수 없습니다 (판정 시트는 그대로 비교표에 쓰인다)")
    standard = None if args.skip_judge else cli_standard(p, args.stage, args.standard, use=not args.no_standard)
    # 심판 값이 비었으면 zip 을 풀기 전에 멈춘다
    client = None if args.skip_judge else OpenAIChatClient.from_env()
    ragas = not args.skip_ragas and _ragas_installed()
    if ragas:
        JudgeConfig.from_env()  # 값만 확인한다. 심판은 폴더마다 score_stage 가 만든다
    run_dirs = resolve_inputs(args.paths, args.root, args.stage)
    logger.info("실행 폴더 %d개: %s", len(run_dirs), [d.name for d in run_dirs])
    results, failed = process_all(run_dirs, args.stage, client=client, ragas=ragas, standard=standard)
    for r in results:
        logger.info("비교표 %s · 보고서 %s", r.report, r.html)
        if args.open:
            webbrowser.open(r.html.resolve().as_uri())
    if failed:
        logger.error("실패한 실행 폴더 %d개: %s", len(failed), [d.name for d in failed])
        sys.exit(1)


if __name__ == "__main__":
    main()
