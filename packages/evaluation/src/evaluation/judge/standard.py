"""기준 판정 파일: 여러 실행 폴더에 저장된 심판 응답을 하나로 합쳐, 팀원 누구나 같은 답에 같은 판정을 쓰게 한다.

심판(gpt-5.6-luna)은 temperature 를 고정할 수 없어 같은 답도 부를 때마다 판정이 갈린다. 그래서 응답을 요청 해시로
저장해 두고 다시 쓰는데, 팀원이 각자 판정하면 저장 파일이 사람마다 달라진다. 이 파일을 판정 때 --standard 로 주면
파일에 있는 요청(같은 심판 · 같은 문항 · 같은 답)은 다시 부르지 않고 이 판정을 쓴다. 새 답만 새로 판정한다.

합치는 규칙: 기존 기준 판정 파일(--base)의 응답이 먼저다. 그 밖의 요청은 폴더마다 첫 줄을 읽고, 폴더끼리 응답이
다르면 먼저 저장된(saved_at) 응답을 쓴다. 사람 검수 값은 담지 않는다 (판정 시트 judge_{stage}_llm.csv 에 있다).
줄마다 심판(모델 · API 주소 · 프롬프트, judge_{stage}_llm.json 의 judge)을 적어, 다른 심판으로 판정할 때 쓰면 멈추게 한다.

실행 (저장소 루트):
    uv run python -m evaluation.judge.standard <실행 폴더> [...] --out <기준 판정 파일> [--base <기존 기준 판정 파일>]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from common.errors import DataValidationError
from common.types import Stage
from evaluation.files import file_sha256, read_json, replace_jsonl
from evaluation.judge.llm import CachedResponse, first_rows, read_responses
from evaluation.progress import configure_logging
from evaluation.settings import STAGES

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StandardExport:
    """기준 판정 파일을 쓴 결과."""

    path: Path
    total: int
    """파일의 응답 수 (요청 해시 하나에 한 줄)."""
    from_base: int
    """기존 기준 판정 파일에서 온 응답 수."""
    added: int
    """실행 폴더에서 새로 더한 응답 수."""
    kinds: Mapping[str, int]
    """applies · answers 별 응답 수."""
    conflicts: tuple[str, ...]
    """같은 요청인데 응답이 달라 하나를 고른 문항 id (요청마다 하나, 기존 기준과 다른 것도 포함)."""


def eval_dir_of(path: Path) -> Path:
    """실행 폴더면 그 안의 eval/, eval/ 이면 그대로.

    Raises:
      FileNotFoundError: 폴더가 아닐 때 (없는 경로 · zip).
    """
    if not path.is_dir():
        raise FileNotFoundError(f"실행 폴더가 아닙니다: {path} (zip 이면 풀어서 판정을 마친 폴더를 주세요)")
    return path / "eval" if (path / "eval").is_dir() else path


def merge_responses(
    base: Sequence[CachedResponse], folders: Sequence[Sequence[CachedResponse]]
) -> tuple[list[CachedResponse], tuple[str, ...]]:
    """기준 판정 파일의 줄 목록과, 응답이 갈려 하나를 고른 문항 id.

    Args:
      base: 기존 기준 판정 파일의 줄. 이 응답이 항상 이긴다.
      folders: 실행 폴더마다 저장 파일의 줄. 폴더 안에서는 첫 줄, 폴더끼리는 saved_at 이 이른 줄을 쓴다.

    Returns:
      (기존 기준 줄 다음에 새 줄을 saved_at 순서로 붙인 목록, 갈린 요청의 문항 id)
    """
    kept = first_rows(base)
    candidates: dict[str, list[CachedResponse]] = {}
    for rows in folders:
        for sha, row in first_rows(rows).items():
            candidates.setdefault(sha, []).append(row)
    conflicts: list[str] = []
    new: list[CachedResponse] = []
    for sha, rows in candidates.items():
        contents = {r.content for r in rows} | ({kept[sha].content} if sha in kept else set())
        if len(contents) > 1:
            conflicts.append(rows[0].qid)
        if sha not in kept:
            new.append(min(rows, key=lambda r: r.saved_at))
    new.sort(key=lambda r: r.saved_at)
    return [*kept.values(), *new], tuple(conflicts)


def export_standard(
    run_dirs: Sequence[Path], stage: Stage, out: Path, *, base: Path | None = None
) -> StandardExport:
    """실행 폴더들의 심판 응답을 합쳐 기준 판정 파일을 쓴다.

    Args:
      run_dirs: 실행 폴더 또는 그 eval/. 저장 파일(judge_{stage}_llm.jsonl)이 없는 폴더는 건너뛴다.
      stage: 평가 단계.
      out: 쓸 기준 판정 파일. base 와 같은 경로면 그 파일을 넓힌다.
      base: 기존 기준 판정 파일. 그 응답은 바꾸지 않고 새 요청만 더한다.

    Raises:
      FileNotFoundError: base 나 실행 폴더가 없을 때.
      DataValidationError: out 이 base 가 아닌 기존 파일이거나, 합칠 응답이 하나도 없거나,
        심판(모델 · API 주소 · 프롬프트)이 하나가 아니거나 판정 기록에 심판 정보가 없을 때.
    """
    if base is not None and not base.is_file():
        raise FileNotFoundError(f"기존 기준 판정 파일이 없습니다: {base}")
    if out.exists() and (base is None or out.resolve() != base.resolve()):
        raise DataValidationError(f"{out} 가 이미 있습니다. 넓히려면 --base 로 같은 파일을 주고, 아니면 다른 경로에 쓰세요")
    name = f"judge_{stage}_llm.jsonl"
    base_rows = read_responses(base) if base is not None else []
    judges: dict[str, str] = {}  # 심판(JSON) → 처음 본 곳
    for row in base_rows:
        judges.setdefault(json.dumps(row.judge, sort_keys=True), str(base))
    folders = []
    for d in run_dirs:
        eval_dir = eval_dir_of(d)
        src = eval_dir / name
        if not src.is_file():
            logger.warning("%s 에 %s 가 없어 건너뜁니다 (심판 판정 전 폴더)", d, name)
            continue
        judge = read_json(eval_dir / f"judge_{stage}_llm.json").get("judge")
        judges.setdefault(json.dumps(judge, sort_keys=True), str(d))
        folders.append([replace(row, judge=judge) for row in read_responses(src)])
    if len(judges) > 1 or "null" in judges:
        raise DataValidationError(
            f"심판이 하나가 아니거나 심판 정보가 없습니다 (심판 → 처음 본 곳: {judges}). 같은 심판으로 판정한 폴더만 주세요. "
            f"심판은 각 폴더 eval/judge_{stage}_llm.json 의 judge 이고, 없으면 그 폴더를 다시 판정하세요"
        )
    rows, conflicts = merge_responses(base_rows, folders)
    if not rows:
        raise DataValidationError(f"합칠 심판 응답이 없습니다 ({name})")
    replace_jsonl(out, [r.to_json() for r in rows])
    from_base = len(first_rows(base_rows))
    return StandardExport(
        path=out,
        total=len(rows),
        from_base=from_base,
        added=len(rows) - from_base,
        kinds=dict(Counter(r.kind for r in rows)),
        conflicts=conflicts,
    )


def main() -> None:
    """커맨드라인 진입점."""
    sys.stdout.reconfigure(encoding="utf-8")  # 한글 Windows 콘솔
    configure_logging()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_dirs", nargs="+", type=Path, help="심판 판정을 마친 실행 폴더 (여러 개 가능)")
    p.add_argument("--out", type=Path, required=True, help="쓸 기준 판정 파일 (.jsonl)")
    p.add_argument("--base", type=Path, help="넓힐 기존 기준 판정 파일. 그 응답은 바꾸지 않는다")
    p.add_argument("--stage", choices=STAGES, default="dev")
    args = p.parse_args()
    s = export_standard(args.run_dirs, args.stage, args.out, base=args.base)
    logger.info(
        "기준 판정 파일 %s: 응답 %d (기존 %d · 새로 더함 %d), 종류 %s",
        s.path,
        s.total,
        s.from_base,
        s.added,
        dict(s.kinds),
    )
    if s.conflicts:
        logger.warning("응답이 갈려 하나를 고른 요청 %d건 (문항 %s)", len(s.conflicts), sorted(set(s.conflicts)))
    logger.info(
        "SHA-256 %s. 팀 기준으로 쓰려면 settings.STANDARD_SHA256[%r] 를 이 값으로 바꿔 커밋하고, 파일을 팀원에게 보낸다",
        file_sha256(s.path),
        args.stage,
    )


if __name__ == "__main__":
    main()
