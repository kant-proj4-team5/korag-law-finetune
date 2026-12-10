"""비교표의 '질문 유형별' 집계에 쓰는 {stage}_question_types.json (문항 id → 질문 유형)을 만든다.

계약의 QAItem 에는 질문 유형이 없어서, 데이터 모듈의 골든데이터셋(question_type 칸)에서 실행 결과의 문항 id 로 찾아 붙인다.
골든데이터셋은 저장소에 올리지 않고 따로 받아 artifacts/golden_dataset/qa/ 에 둔다 (팀 결정 2026-12-07).
읽는 파일: <골든 폴더>/<폴더>/law_golden_dataset_<분할>*.jsonl (dev → dev, final → val).

저장소 루트에서 실행한다. 결과 폴더는 ARTIFACTS_DIR 로 고른다 (그 안의 eval/ 에 실행 결과가 있어야 한다).

  uv run python -m evaluation.question_types --stage dev
  $env:ARTIFACTS_DIR = "artifacts/colab_results/<실행 폴더>"; uv run python -m evaluation.question_types --stage dev
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

from common.errors import DataValidationError
from common.types import Stage
from evaluation.files import question_types_path, write_json
from evaluation.run.runner import load_runs
from evaluation.settings import STAGES

logger = logging.getLogger(__name__)

QA_DIR = Path("artifacts/golden_dataset/qa")
"""따로 받은 골든데이터셋 폴더 (저장소 루트 기준). ARTIFACTS_DIR 을 따르지 않는다: 이 명령은 ARTIFACTS_DIR 을 실행 폴더로 바꿔 놓고 돈다."""
GOLDEN_FOLDER: dict[str, str] = {"dev": "dev", "final": "val"}
"""평가 단계 → 골든데이터셋 폴더 · 파일 이름 뒤 (데이터 모듈 korag.py 의 분할과 같다)."""


def golden_files(stage: Stage, qa_dir: Path = QA_DIR) -> list[Path]:
    """그 단계의 골든데이터셋 파일 (추가 파일 law_golden_dataset_<분할>_xxx.jsonl 포함, 이름 순)."""
    folder = GOLDEN_FOLDER[stage]
    files = sorted((qa_dir / folder).glob(f"law_golden_dataset_{folder}*.jsonl"))
    if not files:
        raise FileNotFoundError(
            f"골든데이터셋이 없습니다: {qa_dir / folder} (따로 받은 골든데이터셋을 {QA_DIR} 에 두고 저장소 루트에서 실행하세요)"
        )
    return files


def read_question_types(files: Iterable[Path]) -> dict[str, str]:
    """골든데이터셋의 문항 id → 질문 유형."""
    types: dict[str, str] = {}
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                types[row["id"]] = row["question_type"]
    return types


def build_question_types(qids: Sequence[str], types: dict[str, str]) -> dict[str, str]:
    """실행 결과의 문항 순서대로 질문 유형을 붙인다.

    Raises:
      DataValidationError: 골든데이터셋에 없는 문항이 있을 때 (유형을 지어내지 않는다).
    """
    if missing := [q for q in qids if q not in types]:
        raise DataValidationError(f"골든데이터셋에 질문 유형이 없는 문항 {len(missing)}개: {missing[:5]}")
    return {q: types[q] for q in qids}


def write_question_types(stage: Stage, qa_dir: Path = QA_DIR) -> Path:
    """실행 결과의 문항으로 {stage}_question_types.json 을 쓰고 그 경로를 돌려준다."""
    runs = load_runs(stage)
    qids = [r.qid for r in next(iter(runs.values()))]
    out = build_question_types(qids, read_question_types(golden_files(stage, qa_dir)))
    path = question_types_path(stage)
    write_json(path, out)
    return path


def main() -> None:
    """커맨드라인 진입점."""
    sys.stdout.reconfigure(encoding="utf-8")  # 한글 Windows 콘솔
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stage", choices=STAGES, required=True)
    p.add_argument("--qa-dir", type=Path, default=QA_DIR, help=f"골든데이터셋 폴더 (기본: {QA_DIR})")
    args = p.parse_args()
    path = write_question_types(args.stage, args.qa_dir)
    counts: dict[str, int] = {}
    for t in json.loads(path.read_text(encoding="utf-8")).values():
        counts[t] = counts.get(t, 0) + 1
    logger.info("%s: %d문항 %s", path, sum(counts.values()), counts)


if __name__ == "__main__":
    main()
