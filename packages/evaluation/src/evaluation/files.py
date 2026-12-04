"""평가 산출물(artifacts/eval/)의 경로와 읽기 · 쓰기. 다른 파일은 경로 문자열을 직접 만들지 않는다.

파일
- checks.json                   데이터 분리 검사 결과
- {stage}_{version}.jsonl       실행 결과 (문항당 한 줄, record.RunRecord)
- {stage}_{version}.meta.json   실행 기록 (시각 · 문항 목록 해시 · 검색 설정 · 모델명)
- {stage}_{version}.env.json    실행 환경 (GPU · 라이브러리 버전 · 생성 설정 · 기본 모델). Colab 노트북이 쓴다
- {stage}_question_types.json  문항 id → 질문 유형 (선택). 있으면 비교표에 질문 유형별 집계가 나온다
- final_contexts.jsonl          최종 문항 검색 결과 (처음 한 번 검색해 모든 버전이 같이 쓴다)
- judge_{stage}_plan.json       판정 계획
- judge_{stage}_applies.csv     해당 기준 시트 (모델 답을 보기 전에 채운다)
- judge_{stage}_j1.csv ...      판정자별 시트
- judge_{stage}_key.csv         대응표 (판정이 끝날 때까지 판정자가 보지 않는다)
- judge_{stage}_consensus.csv   겹쳐 판정이 다른 칸과 합의값
- judge_{stage}.csv             가림을 푼 판정 (app/deliverables.py 가 읽는다)
- report_{stage}.md             비교표
"""

from __future__ import annotations

import csv
import io
import json
import logging
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

from common.errors import DataValidationError
from common.io import artifacts_dir
from common.types import Stage
from evaluation.record import RunRecord

logger = logging.getLogger(__name__)

Runs = Mapping[str, list[RunRecord]]
"""버전 → 실행 결과 행 목록."""


# ---------- 경로 ----------


def run_path(stage: Stage, version: str) -> Path:
    """한 버전의 실행 결과 파일 (문항당 한 줄)."""
    return artifacts_dir("eval", f"{stage}_{version}.jsonl")


def meta_path(stage: Stage, version: str) -> Path:
    """실행 기록 (언제 · 어떤 문항 목록 · 어떤 검색 설정 · 어떤 모델명으로 돌렸는지)."""
    return artifacts_dir("eval", f"{stage}_{version}.meta.json")


def env_path(stage: Stage, version: str) -> Path:
    """실행 환경 기록. 버전끼리 같은 환경에서 돌렸는지 확인하는 데 쓴다 (로컬 eval-run 은 쓰지 않는다)."""
    return artifacts_dir("eval", f"{stage}_{version}.env.json")


def checks_path() -> Path:
    """데이터 분리 검사 결과."""
    return artifacts_dir("eval", "checks.json")


def contexts_path() -> Path:
    """최종 문항의 검색 결과."""
    return artifacts_dir("eval", "final_contexts.jsonl")


def question_types_path(stage: Stage) -> Path:
    """문항 id → 질문 유형 (선택 파일). 계약의 QAItem 에 질문 유형이 없어 골든데이터셋에서 따로 만든다."""
    return artifacts_dir("eval", f"{stage}_question_types.json")


def plan_path(stage: Stage) -> Path:
    """판정 계획 파일."""
    return artifacts_dir("eval", f"judge_{stage}_plan.json")


def applies_path(stage: Stage) -> Path:
    """해당 기준 시트 (문항마다 어떤 판정 기준이 해당하는지, 모델 답을 보기 전에 채운다)."""
    return artifacts_dir("eval", f"judge_{stage}_applies.csv")


def applies_lock_path(stage: Stage) -> Path:
    """판정자 시트를 만들 때의 해당 기준 지문(해시). 그 뒤에 해당 기준이 바뀌었는지 확인한다."""
    return artifacts_dir("eval", f"judge_{stage}_applies.lock.json")


def key_path(stage: Stage) -> Path:
    """대응표 파일."""
    return artifacts_dir("eval", f"judge_{stage}_key.csv")


def sheet_path(stage: Stage, judge_index: int) -> Path:
    """판정자별 시트 파일 (judge_index 는 0부터)."""
    return artifacts_dir("eval", f"judge_{stage}_j{judge_index + 1}.csv")


def consensus_path(stage: Stage) -> Path:
    """겹쳐 판정 합의 파일."""
    return artifacts_dir("eval", f"judge_{stage}_consensus.csv")


def unblinded_path(stage: Stage) -> Path:
    """가림을 푼 판정 파일."""
    return artifacts_dir("eval", f"judge_{stage}.csv")


def report_path(stage: Stage) -> Path:
    """비교표 파일."""
    return artifacts_dir("eval", f"report_{stage}.md")


def now() -> str:
    """기록 파일에 적는 지금 시각 (UTC, 초 단위)."""
    return datetime.now(UTC).isoformat(timespec="seconds")


# ---------- JSON ----------


def read_json(path: Path) -> dict[str, Any]:
    """JSON 파일. 없으면 빈 dict."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_json(path: Path, obj: Mapping[str, object]) -> None:
    """JSON 파일을 쓴다 (한글 그대로, 들여쓰기 2)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def read_records(path: Path) -> list[RunRecord]:
    """실행 결과(JSONL)를 읽는다. 쓰다가 끊겨 마지막 줄이 깨졌으면 그 줄만 버린다 (이어서 실행할 때 다시 돈다).

    Raises:
      DataValidationError: 마지막이 아닌 줄이 깨져 있을 때.
    """
    if not path.exists():
        return []
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for lineno, line in enumerate(lines, start=1):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            if lineno == len(lines):
                logger.warning("%s 마지막 줄이 끝나지 않아 버립니다 (끊긴 실행)", path)
                # 깨진 줄을 파일에서도 지워 둔다. 그대로 두면 이어서 실행할 때 그 뒤에 새 줄이 붙어 파일이 계속 깨져 있다
                path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
                break
            raise DataValidationError(f"{path}:{lineno} 형식 오류: {e}") from e
    return [RunRecord.from_json(r) for r in rows]


def append_record(f: TextIO, record: RunRecord) -> None:
    """실행 결과 한 줄을 덧붙이고 바로 디스크로 내보낸다 (중간에 끊겨도 끝난 문항이 남게)."""
    f.write(json.dumps(record.to_json(), ensure_ascii=False) + "\n")
    f.flush()


# ---------- CSV ----------


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """CSV(판정 시트 · 대응표 · 합의 파일)의 머리와 행.

    UTF-8(BOM 허용)로 읽고, 한글 윈도 엑셀이 'CSV (쉼표로 분리)'로 저장해 cp949 가 됐으면 cp949 로 읽는다.

    Raises:
      DataValidationError: 두 인코딩 모두로 읽을 수 없을 때.
    """
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = path.read_text(encoding="cp949")
        except UnicodeDecodeError as e:
            raise DataValidationError(
                f"{path} 를 읽을 수 없습니다. 엑셀에서 'CSV UTF-8' 형식으로 다시 저장하세요"
            ) from e
        logger.warning("%s 는 cp949 로 저장돼 있어 cp949 로 읽었습니다 (다음에는 'CSV UTF-8' 로 저장)", path)
    reader = csv.DictReader(io.StringIO(text, newline=""))
    rows = list(reader)
    return list(reader.fieldnames or []), rows


def write_csv(path: Path, header: Sequence[str], rows: Sequence[Mapping[str, object]]) -> None:
    """CSV 를 쓴다. 엑셀에서 한글이 깨지지 않게 BOM 을 붙인다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(header))
        w.writeheader()
        w.writerows(rows)
