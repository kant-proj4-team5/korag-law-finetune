"""평가 산출물(artifacts/eval/)의 경로와 읽기 · 쓰기. 다른 파일은 경로 문자열을 직접 만들지 않는다.

파일
- checks.json                   데이터 분리 검사 결과
- {stage}_{run}.jsonl           실행 결과 (문항당 한 줄, record.RunRecord). run 은 실행 이름 (base · sft · base_pdf …)
- {stage}_{run}.meta.json       실행 기록 (시각 · 문항 목록 해시 · 검색 설정 · 모델명 · 입력 조건)
- {stage}_{run}.env.json        실행 환경 (GPU · 라이브러리 버전 · 생성 설정 · 기본 모델). Colab 노트북이 쓴다
- {stage}_{run}.ragas.jsonl     실행 입력 지문의 RAGAS 점수 (선택, report/ragas_inputs.py). 있으면 비교표에 보조 표가 나온다
- {stage}_question_types.json  문항 id → 질문 유형 (선택). 있으면 비교표에 질문 유형별 집계가 나온다
- final_contexts.jsonl          최종 문항 검색 결과 (처음 한 번 검색해 모든 버전이 같이 쓴다)
- judge_{stage}_plan.json       판정 계획
- judge_{stage}_applies.csv     해당 기준 시트 (모델 답을 보기 전에 채운다)
- judge_{stage}_j1.csv ...      판정자별 시트
- judge_{stage}_key.csv         대응표 (판정이 끝날 때까지 판정자가 보지 않는다)
- judge_{stage}_consensus.csv   겹쳐 판정이 다른 칸과 합의값
- judge_{stage}_llm.csv         LLM 심판 판정 시트 (심판 값 + 사람 검수 칸). 있으면 비교표가 판정자 시트 대신 쓴다
- judge_{stage}_llm.jsonl       심판 응답 저장 (요청 해시 → 응답, 같은 요청은 다시 부르지 않는다)
- judge_{stage}_llm.json        심판 정보 · 검수 문항 (한 번 고르면 바꾸지 않는다)
- judge_{stage}.csv             가림을 푼 판정 (app/deliverables.py 가 읽는다)
- report_{stage}.md             비교표
- report_{stage}.html           한 페이지 보고서 (비교표 집계 + 문항별 답 · 판정 · RAGAS, report/html.py)
- search/{name}.jsonl           검색 설정 하나의 최종 문항 검색 결과 (검색 비교용, final_contexts.jsonl 과 같은 모양)
- search/{name}.ragas.jsonl     그 검색 결과의 RAGAS 점수 (문항당 한 줄, 같은 심판이면 이어서 쓴다)
- search/ragas_prompts.json     언어를 바꾼 RAGAS 프롬프트 (모든 검색 설정이 같은 프롬프트를 쓰도록 저장)
- report_search.md              검색 비교표 (보조)
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

from common.errors import DataValidationError
from common.io import artifacts_dir
from common.types import Stage
from evaluation.record import RunRecord
from evaluation.settings import CONDITIONS, RUN_TITLES

logger = logging.getLogger(__name__)

Runs = Mapping[str, list[RunRecord]]
"""실행 이름 → 실행 결과 행 목록."""


# ---------- 실행 이름 ----------


def run_name(version: str, condition: str | None = None) -> str:
    """결과 파일 이름에 쓰는 실행 이름. 기본 입력이면 버전 그대로, 다른 입력 조건이면 {버전}_{조건}.

    Raises:
      ValueError: settings.CONDITIONS 에 없는 입력 조건일 때.
    """
    if condition is None:
        return version
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {sorted(CONDITIONS)}, got {condition=}")
    return f"{version}_{condition}"


def split_run(name: str) -> tuple[str, str | None]:
    """실행 이름 → (버전, 입력 조건). 기본 입력이면 조건은 None."""
    version, _, condition = name.rpartition("_")
    if version and condition in CONDITIONS:
        return version, condition
    return name, None


def run_title(name: str) -> str:
    """보고서에 보이는 실행 이름 (settings.RUN_TITLES). 없으면 실행 이름 그대로."""
    return RUN_TITLES.get(name, name)


# ---------- 경로 ----------


def file_sha256(path: Path) -> str:
    """파일 내용의 SHA-256 (16진수). 팀 기준 판정 파일이 맞는지 볼 때 쓴다."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_file_name(stage: Stage, run: str) -> str:
    """한 실행의 결과 파일 이름. 실행 폴더를 ARTIFACTS_DIR 로 정하기 전에 찾을 때도 쓴다."""
    return f"{stage}_{run}.jsonl"


def run_path(stage: Stage, run: str) -> Path:
    """한 실행의 결과 파일 (문항당 한 줄). run 은 실행 이름 (run_name)."""
    return artifacts_dir("eval", run_file_name(stage, run))


def meta_path(stage: Stage, run: str) -> Path:
    """실행 기록 (언제 · 어떤 문항 목록 · 어떤 검색 설정 · 어떤 모델명 · 어떤 입력 조건으로 돌렸는지)."""
    return artifacts_dir("eval", f"{stage}_{run}.meta.json")


def env_path(stage: Stage, run: str) -> Path:
    """실행 환경 기록. 실행끼리 같은 환경에서 돌렸는지 확인하는 데 쓴다 (로컬 eval-run 은 쓰지 않는다)."""
    return artifacts_dir("eval", f"{stage}_{run}.env.json")


def ragas_run_path(stage: Stage, run: str) -> Path:
    """한 실행의 입력 지문 RAGAS 점수 파일 (문항당 한 줄씩 덧붙인다)."""
    return artifacts_dir("eval", f"{stage}_{run}.ragas.jsonl")


def checks_path() -> Path:
    """데이터 분리 검사 결과."""
    return artifacts_dir("eval", "checks.json")


def contexts_path() -> Path:
    """최종 문항의 검색 결과."""
    return artifacts_dir("eval", "final_contexts.jsonl")


_SEARCH_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")


def search_path(name: str) -> Path:
    """검색 설정 하나의 최종 문항 검색 결과. name 은 영어 소문자 · 숫자 · _ · - (예: bm25, bm25_vector_rerank).

    Raises:
      ValueError: 이름 형식이 맞지 않을 때.
    """
    if not _SEARCH_NAME.fullmatch(name):
        raise ValueError(f"search name must match {_SEARCH_NAME.pattern}, got {name=}")
    return artifacts_dir("eval", "search", f"{name}.jsonl")


def search_names() -> list[str]:
    """검색 결과가 저장된 검색 설정 이름 (이름순)."""
    folder = artifacts_dir("eval", "search")
    return sorted(p.stem for p in folder.glob("*.jsonl") if "." not in p.stem) if folder.exists() else []


def ragas_path(name: str) -> Path:
    """검색 설정 하나의 RAGAS 점수 파일."""
    return search_path(name).with_suffix(".ragas.jsonl")


def ragas_prompts_path() -> Path:
    """언어를 바꾼 RAGAS 프롬프트 파일."""
    return artifacts_dir("eval", "search", "ragas_prompts.json")


def search_report_path() -> Path:
    """검색 비교표 파일."""
    return artifacts_dir("eval", "report_search.md")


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


def llm_sheet_path(stage: Stage) -> Path:
    """LLM 심판 판정 시트 (심판 값과 사람 검수 칸)."""
    return artifacts_dir("eval", f"judge_{stage}_llm.csv")


def llm_cache_path(stage: Stage) -> Path:
    """심판 응답 저장 파일 (문항당 줄 여러 개, 요청 해시로 찾는다)."""
    return artifacts_dir("eval", f"judge_{stage}_llm.jsonl")


def llm_meta_path(stage: Stage) -> Path:
    """심판 정보와 검수 문항 목록."""
    return artifacts_dir("eval", f"judge_{stage}_llm.json")


def unblinded_path(stage: Stage) -> Path:
    """가림을 푼 판정 파일."""
    return artifacts_dir("eval", f"judge_{stage}.csv")


def report_path(stage: Stage) -> Path:
    """비교표 파일."""
    return artifacts_dir("eval", f"report_{stage}.md")


def report_html_path(stage: Stage) -> Path:
    """한 페이지 보고서 파일."""
    return artifacts_dir("eval", f"report_{stage}.html")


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


def append_jsonl(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    """JSONL 파일 끝에 줄을 덧붙인다 (한글 그대로, 줄 끝 LF). 덧붙일 줄이 없으면 파일을 건드리지 않는다."""
    lines = [json.dumps(row, ensure_ascii=False) + "\n" for row in rows]
    if not lines:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.writelines(lines)


def replace_jsonl(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    """JSONL 파일을 통째로 바꿔 쓴다 (줄 끝 LF). 다 쓴 임시 파일로 바꾸므로 쓰다 끊겨도 원래 파일은 그대로다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8", newline="\n")
    tmp.replace(path)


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
