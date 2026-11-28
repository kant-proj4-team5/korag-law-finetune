"""산출물 경로와 JSONL 입출력. 읽을 때 스키마로 검증해서 형식이 틀린 줄이 조용히 섞이지 않게 한다."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, TypeVar

from pydantic import BaseModel, ValidationError

from .errors import DataValidationError

T = TypeVar("T", bound=BaseModel)


def artifacts_dir(*parts: str) -> Path:
    """모든 중간·최종 산출물 위치 (git 제외). ARTIFACTS_DIR 로 바꿀 수 있다 (Colab 에서는 Drive 경로)."""
    return Path(os.environ.get("ARTIFACTS_DIR", "artifacts")).resolve().joinpath(*parts)


def write_jsonl(path: Path, rows: Iterable[BaseModel | dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            obj = row.model_dump() if isinstance(row, BaseModel) else row
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path, model: type[T] | None = None, *, allow_empty: bool = False) -> list:
    if not path.exists():
        raise FileNotFoundError(f"파일이 없습니다: {path} (앞 단계를 먼저 실행했는지 확인)")
    rows = []
    with path.open(encoding="utf-8-sig") as f:  # -sig: 메모장 등이 붙인 BOM 허용
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                rows.append(model.model_validate(obj) if model else obj)
            except (json.JSONDecodeError, ValidationError) as e:
                raise DataValidationError(f"{path}:{lineno} 형식 오류: {e}") from e
    if not rows and not allow_empty:
        raise DataValidationError(f"빈 파일입니다: {path}")
    return rows
