"""검색 설정 하나의 최종 문항 검색 결과 (search/{name}.jsonl). 문항당 한 번 검색해 저장하고 다시 검색하지 않는다."""

from __future__ import annotations

from collections.abc import Sequence

from common.interfaces import DataProvider, Retriever
from common.types import Passage, QAItem
from evaluation.files import search_path
from evaluation.run.contexts import read_saved, search_key, search_once

Contexts = tuple[dict[str, list[Passage]], dict[str, dict[str, str]]]
"""(문항 → 지문, 문항 → 검색 실패 기록)."""


def run_search(data: DataProvider, retriever: Retriever, top_k: int, name: str) -> dict[str, object]:
    """최종 문항 전체를 이 검색기로 한 번 검색해 search/{name}.jsonl 에 저장하고 요약을 돌려준다.

    같은 이름 · 같은 검색 설정으로 저장된 결과가 있으면 다시 검색하지 않는다.

    Raises:
      DataValidationError: 같은 이름으로 다른 평가 문항 · 검색 설정의 결과가 저장돼 있을 때.
    """
    items = data.load_eval_items("final")
    key = search_key(data, retriever, top_k)
    path = search_path(name)
    if path.exists():
        _, errors = read_saved(path, items, key, hint=f"다른 이름을 쓰거나 {path} 를 지우고 다시 실행하세요")
        resumed = True
    else:
        _, errors = search_once(retriever, top_k, items, key, path)
        resumed = False
    return {"name": name, "items": len(items), "failed": len(errors), "search": key, "resumed": resumed}


def load_search(name: str, items: Sequence[QAItem]) -> Contexts:
    """저장된 검색 결과. 검색 설정은 맞춰 보지 않는다 (설정마다 다른 것이 정상이다).

    Raises:
      DataValidationError: 지금 최종 문항 목록과 다른 문항으로 만든 결과일 때.
    """
    return read_saved(search_path(name), items, None, hint=f"{search_path(name)} 를 지우고 다시 검색하세요")
