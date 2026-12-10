"""모델에 줄 지문 준비.

- dev: 검색하지 않고 문항의 지정 원문(근거 페이지)을 그대로 넣는다. 생성기에 gold=True(프롬프트 A)로 보낸다
- final: 처음 실행한 버전이 질문만으로 검색해 final_contexts.jsonl 에 저장하고, 다음 버전은 그 파일을 쓴다
  (발제: 문항당 검색 1회, 두 모델에 같은 지문을 같은 순서로). 검색 설정이 바뀌었으면 예전 결과를 쓰지 않고 멈춘다
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from common.errors import DataValidationError, ProjectError
from common.interfaces import DataProvider, Retriever
from common.io import read_jsonl, write_jsonl
from common.types import Passage, QAItem, Stage
from evaluation.files import contexts_path

logger = logging.getLogger(__name__)

RETRIEVAL_ENV_PREFIX = "RETRIEVAL_"
"""검색 모듈의 .env 옵션 이름 앞부분. 이 이름으로 시작하는 환경변수를 모두 검색 설정에 남긴다."""
RETRIEVAL_OPTIONS = ("RETRIEVAL_VECTOR", "RETRIEVAL_RERANK")
"""비워 두어도 늘 남기는 옵션 (검색 모듈 retrieval/__init__.py 의 VECTOR_ENV · RERANK_ENV, 2026-12-03)."""
_TRUE, _FALSE = ("true", "1", "on", "yes"), ("false", "0", "off", "no", "")
"""검색 모듈이 true · false 로 읽는 값. 같은 뜻을 같은 값으로 남겨 '비움'과 'false' 를 다른 설정으로 보지 않는다."""


def sha(obj: object) -> str:
    """JSON 으로 바꿀 수 있는 값의 해시 (키 순서와 상관없이 같은 값이면 같다)."""
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def context_sha(passages: Sequence[Passage]) -> str:
    """지문 id · 위치 · 본문의 해시. id 가 같아도 본문이 바뀌면 달라진다."""
    return sha([[p.chunk_id, p.doc_id, p.page, p.text] for p in passages])


def retrieval_options() -> dict[str, str]:
    """검색 모듈의 .env 옵션 (RETRIEVAL_* 환경변수, 이름순). true · false 로 읽히는 값은 그 값으로 바꿔 적는다."""
    names = sorted({*RETRIEVAL_OPTIONS, *(k for k in os.environ if k.startswith(RETRIEVAL_ENV_PREFIX))})
    out: dict[str, str] = {}
    for name in names:
        value = os.environ.get(name, "").strip().lower()
        out[name] = "true" if value in _TRUE else "false" if value in _FALSE else value
    return out


def search_key(data: DataProvider, retriever: Retriever | None, top_k: int) -> dict[str, object]:
    """어떤 검색기 · 검색 옵션 · 코퍼스 · top_k 로 만든 지문인지. 실행 기록(meta)과 비교표에 남고, 바뀌면 예전 검색 결과를 쓰지 않는다.

    검색 모듈 안의 청크 파일 · 모델 이름은 여기에 없다. 그것만 바꿨다면 final_contexts.jsonl 을 직접 지워야 한다.
    """
    h = hashlib.sha256()
    for p in data.load_corpus():
        h.update(f"{p.doc_id}|{p.page}|{p.text}".encode())
    return {
        "retriever": type(retriever).__name__,
        "options": retrieval_options(),
        "corpus_sha256": h.hexdigest()[:16],
        "top_k": top_k,
    }


def uses_gold(stage: Stage) -> bool:
    """이 단계의 지문을 생성기에 gold=True(프롬프트 A)로 보내는지.

    dev 지문은 DataProvider.gold_passages(지정 원문 쪽)라 A, final 지문은 검색 결과라 B 다 (common.interfaces.Generator).
    """
    return stage == "dev"


def prepare_contexts(
    data: DataProvider, retriever: Retriever | None, top_k: int, stage: Stage, items: Sequence[QAItem]
) -> tuple[dict[str, list[Passage]], dict[str, dict[str, str]]]:
    """문항별 모델에 줄 지문과 검색 실패 기록.

    Returns:
      (문항 → 지문, 문항 → {"error_code", "error"}). 검색에 실패한 문항은 지문이 빈 목록이고 실패 기록이 있다.
      실패도 저장하므로 모든 버전이 같은 실패를 받는다.

    Raises:
      DataValidationError: 저장된 검색 결과가 다른 평가 문항 · 검색 설정으로 만들어졌거나, final 인데 검색기가 없을 때.
    """
    if uses_gold(stage):  # 개발 문항은 검색하지 않고 정답 근거 페이지(지정 원문)를 그대로 넣는다
        return {i.qid: data.gold_passages(i) for i in items}, {}
    path = contexts_path()
    key = search_key(data, retriever, top_k)
    if path.exists():  # 다른 버전이 먼저 검색해 둔 결과를 쓴다
        return read_saved(path, items, key, hint="이 파일과 final_*.jsonl 을 지우고 모든 버전을 다시 실행하세요")
    if retriever is None:
        raise DataValidationError("final 평가에는 검색기가 필요합니다")
    return search_once(retriever, top_k, items, key, path)


def read_saved(
    path: Path, items: Sequence[QAItem], key: Mapping[str, object] | None, *, hint: str
) -> tuple[dict[str, list[Passage]], dict[str, dict[str, str]]]:
    """저장된 검색 결과 (문항 → 지문, 문항 → 실패 기록). key 가 None 이면 검색 설정은 맞춰 보지 않는다.

    Raises:
      DataValidationError: 다른 평가 문항이나 검색 설정으로 만든 파일일 때. hint 는 그때 할 일이다.
    """
    rows = read_jsonl(path)  # 빈 파일이면 common.io.read_jsonl 이 DataValidationError 를 낸다
    if [r["qid"] for r in rows] != [i.qid for i in items] or (
        key is not None and any(r.get("search") != key for r in rows)
    ):
        raise DataValidationError(
            f"{path} 는 다른 평가 문항이나 검색 설정({rows[0].get('search')})으로 만들었습니다. 지금: {key}. "
            f"검색기를 바꿨다면 {hint}"
        )
    ctx = {r["qid"]: [Passage(**p) for p in r["passages"]] for r in rows}
    errors = {r["qid"]: r["retrieval_error"] for r in rows if r.get("retrieval_error")}
    return ctx, errors


def search_once(
    retriever: Retriever, top_k: int, items: Sequence[QAItem], key: Mapping[str, object], path: Path
) -> tuple[dict[str, list[Passage]], dict[str, dict[str, str]]]:
    """문항마다 질문만으로 한 번 검색해 path 에 저장하고 (문항 → 지문, 문항 → 실패 기록)을 돌려준다."""
    ctx: dict[str, list[Passage]] = {}
    errors: dict[str, dict[str, str]] = {}
    for i in items:
        try:
            ctx[i.qid] = retriever.retrieve(i.question, top_k)  # 질문만으로 검색
        except ProjectError as e:  # 한 문항의 검색 실패로 전체를 멈추지 않는다. 실패로 기록한다
            logger.exception("qid=%s 검색 실패 [%s]", i.qid, e.code)
            ctx[i.qid], errors[i.qid] = [], {"error_code": e.code, "error": str(e)}
    rows = [
        {"qid": q, "search": dict(key), "passages": [p.model_dump() for p in ps], "retrieval_error": errors.get(q)}
        for q, ps in ctx.items()
    ]
    write_jsonl(path, rows)
    return ctx, errors
