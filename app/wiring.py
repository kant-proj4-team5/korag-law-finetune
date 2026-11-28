"""모듈 조립. 모듈 구현을 아는 유일한 곳이다 (모듈끼리는 서로 import 하지 않는다).

설정은 환경변수(.env)로만 읽는다. 모듈 안의 세부 설정은 각 모듈이 자기 패키지 안에서 정한다.
  MODEL_VERSION   mock | base | sft | dpo   (기본 mock)
  LANGFUSE_ENABLED 1 | 0                    (기본 0. 시연 때는 1)
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import data
import evaluation
import generation
import retrieval
import service
from common.interfaces import DataProvider, Evaluator, Generator, QAService, Retriever, Tracer
from common.tokens import TokenCounter

from .tokenizer import get_token_counter

VERSIONS = ("mock", "base", "sft", "dpo")


def env_flag(name: str, default: str) -> bool:
    raw = os.environ.get(name, default).strip().lower()
    if raw not in ("1", "0", "true", "false"):
        raise ValueError(f"{name} 는 1/0/true/false 여야 합니다 (지금: {raw!r})")
    return raw in ("1", "true")


def model_version() -> str:
    v = os.environ.get("MODEL_VERSION", "mock").strip()
    if v not in VERSIONS:
        raise ValueError(f"MODEL_VERSION 은 {VERSIONS} 중 하나 (지금: {v!r})")
    return v


@dataclass
class App:
    data: DataProvider
    retriever: Retriever
    generator: Generator
    tracer: Tracer
    qa: QAService
    evaluator: Evaluator
    version: str


def build(token_counter: TokenCounter | None = None, *, version: str | None = None, tracing: bool | None = None,
          data_provider: DataProvider | None = None) -> App:
    count = token_counter or get_token_counter()
    version = version or model_version()
    d = data_provider or data.create_data_provider()
    r = retrieval.create_retriever(d.load_corpus())
    g = generation.create_generator(count)
    t = service.create_tracer(env_flag("LANGFUSE_ENABLED", "0") if tracing is None else tracing)
    qa = service.create_qa_service(r, g, t, version, retrieval.DEFAULT_TOP_K)
    ev = evaluation.create_evaluator(d, r, g, retrieval.DEFAULT_TOP_K)
    return App(d, r, g, t, qa, ev, version)
