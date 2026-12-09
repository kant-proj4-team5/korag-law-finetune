"""평가 실행: 고정한 평가 문항 전체를 한 버전 · 입력 조건으로 돌리고 문항마다 바로 저장한다. 저장한 결과를 읽는 함수도 여기 둔다.

지키는 것 (발제문 STEP 4·5, 8장)
- 고정 문항 전체를 실행한다. 실패한 문항도 status=error 와 이유로 남긴다 (건너뛰지 않는다)
- 정답(answer)은 모델 입력에 넣지 않는다 (결과 파일에는 판정용으로 함께 적는다)
- 끊긴 실행은 같은 명령으로 이어서 돈다. 이미 기록한 문항(실패 포함)은 다시 부르지 않는다 → 두 모델의 재시도 횟수가 같다

실행 결과 한 줄의 칸은 record.RunRecord 에 있다. 결과 파일은 실행 이름(files.run_name)마다 하나다.
입력 조건(settings.CONDITIONS)은 평가기가 아니라 데이터 제공자 · 생성기가 정한다 (지문 · 프롬프트를 바꿔 끼운 노트북).
평가기는 조건별로 결과 파일을 나누고 기록만 한다. 생성기에 넘기는 gold(프롬프트 A/B)는 단계로 정한다 (contexts.uses_gold).
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Protocol, runtime_checkable

from common.constants import MAX_NEW_TOKENS
from common.errors import DataValidationError, ProjectError
from common.interfaces import DataProvider, Generator, Retriever
from common.types import GenerationResult, Passage, QAItem, Stage
from evaluation.files import (
    Runs,
    append_record,
    meta_path,
    now,
    read_json,
    read_records,
    run_name,
    run_path,
    split_run,
    write_json,
)
from evaluation.record import Message, PassageRef, RunRecord, gold_of, has_evidence
from evaluation.run.checks import check_separation, gold_pages_in, items_hash
from evaluation.run.contexts import context_sha, prepare_contexts, search_key, sha, uses_gold
from evaluation.settings import RUN_NAMES

logger = logging.getLogger(__name__)

NO_CONTEXT = "no_context"
"""검색 결과가 없어 모델을 부르지 않은 실패 (서비스 응답 status 의 no_context 와 같은 뜻)."""
PASSAGES_REQUIRED = "passages_required"
"""지문 없이 부를 수 없는 생성기(Endpoint)가 예외 문항을 거부한 실패. NO_CONTEXT 와 따로 집계한다."""


@runtime_checkable
class OutputTokenReporter(Protocol):
    """마지막 generate() 답의 토큰 수를 알려 주는 생성기 (Colab 노트북 생성기).

    common.types.GenerationResult 에는 출력 토큰 수가 없다. 계약에 들어가기 전까지는 이 메서드가 있는 생성기만 알려 준다.
    """

    def last_output_tokens(self) -> int | None:
        """바로 전 generate() 가 만든 답의 토큰 수 (끝 표시 토큰 제외). 모르면 None.

        끝 표시 토큰 없이 MAX_NEW_TOKENS 개를 만들었으면 출력 한도에서 끊긴 것이다.
        """
        ...


@runtime_checkable
class ModelNameReporter(Protocol):
    """부를 모델의 이름을 생성 전에 알려 주는 생성기 (Colab 노트북 생성기). 이어서 실행할 때 같은 모델인지 확인한다."""

    def current_model_name(self, version: str) -> str | None:
        """이 version 으로 부를 모델의 이름 (GenerationResult.model_name 과 같은 값). 모르면 None."""
        ...


class Runner:
    """평가 문항을 한 버전 · 입력 조건으로 실행해 저장한다."""

    def __init__(self, data: DataProvider, retriever: Retriever | None, generator: Generator, top_k: int) -> None:
        self._data = data
        self._retriever = retriever
        self._generator = generator
        self._top_k = top_k

    def prompt_sha256(self, stage: Stage) -> str:
        """이 단계에서 쓰는 프롬프트 틀(지시문 · 형식)의 해시. 지문 없이 자리표시자 질문으로 만든 입력을 해시한다."""
        # 실제 질문 · 지문을 넣으면 문항마다 해시가 달라진다. 틀만 비교하려고 빈 지문과 자리표시자를 넣는다
        return sha(self._generator.build_messages("{question}", [], gold=uses_gold(stage)))

    def run(self, stage: Stage, version: str, *, condition: str | None = None) -> dict[str, object]:
        """고정 평가 문항 전체를 실행한다. 끊긴 실행이면 남은 문항만 돈다. 요약(건수)을 돌려준다.

        Args:
          stage: dev 또는 final.
          version: 생성기에 넘기는 모델 버전 (base · sft …).
          condition: 입력 조건 (settings.CONDITIONS). None 이면 기본 입력. 결과 파일 이름만 바꾼다.

        Raises:
          DataValidationError: 문서 분리가 깨졌거나, 이전 실행과 평가 문항 · 입력 · 모델이 달라 이어서 돌 수 없을 때.
        """
        name = run_name(version, condition)
        check_separation(self._data)
        items = self._data.load_eval_items(stage)
        contexts, search_errors = prepare_contexts(self._data, self._retriever, self._top_k, stage, items)
        path = run_path(stage, name)
        done = read_records(path)
        resumed = len(done)
        self._check_resumable(stage, path, done, items, contexts, self._expected_model_name(version))
        todo = items[resumed:]
        if done:
            logger.info(
                "이어서 실행: %s %s — 기록된 %d문항(실패 포함)은 건너뛰고 %d문항 실행. 처음부터 다시 돌리려면 %s 를 지운다",
                stage,
                name,
                resumed,
                len(todo),
                path,
            )
        # 이어서 실행하면 처음 시각을 둔다. 결과 파일을 지우고 처음부터 다시 돌리면 남은 meta 의 예전 시각을 쓰지 않는다
        started_at = (read_json(meta_path(stage, name)).get("started_at") if done else None) or now()
        prompt = self.prompt_sha256(stage)
        if todo:
            self._generator.warmup(version)  # 잠든 Endpoint 를 먼저 깨워 첫 문항만 503 으로 실패하지 않게 한다
        path.parent.mkdir(parents=True, exist_ok=True)
        previous_models = _model_names(done)
        # 문항마다 한 줄씩 덧붙이고 바로 디스크에 쓴다. 중간에 끊겨도 끝난 문항은 남아 이어서 돌 수 있다
        with path.open("a", encoding="utf-8", newline="\n") as f:
            for item in todo:
                record = self._run_one(stage, version, item, contexts[item.qid], search_errors.get(item.qid))
                # 생성 전에 모델명을 알 수 없는 생성기(Endpoint)는 첫 답에서 확인한다. 다른 모델이면 쓰지 않고 멈춘다
                if previous_models and record.model_name and record.model_name not in previous_models:
                    raise DataValidationError(_other_model_message(path, previous_models, record.model_name))
                record = record.with_prompt(prompt)
                append_record(f, record)
                done.append(record)
        counts = Counter(r.status for r in done)
        self._write_meta(stage, name, items, done, started_at, resumed=resumed)
        summary = {"stage": stage, "run": name, "version": version, "total": len(done), **counts, "resumed": resumed}
        logger.info("평가 결과: %s", summary)
        return summary

    def _expected_model_name(self, version: str) -> str | None:
        if isinstance(self._generator, ModelNameReporter):
            return self._generator.current_model_name(version)
        return None  # Endpoint 생성기는 답을 받아야 모델명을 안다 (run 에서 첫 답으로 확인)

    def _check_resumable(
        self,
        stage: Stage,
        path: Path,
        done: Sequence[RunRecord],
        items: Sequence[QAItem],
        contexts: Mapping[str, list[Passage]],
        model_name: str | None,
    ) -> None:
        """기록된 문항이 지금과 같은 문항 목록 · 지문 · 프롬프트 틀 · 모델로 만들어졌는지. 다르면 이어서 돌지 않는다."""
        previous_models = _model_names(done)
        # 같은 폴더에서 어댑터만 바꿔 돌리면 남은 문항이 없어 조용히 앞 모델의 답이 남는다. 그래서 먼저 확인한다
        if model_name and previous_models and previous_models != {model_name}:
            raise DataValidationError(_other_model_message(path, previous_models, model_name))
        done_qids = [r.qid for r in done]
        # 이어서 실행하려면 기록된 문항이 지금 문항 목록의 앞부분과 순서까지 같아야 한다
        if done_qids != [i.qid for i in items][: len(done_qids)]:
            raise DataValidationError(
                f"{path} 의 문항이 지금 평가 문항과 다릅니다. 평가 문항이 바뀌었다면 이 파일을 지우고 다시 실행하세요"
            )
        prompt = self.prompt_sha256(stage)
        for r in done:
            passages = contexts[r.qid]
            # 해시가 없는(None) 행은 이 검사를 넣기 전에 기록한 결과라 지문 id 비교만 한다
            same_ids = list(r.retrieved_ids) == [p.chunk_id for p in passages]
            same_context = same_ids and r.context_sha256 in (None, context_sha(passages))
            same_prompt = r.prompt_sha256 in (None, prompt)
            if not (same_context and same_prompt):
                raise DataValidationError(
                    f"{path} qid={r.qid} 는 지금과 다른 {'지문' if not same_context else '프롬프트'}으로 실행한 결과입니다. "
                    f"이어서 실행하면 두 입력이 섞입니다. 이 파일을 지우고 다시 실행하세요"
                )

    def _run_one(
        self, stage: Stage, version: str, item: QAItem, passages: list[Passage], search_error: Mapping[str, str] | None
    ) -> RunRecord:
        failed = _failed_record(stage, version, item, passages)
        # 모델을 부르지 못하는 경우(검색 실패 · 검색 결과 없음)도 건너뛰지 않고 실패로 기록한다
        if search_error:
            return replace(failed, error_code=search_error["error_code"], error=search_error["error"])
        # 근거 문서가 없는 dev 예외 문항(범위 밖 · 인젝션 · 되묻기 등)은 넣을 원문이 없어도 모델을 부른다 (거절 · 되묻기를 보는 문항)
        no_evidence_item = stage == "dev" and not has_evidence(failed.gold)
        if not passages and not no_evidence_item:
            return replace(failed, error_code=NO_CONTEXT, error="검색 결과가 없어 모델을 부르지 않았습니다")
        try:
            g = self._generator.generate(item.question, passages, version, gold=uses_gold(stage))
        except ProjectError as e:
            logger.exception("qid=%s 실패 [%s]", item.qid, e.code)
            return replace(failed, error_code=e.code, error=str(e))
        except ValueError as e:
            if passages:
                raise
            # 계약(Generator.generate)은 빈 지문을 ValueError 로 막는다. 그런 생성기(Endpoint)는 지문 없이 부를 수 없다
            return replace(failed, error_code=PASSAGES_REQUIRED, error=f"생성기가 지문 없는 입력을 받지 않습니다: {e}")
        return self._answered(failed, item, g)

    def _answered(self, failed: RunRecord, item: QAItem, g: GenerationResult) -> RunRecord:
        """실패 틀(failed)에 생성 결과를 채운 응답 성공 행."""
        output_tokens = self._output_tokens()
        return replace(
            failed,
            status="ok",
            answer=g.answer,
            model_name=g.model_name,
            messages=tuple(Message(m["role"], m["content"]) for m in g.messages),
            used_ids=tuple(p.chunk_id for p in g.used_passages),
            dropped_ids=tuple(g.dropped_passages),
            truncated_ids=tuple(g.truncated_passages),
            gold_pages_in_input=tuple(gold_pages_in(item, g.used_passages)),
            input_tokens=g.input_tokens,
            latency_ms=round(g.latency_ms, 1),
            output_tokens=output_tokens,
            # 끊긴 답도 응답으로 남겨 판정하고, 끊긴 건수는 따로 집계한다 (출력 한도 조정 요청 근거)
            hit_max_tokens=None if output_tokens is None else output_tokens >= MAX_NEW_TOKENS,
        )

    def _output_tokens(self) -> int | None:
        if isinstance(self._generator, OutputTokenReporter):
            return self._generator.last_output_tokens()
        return None  # Endpoint 생성기는 아직 알려 주지 않는다 (0 이 아니라 None)

    def _write_meta(
        self,
        stage: Stage,
        name: str,
        items: Sequence[QAItem],
        records: Sequence[RunRecord],
        started_at: str,
        *,
        resumed: int,
    ) -> None:
        version, condition = split_run(name)
        meta = {
            "stage": stage,
            "run": name,
            "version": version,
            "condition": condition,
            "eval_items_sha256": items_hash(items),
            "search": search_key(self._data, self._retriever, self._top_k) if stage == "final" else None,
            "model_names": sorted(_model_names(records)),
            "started_at": started_at,
            "finished_at": now(),
            "resumed_from": resumed,
            "counts": dict(Counter(r.status for r in records)),
        }
        write_json(meta_path(stage, name), meta)


def _model_names(records: Sequence[RunRecord]) -> set[str]:
    """기록된 답의 모델명 (응답에 실패한 행은 모델명이 없다)."""
    return {r.model_name for r in records if r.model_name}


def _other_model_message(path: Path, previous: set[str], current: str) -> str:
    return (
        f"{path} 는 다른 모델({', '.join(sorted(previous))})로 실행한 결과입니다 (지금: {current}). "
        f"이어서 실행하면 두 모델의 답이 섞입니다. 다른 결과 폴더(ARTIFACTS_DIR)에서 실행하세요"
    )


# ---------- 실행 결과 읽기 (판정 · 집계 단계가 쓴다) ----------


def _qids(records: Sequence[RunRecord]) -> list[str]:
    return [r.qid for r in records]


def _is_mock(name: str) -> bool:
    return split_run(name)[0] == "mock"


def load_runs(stage: Stage) -> dict[str, list[RunRecord]]:
    """있는 실행 결과 전부 (실행 이름 → 행). 모든 실행이 같은 문항을 같은 순서로 가졌는지 확인한다.

    실제 모델 결과가 있을 때 문항이 다른 mock 결과는 경고를 남기고 뺀다 (목업 데이터로 돌려 본 흔적).

    Raises:
      FileNotFoundError: 실행 결과가 하나도 없을 때.
      DataValidationError: 실행끼리 문항 목록이 다를 때 (끝나지 않은 실행, 평가 문항이 바뀐 뒤 실행한 버전).
    """
    runs = {n: records for n in RUN_NAMES if (records := read_records(run_path(stage, n)))}
    if not runs:
        raise FileNotFoundError(f"{stage} 실행 결과가 없습니다. 먼저 eval-run 을 실행하세요")
    real = [n for n in runs if not _is_mock(n)]
    for n in [n for n in runs if _is_mock(n)]:
        if real and _qids(runs[n]) != _qids(runs[real[0]]):
            logger.warning("%s 는 지금 평가 문항과 다른 목업 실행 결과라 빼고 봅니다", run_path(stage, n))
            del runs[n]
    ref_v, ref = next(iter(runs.items()))
    for v, records in runs.items():
        if _qids(records) != _qids(ref):
            raise DataValidationError(
                f"{v} 와 {ref_v} 의 문항 목록이 다릅니다 "
                f"(끝나지 않은 실행이 있거나, 평가 문항이 바뀐 뒤 실행한 버전이 있음)"
            )
    return runs


def judged_versions(runs: Runs) -> list[str]:
    """판정 · 비교할 실행 이름. 실제 모델 결과가 하나라도 있으면 mock 은 뺀다."""
    real = [n for n in runs if not _is_mock(n)]
    return real or list(runs)


def _failed_record(stage: Stage, version: str, item: QAItem, passages: Sequence[Passage]) -> RunRecord:
    """모델을 부르기 전에 정해지는 칸만 채운 실패 행. 응답에 성공하면 Runner._answered 가 나머지를 채운다."""
    return RunRecord(
        qid=item.qid,
        stage=stage,
        version=version,
        question=item.question,
        reference_answer=item.answer,
        gold=gold_of(item),
        retrieved_ids=tuple(p.chunk_id for p in passages),
        retrieved=tuple(PassageRef.of(p) for p in passages),
        gold_pages_retrieved=tuple(gold_pages_in(item, passages)),
        gold_pages_in_input=None,  # 모델을 부르지 못하면 입력을 알 수 없다 (0 이 아니라 None)
        context_sha256=context_sha(passages),
        status="error",
    )


def by_qid(runs: Runs, versions: Sequence[str]) -> dict[str, dict[str, RunRecord]]:
    """실행 이름 → {문항: 실행 결과 행}."""
    return {v: {r.qid: r for r in runs[v]} for v in versions}
