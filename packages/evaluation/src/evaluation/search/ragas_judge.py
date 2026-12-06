"""RAGAS 검색 지표 (보조): 문맥 재현율 · 문맥 정밀도. 심판은 `.env` 의 EVAL_JUDGE_MODEL 로 정한 모델이다 (지금 gpt-5.6-luna, OpenAI API).

선택 설치다: `uv sync --all-packages --extra ragas`. 기본 설치 · 테스트는 ragas 없이 돈다.
튜터 Endpoint 의 Qwen3-14B 는 평가 대상이라 심판으로 쓰지 않는다.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from evaluation.files import now, ragas_prompts_path
from evaluation.progress import Progress

logger = logging.getLogger(__name__)

JUDGE_CONCURRENCY = 4  # 심판 모델 동시 호출 수. 공급자의 분당 호출 한도에 걸리면 줄인다
MAX_TOKENS = 8192
"""심판 응답 한도. ragas 기본값 1024 는 GPT-5 · o 계열 추론 모델이 생각하는 토큰까지 써서 프롬프트 번역 · 판정 JSON 이 잘린다
(ragas 안내: 4096 이상). 쓴 만큼만 과금되므로 넉넉히 둔다."""

METRICS = ("context_recall", "context_precision")
"""RAGAS 지표 이름 (결과 파일 · 비교표의 열). 문맥 재현율: 참고 답 문장이 지문으로 뒷받침되는 비율,
문맥 정밀도: 참고 답에 쓸모 있는 지문이 위쪽에 온 정도 (지문마다 심판을 한 번씩 부른다)."""


@dataclass(frozen=True)
class JudgeConfig:
    """심판 설정. 키는 .env · Colab 비밀에만 둔다."""

    model: str
    """모델 문서의 Snapshots 에 있는 고정 이름을 쓴다 (같은 이름이면 같은 심판이어야 결과를 이어 쓸 수 있다)."""
    api_key: str = field(repr=False)
    base_url: str | None = None
    """OpenAI 호환 API 주소. None 이면 OpenAI."""
    language: str | None = None
    """RAGAS 프롬프트 예시를 이 언어로 바꾼다 (예: korean). None 이면 영어 기본 프롬프트."""

    @classmethod
    def from_env(cls) -> JudgeConfig:
        """EVAL_JUDGE_MODEL · EVAL_JUDGE_API_KEY (필수), EVAL_JUDGE_BASE_URL · EVAL_JUDGE_LANGUAGE (선택).

        Raises:
          ValueError: 필수 값이 비어 있을 때.
        """
        model = os.environ.get("EVAL_JUDGE_MODEL", "").strip()
        api_key = os.environ.get("EVAL_JUDGE_API_KEY", "").strip()
        if not model or not api_key:
            raise ValueError(
                "심판 모델(RAGAS · 답변 판정)에는 EVAL_JUDGE_MODEL 과 EVAL_JUDGE_API_KEY 가 필요합니다 (.env)"
            )
        return cls(
            model=model,
            api_key=api_key,
            base_url=os.environ.get("EVAL_JUDGE_BASE_URL", "").strip() or None,
            language=os.environ.get("EVAL_JUDGE_LANGUAGE", "").strip() or None,
        )


class ContextJudge(Protocol):
    """검색 비교표가 부르는 심판 계약."""

    def key(self) -> dict[str, object]:
        """심판을 알아보는 값 (모델 · 버전 · 프롬프트 해시). 같으면 저장된 점수를 이어 쓴다."""
        ...

    async def ascore(self, question: str, reference: str, contexts: Sequence[str]) -> dict[str, float | None]:
        """지표 이름(METRICS) → 점수 (0~1). 심판이 점수를 내지 못하면 None."""
        ...


@dataclass(frozen=True)
class ContextJob:
    """심판에게 보낼 문항 하나."""

    qid: str
    question: str
    reference: str
    """참고 답."""
    contexts: tuple[str, ...]
    """지문 본문 (모델에 준 순서)."""


Scores = Mapping[str, float | None]
"""지표 이름(METRICS) → 점수."""

SaveScore = Callable[[ContextJob, Scores | None, str | None], None]
"""채점이 끝난 문항 하나를 남긴다: (문항, 점수, 오류). 실패면 점수가 None 이고 오류가 차 있다."""


async def score_jobs(judge: ContextJudge, jobs: Sequence[ContextJob], save: SaveScore) -> int:
    """JUDGE_CONCURRENCY 개씩 동시에 채점하고 문항이 끝날 때마다 save 를 부른다. 심판이 실패한 문항 수를 돌려준다."""
    gate = asyncio.Semaphore(JUDGE_CONCURRENCY)
    failed = 0
    progress = Progress("RAGAS 채점", len(jobs))

    async def one(job: ContextJob) -> None:
        nonlocal failed
        try:
            async with gate:
                scores = await judge.ascore(job.question, job.reference, job.contexts)
        # 한 문항의 심판 실패로 전체를 멈추지 않는다. 실패로 남기고 다음 실행에서 다시 부른다
        except Exception as e:
            logger.exception("qid=%s RAGAS 심판 실패", job.qid)
            failed += 1
            save(job, None, f"{type(e).__name__}: {e}")
        else:
            save(job, scores, None)
        finally:
            progress.tick()

    await asyncio.gather(*(one(j) for j in jobs))
    return failed


class RagasJudge:
    """RAGAS 지표 두 개를 심판 모델(EVAL_JUDGE_MODEL)로 계산한다.

    예)
        judge = RagasJudge.from_config(JudgeConfig.from_env())
        await judge.load_prompts()          # 언어를 바꿀 때만 심판을 부른다 (처음 한 번, 파일로 저장)
        scores = await judge.ascore(질문, 참고 답, [지문 본문, ...])
    """

    def __init__(self, llm: Any, config: JudgeConfig, *, prompts_path: Path | None = None) -> None:  # noqa: ANN401  # ragas LLM 객체 (선택 설치)
        from ragas.metrics.collections import ContextPrecisionWithReference, ContextRecall  # noqa: PLC0415  # [ragas] extras

        self._llm = llm
        self._config = config
        self._prompts_path = prompts_path or ragas_prompts_path()
        self._metrics = {
            "context_recall": ContextRecall(llm=llm),
            "context_precision": ContextPrecisionWithReference(llm=llm),
        }

    @classmethod
    def from_config(cls, config: JudgeConfig) -> RagasJudge:
        """OpenAI 호환 API 클라이언트로 심판을 만든다.

        Raises:
          ImportError: ragas 를 설치하지 않았을 때.
        """
        try:
            from openai import AsyncOpenAI  # noqa: PLC0415  # [ragas] extras
            from ragas.llms import llm_factory  # noqa: PLC0415  # [ragas] extras
        except ImportError as e:
            raise ImportError("RAGAS 지표는 선택 설치다: uv sync --all-packages --extra ragas") from e
        client = AsyncOpenAI(api_key=config.api_key, base_url=config.base_url)
        return cls(llm_factory(config.model, client=client, temperature=0, max_tokens=MAX_TOKENS), config)

    async def load_prompts(self) -> None:
        """config.language 로 바꾼 프롬프트를 쓴다. 저장된 파일이 같은 언어 · ragas 버전이면 그것을, 아니면 바꿔서 저장한다.

        모든 검색 설정이 같은 프롬프트로 채점되게 하려고 파일로 남긴다 (번역은 심판이 하므로 매번 달라질 수 있다).
        """
        language = self._config.language
        if language is None:
            return
        saved = json.loads(self._prompts_path.read_text(encoding="utf-8")) if self._prompts_path.exists() else None
        if saved and saved["language"] == language and saved["ragas"] == _ragas_version():
            for name, metric in self._metrics.items():
                metric.prompt = _prompt_from_json(metric.prompt, saved["prompts"][name])
            return
        for metric in self._metrics.values():
            metric.prompt = await metric.prompt.adapt(language, self._llm)
        self._prompts_path.parent.mkdir(parents=True, exist_ok=True)
        body = {
            "language": language,
            "ragas": _ragas_version(),
            "model": self._config.model,
            "saved_at": now(),
            "prompts": {name: _prompt_to_json(m.prompt) for name, m in self._metrics.items()},
        }
        self._prompts_path.write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")

    def key(self) -> dict[str, object]:
        """심판 모델 · API 주소 · ragas 버전 · 프롬프트 해시."""
        prompts = {name: _prompt_to_json(m.prompt) for name, m in self._metrics.items()}
        digest = hashlib.sha256(json.dumps(prompts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
        return {
            "model": self._config.model,
            "base_url": self._config.base_url,
            "ragas": _ragas_version(),
            "prompts_sha256": digest,
        }

    async def ascore(self, question: str, reference: str, contexts: Sequence[str]) -> dict[str, float | None]:
        """지문 순서대로 두 지표를 계산한다. 지문이 없으면 RAGAS 가 계산하지 못하므로 부르는 쪽이 거른다."""
        recall = await self._metrics["context_recall"].ascore(
            user_input=question, retrieved_contexts=list(contexts), reference=reference
        )
        precision = await self._metrics["context_precision"].ascore(
            user_input=question, reference=reference, retrieved_contexts=list(contexts)
        )
        return {"context_recall": _number(recall.value), "context_precision": _number(precision.value)}


def _number(value: object) -> float | None:
    """RAGAS 점수 → float. 계산하지 못한 값(NaN · None)은 None."""
    if value is None:
        return None
    number = float(value)
    return None if math.isnan(number) else number


def _ragas_version() -> str:
    import ragas  # noqa: PLC0415  # [ragas] extras

    return ragas.__version__


def _prompt_to_json(prompt: Any) -> dict[str, object]:  # noqa: ANN401  # ragas 프롬프트 객체 (선택 설치)
    return {
        "instruction": prompt.instruction,
        "language": prompt.language,
        "examples": [[i.model_dump(), o.model_dump()] for i, o in prompt.examples],
    }


def _prompt_from_json(prompt: Any, body: Mapping[str, Any]) -> Any:  # noqa: ANN401  # ragas 프롬프트 객체 (선택 설치)
    loaded = copy.deepcopy(prompt)
    loaded.instruction = body["instruction"]
    loaded.language = body["language"]
    loaded.examples = [(prompt.input_model(**i), prompt.output_model(**o)) for i, o in body["examples"]]
    return loaded
