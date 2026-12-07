"""Colab 노트북이 함께 쓰는 생성 · 평가 실행 코드 (code.zip 맨 위에 들어간다).

컨텍스트 노트북(A · B-1)과 파인튜닝 노트북(B-2)이 같은 코드로 답을 만들고 출력 토큰을 세야 학습 전후 비교가 공정하다.
노트북마다 복사해 두면 한쪽만 고쳤을 때 비교표의 조건 검사로는 잡히지 않으므로 이 파일 하나에 둔다.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from common.constants import MAX_INPUT_TOKENS, MAX_NEW_TOKENS
from common.errors import InputTooLongError, ModelConfigError, OutputInvalidError
from common.tokens import render_qwen3_prompt
from common.types import GenerationResult, Passage
from evaluation.files import env_path, read_records, run_name, run_path
from evaluation.report.tally import output_limit
from evaluation.run.runner import Runner
from generation.prompt import build_messages

GENERATION = {"max_new_tokens": MAX_NEW_TOKENS, "do_sample": False, "enable_thinking": False}
"""생성 설정. Endpoint 와 같다 (thinking 끔, greedy). 실행 환경 기록에 그대로 적는다."""

Build = Callable[[str, list[Passage]], list[dict]]
"""(질문, 지문) → 채팅 메시지. A 는 colab_data.build_messages_pdf, B 는 generation 의 build_messages."""


def use_dir(run_dir: Path) -> None:
    """평가 모듈이 결과를 쓸 실행 폴더를 바꾼다 (<run_dir>/eval/)."""
    os.environ["ARTIFACTS_DIR"] = str(run_dir)


class HFBackend:
    """Colab 에 올린 모델 · 토크나이저."""

    def __init__(self, model: Any, tokenizer: Any) -> None:  # noqa: ANN401  # transformers · unsloth 객체 (Colab 에서만 있다)
        self.model = model
        self.tokenizer = tokenizer

    def chat_template(self, messages: Sequence[Mapping[str, str]]) -> str:
        """토크나이저 채팅 템플릿으로 만든 프롬프트."""
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

    def count(self, prompt: str) -> int:
        """프롬프트 토큰 수."""
        return len(self.tokenizer(prompt, add_special_tokens=False).input_ids)

    def complete(self, prompt: str) -> tuple[str, str, int]:
        """(특수 토큰을 남긴 답, 답, 답 토큰 수). 토큰 수는 끝 표시 토큰을 빼고 센다 (한도에 맞춰 끝난 답을 끊김으로 세지 않게)."""
        enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=GENERATION["max_new_tokens"], do_sample=False)
        new = out[0][enc.input_ids.shape[1] :]
        raw = self.tokenizer.decode(new, skip_special_tokens=False)
        ends = {self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<|im_end|>")}
        n_out = len(new) - (1 if len(new) and new[-1].item() in ends else 0)
        return raw, self.tokenizer.decode(new, skip_special_tokens=True).strip(), n_out


class ColabGenerator:
    """모델을 직접 부르는 생성기 (common.interfaces.Generator). 출력 한도에서 끊긴 답도 돌려주고, 끊김은 평가기가 출력 토큰 수로 센다."""

    def __init__(self, backend: HFBackend, version: str, model_name: str, build: Build = build_messages) -> None:
        self._backend = backend
        self._version = version
        self._model_name = model_name
        self._build = build
        self._last: int | None = None

    def build_messages(self, question: str, passages: list[Passage], *, gold: bool = False) -> list[dict]:
        """모델에 보낼 메시지. 프롬프트는 노트북이 조건마다 끼운 build 가 정한다."""
        del gold  # 평가기는 dev 에서 gold=True 를 넘기지만, 노트북은 A · B 를 build 로 고른다 (B 지문은 gold_chunks)
        return self._build(question, passages)

    def generate(
        self, question: str, passages: list[Passage], version: str, *, gold: bool = False, callbacks: object = None
    ) -> GenerationResult:
        """답을 만든다.

        Raises:
          ModelConfigError: 다른 버전을 요청했거나 채팅 템플릿이 common 과 다를 때.
          InputTooLongError: 입력이 MAX_INPUT_TOKENS 를 넘을 때.
          OutputInvalidError: 답에 <think> 가 남았거나 빈 답일 때.
        """
        del gold, callbacks  # 프롬프트는 build 가 정한다 (build_messages 참고). Langfuse 는 서비스에서만 쓴다
        if version != self._version:
            raise ModelConfigError(f"이 노트북은 {self._version} 모델을 올렸습니다 (요청: {version})")
        self._last = None
        messages = self._build(question, passages)
        prompt = render_qwen3_prompt(messages)
        if self._backend.chat_template(messages) != prompt:
            raise ModelConfigError("토크나이저 채팅 템플릿이 common.tokens.render_qwen3_prompt 와 다릅니다")
        n_in = self._backend.count(prompt)
        if n_in > MAX_INPUT_TOKENS:
            raise InputTooLongError(f"입력 {n_in}토큰 > {MAX_INPUT_TOKENS}")
        start = time.perf_counter()
        raw, answer, n_out = self._backend.complete(prompt)
        latency_ms = (time.perf_counter() - start) * 1000
        self._last = n_out
        if "<think>" in raw or "</think>" in raw:
            raise OutputInvalidError("답에 <think> 가 남았습니다")
        if not answer:
            raise OutputInvalidError("빈 답입니다")
        return GenerationResult(
            answer=answer,
            model_version=version,
            model_name=self._model_name,
            used_passages=passages,
            messages=messages,
            input_tokens=n_in,
            latency_ms=latency_ms,
        )

    def warmup(self, version: str) -> None:
        """모델이 이미 메모리에 있어 할 일이 없다."""
        del version

    def last_output_tokens(self) -> int | None:
        """마지막 답의 출력 토큰 수 (끝 표시 토큰 제외)."""
        return self._last

    def current_model_name(self, version: str) -> str | None:
        """이 노트북이 올린 모델의 이름 (평가기가 이어서 실행할 때 같은 모델인지 확인한다)."""
        return self._model_name if version == self._version else None


def run_eval(
    data: Any,  # noqa: ANN401  # 노트북의 ColabData (common.interfaces.DataProvider 모양)
    generator: ColabGenerator,
    version: str,
    run_dir: Path,
    *,
    condition: str | None = None,
    env_info: Mapping[str, object],
) -> str:
    """한 실행(버전 · 입력 조건)을 평가하고 실행 환경 기록을 남긴다. 결과는 <run_dir>/eval/dev_<실행 이름>.jsonl.

    Args:
      data: 개발 문항과 지문을 주는 데이터 provider.
      generator: 이 실행의 생성기.
      version: 모델 버전 (base · sft).
      run_dir: 실행 폴더.
      condition: 입력 조건 (A 는 "pdf", B 는 None).
      env_info: 실행 환경 기록에 더 적을 값 (기본 모델 · LIMIT · GPU · 패키지 · 노트북 · STAMP · prepare_info).

    Returns:
      실행 요약 한 줄 (끊김 · 출력 토큰).
    """
    use_dir(run_dir)
    name = run_name(version, condition)
    summary = Runner(data, None, generator, 0).run("dev", version, condition=condition)
    info = {
        "run": name,
        "version": version,
        "condition": condition,
        "model_name": generator.current_model_name(version),
        "generation": GENERATION,
        **env_info,
        "run_id": run_dir.name,
    }
    env_path("dev", name).write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    s = output_limit(read_records(run_path("dev", name)))
    return f"{name} {summary} · 끊김 {s.hit} / {s.known} · 출력 토큰 중앙값 {s.median_tokens} · 최대 {s.longest_tokens}"


def show_template(label: str, build: Build, tokenizer: Any, question: str, passages: list[Passage]) -> str:  # noqa: ANN401  # transformers 토크나이저
    """첫 문항 입력이 토크나이저 채팅 템플릿과 같은지 · 몇 토큰인지 한 줄로."""
    msgs = build(question, passages)
    prompt = render_qwen3_prompt(msgs)
    same = HFBackend(None, tokenizer).chat_template(msgs) == prompt
    return f"{label}: 채팅 템플릿 같음 {same} · 첫 문항 입력 {len(tokenizer(prompt, add_special_tokens=False).input_ids)}토큰"


DROP_PREFIXES = (("입력", "입력 + 출력 한도 초과"), ("답변 토큰", "답이 출력 한도 초과"))
"""generation.finetune.checks 의 CheckError 문구 앞부분 → 학습 문항에서 뺀 이유."""


def drop_reason(error: Exception) -> str:
    """학습 · val 문항을 뺀 이유. 문구가 바뀌어 모르는 오류면 원래 문구를 남긴다 (길이 초과가 '형식 오류'에 묻히지 않게)."""
    msg = str(error)
    for prefix, reason in DROP_PREFIXES:
        if msg.startswith(prefix):
            return reason
    return f"기타: {msg[:80]}"
