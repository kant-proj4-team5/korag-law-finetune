"""LLM 심판 호출: OpenAI 호환 /chat/completions 클라이언트와 그 계약.

다시 부르기 · 응답 저장은 judge/llm.py 가 한다. 여기서는 한 번 부르고 실패를 다시 부를 수 있는 오류로 올린다.
"""

from __future__ import annotations

import http.client
import json
import re
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from typing import Protocol

from evaluation.search.ragas_judge import JudgeConfig

TIMEOUT_SEC = 120
DEFAULT_BASE_URL = "https://api.openai.com/v1"
REASONING_MODEL = re.compile(r"^(o\d+|gpt-([5-9]|\d{2,}))(\b|[.-])", re.IGNORECASE)
"""temperature 를 바꿀 수 없는 추론 모델 (o 계열 · GPT-5 이후). RAGAS 의 llm_factory 와 같은 구분이다."""


class JudgeCallError(RuntimeError):
    """심판 호출 실패 (HTTP 오류 · 연결 끊김 · 시간 초과). 다시 부를 수 있다."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after
        """서버가 Retry-After 로 알려 준 대기 시간(초). 없으면 None."""


class ChatClient(Protocol):
    """심판 판정이 부르는 채팅 호출 계약."""

    def key(self) -> dict[str, object]:
        """심판을 알아보는 값 (모델 · API 주소). 응답 저장 해시에 들어간다."""
        ...

    def complete(self, messages: Sequence[Mapping[str, str]]) -> str:
        """메시지를 보내고 응답 본문을 돌려준다."""
        ...


class OpenAIChatClient:
    """OpenAI 호환 /chat/completions 를 표준 라이브러리로 부른다 (temperature 0, 추론 모델은 모델 기본값)."""

    def __init__(self, model: str, api_key: str, base_url: str | None = None, *, timeout: float = TIMEOUT_SEC) -> None:
        self._model = model
        self._api_key = api_key
        self._base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self._timeout = timeout
        # 추론 모델은 temperature 를 보내면 400 으로 거절하므로 보내지 않는다
        self._temperature = None if REASONING_MODEL.match(model.rsplit("/", 1)[-1]) else 0

    @classmethod
    def from_env(cls) -> OpenAIChatClient:
        """EVAL_JUDGE_MODEL · EVAL_JUDGE_API_KEY · EVAL_JUDGE_BASE_URL 로 만든다 (RAGAS 심판과 같은 값).

        Raises:
          ValueError: 필수 값이 비어 있을 때.
        """
        config = JudgeConfig.from_env()
        return cls(config.model, config.api_key, config.base_url)

    def key(self) -> dict[str, object]:
        """모델 이름 · API 주소 · temperature (None 이면 보내지 않음)."""
        return {"model": self._model, "base_url": self._base_url, "temperature": self._temperature}

    def body(self, messages: Sequence[Mapping[str, str]]) -> dict[str, object]:
        """요청 본문."""
        body: dict[str, object] = {"model": self._model, "messages": list(messages)}
        if self._temperature is not None:
            body["temperature"] = self._temperature
        return body

    def complete(self, messages: Sequence[Mapping[str, str]]) -> str:
        """응답 본문.

        Raises:
          JudgeCallError: HTTP 오류 · 연결 끊김 · 시간 초과.
          ValueError: 응답 모양이 다르거나 본문이 비었을 때 (거절 · 도구 호출 응답).
        """
        request = urllib.request.Request(  # noqa: S310  # 주소는 설정값(EVAL_JUDGE_BASE_URL)이다
            f"{self._base_url}/chat/completions",
            data=json.dumps(self.body(messages)).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._api_key}"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:  # noqa: S310
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as e:  # URLError(OSError) 의 하위 클래스라 먼저 잡는다
            raise JudgeCallError(
                f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:200]}", retry_after=_retry_after(e)
            ) from e
        except (OSError, http.client.HTTPException) as e:  # URLError · 시간 초과 · 연결 끊김 · 응답 중간 끊김
            raise JudgeCallError(f"연결 실패: {type(e).__name__}: {e}") from e
        return _content(data)


def _retry_after(error: urllib.error.HTTPError) -> float | None:
    """Retry-After 헤더(초). 없거나 숫자가 아니면 None."""
    try:
        return float(error.headers.get("Retry-After", ""))
    except (TypeError, ValueError):
        return None


def _content(data: object) -> str:
    """응답 JSON 에서 답 본문을 꺼낸다.

    Raises:
      ValueError: 모양이 다르거나 본문이 비었을 때.
    """
    try:
        content = data["choices"][0]["message"]["content"]  # type: ignore[index]  # 모양이 다르면 아래에서 잡는다
    except (KeyError, IndexError, TypeError) as e:
        raise ValueError(f"응답 모양이 다릅니다: {e!r}") from e
    if not isinstance(content, str) or not content.strip():
        raise ValueError("응답 본문이 비었습니다 (거절 · 도구 호출 응답)")
    return content
