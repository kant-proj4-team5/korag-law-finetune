"""LLM 심판 호출: 연결 끊김 · 빈 응답을 다시 부를 수 있는 오류로 올린다."""

import http.client
import urllib.request

import pytest

from evaluation.judge import client as client_module
from evaluation.judge.client import JudgeCallError, OpenAIChatClient


def test_client_turns_dropped_connections_and_empty_content_into_retryable_errors(monkeypatch):
    client = OpenAIChatClient("m", "k", "http://judge.test")

    def dropped(*args, **kwargs):
        raise http.client.RemoteDisconnected("closed")

    monkeypatch.setattr(urllib.request, "urlopen", dropped)
    with pytest.raises(JudgeCallError, match="RemoteDisconnected"):
        client.complete([{"role": "user", "content": "x"}])
    with pytest.raises(ValueError, match="비었습니다"):
        client_module._content({"choices": [{"message": {"content": None}}]})


@pytest.mark.parametrize(
    ("model", "temperature"),
    [("gpt-4o-mini", 0), ("gpt-5.6-luna", None), ("openai/gpt-5", None), ("o3-mini", None), ("qwen3-14b", 0)],
)
def test_client_sends_temperature_only_to_models_that_accept_it(model, temperature):
    client = OpenAIChatClient(model, "k")
    body = client.body([{"role": "user", "content": "x"}])
    assert body.get("temperature") == temperature and ("temperature" in body) == (temperature is not None)
    assert client.key()["temperature"] == temperature  # 보내는 값이 바뀌면 저장된 응답을 다시 쓰지 않는다
