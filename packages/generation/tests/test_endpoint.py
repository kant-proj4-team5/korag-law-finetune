"""Endpoint 호출부 테스트. 실제 서버 대신 httpx.MockTransport 로 응답을 흉내 낸다."""

import json

import httpx
import pytest

from common.constants import MAX_NEW_TOKENS
from common.errors import (
    InputTooLongError,
    ModelCallError,
    ModelConfigError,
    ModelNotReadyError,
    ModelTimeoutError,
    OutputInvalidError,
)
from common.types import Passage
from generation import create_generator, endpoint

MSGS = [{"role": "system", "content": "지시문"}, {"role": "user", "content": "본문:\n...\n\n질문: q"}]


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setenv("BASE_ENDPOINT_URL", "https://example.endpoints.test/")
    monkeypatch.setenv("BASE_MODEL_NAME", "qwen3-14b-base")
    for k in ("SFT_ENDPOINT_URL", "SFT_MODEL_NAME"):
        monkeypatch.delenv(k, raising=False)


def _completion(content="답변입니다.", finish="stop", model="qwen3-14b-base"):
    return {"id": "x", "object": "chat.completion", "created": 0, "model": model,
            "choices": [{"index": 0, "finish_reason": finish, "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}}


def _serve(monkeypatch, handler):
    """handler(request) -> httpx.Response. 받은 요청을 list 로 돌려준다."""
    seen = []

    def wrapped(request):
        seen.append(request)
        return handler(request)

    monkeypatch.setattr(endpoint, "_http_client", lambda: httpx.Client(transport=httpx.MockTransport(wrapped)))
    return seen


def test_request_matches_tutor_example(env, monkeypatch):
    seen = _serve(monkeypatch, lambda r: httpx.Response(200, json=_completion()))
    answer, model = endpoint.call_endpoint("base", MSGS)
    assert (answer, model) == ("답변입니다.", "qwen3-14b-base")
    req = seen[0]
    assert str(req.url) == "https://example.endpoints.test/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer hf_test"
    body = json.loads(req.content)
    assert body["model"] == "qwen3-14b-base"
    assert body["messages"] == [{"role": "system", "content": "지시문"}, {"role": "user", "content": MSGS[1]["content"]}]
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert (body["max_tokens"], body["temperature"], body["top_p"], body["top_k"], body["repetition_penalty"], body["seed"]) \
        == (MAX_NEW_TOKENS, 0.0, 1.0, -1, 1.0, 42)
    assert "max_completion_tokens" not in body  # 튜터 예제와 같은 이름(max_tokens)만 보낸다


def test_config_values_are_trimmed(env, monkeypatch):
    """복사할 때 붙은 앞뒤 공백 · 줄바꿈은 지운다 (줄바꿈이 남으면 HTTP 헤더를 만들 수 없다). 주소 끝 /v1 은 한 번만 붙인다."""
    monkeypatch.setenv("HF_TOKEN", " hf_test\r\n")
    monkeypatch.setenv("BASE_ENDPOINT_URL", "https://example.endpoints.test/v1/\n")
    seen = _serve(monkeypatch, lambda r: httpx.Response(200, json=_completion()))
    endpoint.call_endpoint("base", MSGS)
    assert str(seen[0].url) == "https://example.endpoints.test/v1/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer hf_test"


def test_missing_config_names_the_variable(monkeypatch):
    monkeypatch.delenv("SFT_ENDPOINT_URL", raising=False)
    monkeypatch.setenv("SFT_MODEL_NAME", "team05-sft")
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    with pytest.raises(ModelConfigError, match="SFT_ENDPOINT_URL"):
        endpoint.call_endpoint("sft", MSGS)
    with pytest.raises(ModelConfigError, match="version"):
        endpoint.call_endpoint("mock", MSGS)


@pytest.mark.parametrize("status, err", [
    (503, ModelNotReadyError), (429, ModelNotReadyError), (409, ModelNotReadyError),
    (413, InputTooLongError), (403, ModelCallError), (400, ModelCallError), (500, ModelCallError),
])
def test_status_codes_map_to_team_errors(env, monkeypatch, status, err):
    seen = _serve(monkeypatch, lambda r: httpx.Response(status, json={"error": {"message": "서버 메시지"}}))
    with pytest.raises(err, match=str(status)):
        endpoint.call_endpoint("base", MSGS)
    assert len(seen) == 1  # 몰래 재시도하지 않는다


def test_timeout_and_connection_errors(env, monkeypatch):
    def timeout(r):
        raise httpx.ReadTimeout("느림", request=r)

    _serve(monkeypatch, timeout)
    with pytest.raises(ModelTimeoutError):
        endpoint.call_endpoint("base", MSGS)

    def refused(r):
        raise httpx.ConnectError("연결 거부", request=r)

    _serve(monkeypatch, refused)
    with pytest.raises(ModelCallError, match="연결 실패"):
        endpoint.call_endpoint("base", MSGS)


@pytest.mark.parametrize("content, finish, match", [
    ("<think>생각</think>답", "stop", "think"),
    ("길게 쓰다가 끊긴 답", "length", "finish_reason"),
    ("   ", "stop", "빈 답변"),
])
def test_invalid_outputs_are_rejected(env, monkeypatch, content, finish, match):
    _serve(monkeypatch, lambda r: httpx.Response(200, json=_completion(content, finish)))
    with pytest.raises(OutputInvalidError, match=match):
        endpoint.call_endpoint("base", MSGS)


def test_warmup_waits_on_503_then_succeeds(env, monkeypatch):
    replies = iter([503, 503, 200])

    def handler(r):
        s = next(replies)
        return httpx.Response(200, json=_completion("네", "length")) if s == 200 else httpx.Response(s, json={})

    seen = _serve(monkeypatch, handler)
    sleeps = []
    monkeypatch.setattr(endpoint.time, "sleep", sleeps.append)
    endpoint.warmup_endpoint("base", interval_s=1.0)
    assert len(seen) == 3 and sleeps == [1.0, 1.0]


def test_warmup_does_not_wait_on_409(env, monkeypatch):
    seen = _serve(monkeypatch, lambda r: httpx.Response(409, json={}))
    monkeypatch.setattr(endpoint.time, "sleep", lambda s: pytest.fail("409 는 기다리지 않는다"))
    with pytest.raises(ModelNotReadyError, match="409"):
        endpoint.warmup_endpoint("base")
    assert len(seen) == 1


def test_warmup_gives_up_after_timeout(env, monkeypatch):
    _serve(monkeypatch, lambda r: httpx.Response(503, json={}))
    monkeypatch.setattr(endpoint.time, "sleep", lambda s: None)
    with pytest.raises(ModelNotReadyError, match="준비되지 않았습니다"):
        endpoint.warmup_endpoint("base", timeout_s=0.0, interval_s=1.0)


def test_generator_returns_endpoint_answer(env, monkeypatch):
    _serve(monkeypatch, lambda r: httpx.Response(200, json=_completion("상륙허가서를 발급합니다.")))
    p = Passage(chunk_id="c1", doc_id="d", source="a.pdf", page=1, text="본문")
    g = create_generator(len).generate("q", [p], "base")
    assert g.answer == "상륙허가서를 발급합니다." and g.model_name == "qwen3-14b-base" and g.model_version == "base"
