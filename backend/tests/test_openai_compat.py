import httpx
import pytest
import respx

from app.providers.base import ProviderError
from app.providers.openai_compat import OpenAICompatProvider
from app.schemas import Message

URL = "https://example.test/v1"
MSGS = [Message(role="user", content="hi")]


def make():
    return OpenAICompatProvider("x", URL, "secret-key", "m1", client=httpx.AsyncClient())


async def call(p):
    return await p.complete(MSGS, temperature=0.5, max_tokens=10, timeout=5)


@respx.mock
async def test_success_normalizes_and_sends_auth():
    route = respx.post(f"{URL}/chat/completions").respond(200, json={
        "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
    })
    r = await call(make())
    assert r.ok and r.text == "hello" and r.usage.total_tokens == 3 and r.finish_reason == "stop"
    req = route.calls.last.request
    assert req.headers["authorization"] == "Bearer secret-key"
    assert b'"model":"m1"' in req.content.replace(b" ", b"")


@respx.mock
@pytest.mark.parametrize("status,kind", [(401, "auth"), (403, "auth"), (429, "rate_limit"),
                                         (400, "bad_request"), (404, "bad_request"), (500, "server"), (503, "server")])
async def test_error_mapping(status, kind):
    respx.post(f"{URL}/chat/completions").respond(status, json={"error": {"message": "nope"}})
    with pytest.raises(ProviderError) as ei:
        await call(make())
    assert ei.value.kind == kind


@respx.mock
async def test_retry_after_header_parsed():
    respx.post(f"{URL}/chat/completions").respond(429, headers={"retry-after": "12"}, json={})
    with pytest.raises(ProviderError) as ei:
        await call(make())
    assert ei.value.retry_after == 12


@respx.mock
async def test_timeout_and_network():
    respx.post(f"{URL}/chat/completions").mock(side_effect=httpx.ReadTimeout("t"))
    with pytest.raises(ProviderError) as ei:
        await call(make())
    assert ei.value.kind == "timeout"
    respx.post(f"{URL}/chat/completions").mock(side_effect=httpx.ConnectError("c"))
    with pytest.raises(ProviderError) as ei:
        await call(make())
    assert ei.value.kind == "network"


@respx.mock
@pytest.mark.parametrize("body", [{}, {"choices": []}, {"choices": [{"message": {"content": ""}}]}, {"choices": [{"message": {"content": None}}]}])
async def test_malformed_or_empty_is_server_error(body):
    respx.post(f"{URL}/chat/completions").respond(200, json=body)
    with pytest.raises(ProviderError) as ei:
        await call(make())
    assert ei.value.kind == "server"


@respx.mock
async def test_error_message_does_not_leak_key():
    respx.post(f"{URL}/chat/completions").respond(401, json={"error": {"message": "bad"}})
    with pytest.raises(ProviderError) as ei:
        await call(make())
    assert "secret-key" not in str(ei.value)


@respx.mock
async def test_list_models():
    respx.get(f"{URL}/models").respond(200, json={"data": [{"id": "b"}, {"id": "a"}]})
    assert await make().list_models() == ["a", "b"]
