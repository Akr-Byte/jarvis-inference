"""Generic OpenAI-compatible adapter tests using an in-memory transport."""

from __future__ import annotations

import json

import httpx
import pytest

from inference.backends.openai_compatible import OpenAICompatibleBackend, redact_secrets
from inference.errors import InferenceError


def _backend(handler, *, api_key: str | None = "sk-secret") -> OpenAICompatibleBackend:
    backend = OpenAICompatibleBackend(
        "https://provider.example/v1",
        api_key=api_key,
        timeout_seconds=5,
        max_connections=2,
    )
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
    backend._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), headers=headers
    )
    return backend


@pytest.mark.asyncio
async def test_chat_sends_bearer_token_and_returns_json() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers.get("authorization")
        captured["body"] = request.read()
        return httpx.Response(200, json={"choices": [], "usage": {}})

    backend = _backend(handler)
    result = await backend.chat("upstream", {"messages": [], "stream": True})
    await backend.close()

    assert result == {"choices": [], "usage": {}}
    assert captured["url"] == "https://provider.example/v1/chat/completions"
    assert captured["authorization"] == "Bearer sk-secret"
    body = json.loads(captured["body"])
    assert body["model"] == "upstream"
    assert body["stream"] is False


@pytest.mark.asyncio
async def test_stream_yields_sse_payloads_and_done() -> None:
    body = (
        'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
        'data: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1}}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=body)

    backend = _backend(handler)
    lines = [line async for line in backend.stream("upstream", {"messages": []})]
    await backend.close()

    assert lines[0].startswith('{"choices"')
    assert lines[-1] == "[DONE]"


@pytest.mark.asyncio
async def test_embeddings_preserve_input_order() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [3.0, 4.0]},
                    {"index": 0, "embedding": [1.0, 2.0]},
                ]
            },
        )

    backend = _backend(handler)
    vectors = await backend.embeddings("embed", ["first", "second"])
    await backend.close()

    assert vectors == [[1.0, 2.0], [3.0, 4.0]]


@pytest.mark.asyncio
async def test_embeddings_reject_incomplete_batch() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})

    backend = _backend(handler)
    with pytest.raises(InferenceError) as exc:
        await backend.embeddings("embed", ["first", "second"])
    await backend.close()

    assert exc.value.code == "BACKEND_ERROR"


@pytest.mark.asyncio
async def test_upstream_error_redacts_api_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="provider rejected sk-secret")

    backend = _backend(handler)
    with pytest.raises(InferenceError) as exc:
        await backend.chat("upstream", {"messages": []})
    await backend.close()

    assert "sk-secret" not in exc.value.message
    assert "[redacted]" in exc.value.message


@pytest.mark.asyncio
async def test_connect_error_is_safe_to_retry() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    backend = _backend(handler)
    with pytest.raises(InferenceError) as exc:
        await backend.chat("upstream", {"messages": []})
    await backend.close()

    assert exc.value.code == "PROVIDER_UNAVAILABLE"
    assert exc.value.safe_to_retry is True


@pytest.mark.asyncio
async def test_health_and_model_catalog_degrade_gracefully() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "upstream"}]})
        return httpx.Response(500)

    backend = _backend(handler)
    assert await backend.health() is True
    assert await backend.available_models() == ["upstream"]
    await backend.close()


def test_redact_secrets_handles_empty_values() -> None:
    assert redact_secrets("a b", ["", "b"]) == "a [redacted]"
