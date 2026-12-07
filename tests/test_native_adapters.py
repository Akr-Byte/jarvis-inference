"""Native Anthropic/Gemini adapters and their gateway-facing contract."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from inference.backends.anthropic import (
    AnthropicBackend,
)
from inference.backends.anthropic import (
    translate_messages as anthropic_messages,
)
from inference.backends.anthropic import (
    translate_response as anthropic_response,
)
from inference.backends.gemini import (
    GeminiBackend,
)
from inference.backends.gemini import (
    translate_messages as gemini_messages,
)
from inference.backends.gemini import (
    translate_response as gemini_response,
)
from inference.config import settings
from inference.errors import InferenceError
from inference.main import app
from inference.models import model_manager
from inference.provider_config import clear_provider_cache
from inference.provider_registry import ProviderRegistry
from inference.scheduler import Scheduler

ANTHROPIC_KEY = "sk-ant-secret"
GEMINI_KEY = "gemini-secret"

OPENAI_PAYLOAD = {
    "model": "remote-chat",
    "messages": [
        {"role": "system", "content": "be concise"},
        {"role": "user", "content": "hello"},
    ],
    "max_tokens": 32,
    "temperature": 0.2,
}


@pytest.fixture(autouse=True)
def _clear_cache():
    clear_provider_cache()
    yield
    clear_provider_cache()


def _client(backend, handler) -> None:
    backend._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        headers=backend._client.headers,
    )


def test_anthropic_translates_messages_tools_and_response():
    system, messages = anthropic_messages(
        {
            "messages": [
                {"role": "system", "content": "be concise"},
                {
                    "role": "assistant",
                    "content": "calling",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": '{"q":"x"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call-1", "content": "answer"},
            ]
        }
    )

    assert system == "be concise"
    assert messages[0]["role"] == "assistant"
    assert messages[0]["content"][1]["type"] == "tool_use"
    assert messages[0]["content"][1]["input"] == {"q": "x"}
    assert messages[1]["content"][0]["type"] == "tool_result"

    result = anthropic_response(
        "remote-chat",
        {
            "id": "msg_1",
            "content": [
                {"type": "text", "text": "done"},
                {
                    "type": "tool_use",
                    "id": "call-2",
                    "name": "lookup",
                    "input": {"q": "y"},
                },
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 5, "output_tokens": 3},
        },
    )
    assert result["choices"][0]["message"]["content"] == "done"
    assert result["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "lookup"
    assert result["choices"][0]["finish_reason"] == "tool_calls"
    assert result["usage"]["total_tokens"] == 8


@pytest.mark.asyncio
async def test_anthropic_chat_uses_native_headers_and_translates_body():
    backend = AnthropicBackend(api_key=ANTHROPIC_KEY)
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["headers"] = dict(request.headers)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "content": [{"type": "text", "text": "hello back"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 4, "output_tokens": 2},
            },
        )

    _client(backend, handler)
    try:
        result = await backend.chat("claude-sonnet-4", OPENAI_PAYLOAD)
    finally:
        await backend.close()

    assert seen["headers"]["x-api-key"] == ANTHROPIC_KEY
    assert seen["headers"]["anthropic-version"] == "2023-06-01"
    assert seen["body"]["system"] == "be concise"
    assert seen["body"]["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "hello"}]}
    ]
    assert seen["body"]["max_tokens"] == 32
    assert result["choices"][0]["message"]["content"] == "hello back"


@pytest.mark.asyncio
async def test_anthropic_stream_emits_openai_chunks_and_done():
    backend = AnthropicBackend(api_key=ANTHROPIC_KEY)
    sse = "\n\n".join(
        [
            "event: message_start\ndata: "
            + json.dumps({"type": "message_start", "message": {"usage": {"input_tokens": 7}}}),
            "event: content_block_delta\ndata: "
            + json.dumps(
                {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "hi"}}
            ),
            "event: message_delta\ndata: "
            + json.dumps(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 2},
                }
            ),
            "event: message_stop\ndata: " + json.dumps({"type": "message_stop"}),
        ]
    )

    _client(
        backend,
        lambda request: httpx.Response(
            200, text=sse, headers={"content-type": "text/event-stream"}
        ),
    )
    try:
        chunks = [chunk async for chunk in backend.stream("claude-sonnet-4", OPENAI_PAYLOAD)]
    finally:
        await backend.close()

    assert chunks[-1] == "[DONE]"
    payloads = [json.loads(chunk) for chunk in chunks[:-1]]
    assert any(item["choices"][0]["delta"].get("content") == "hi" for item in payloads)
    usage = next(item["usage"] for item in payloads if "usage" in item)
    assert usage["prompt_tokens"] == 7 and usage["completion_tokens"] == 2


@pytest.mark.asyncio
async def test_native_provider_errors_are_redacted_and_classified():
    backend = AnthropicBackend(api_key=ANTHROPIC_KEY)

    def bad_request(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text=f"invalid key {ANTHROPIC_KEY}")

    _client(backend, bad_request)
    try:
        with pytest.raises(InferenceError) as exc:
            await backend.chat("claude-sonnet-4", OPENAI_PAYLOAD)
    finally:
        await backend.close()
    assert exc.value.code == "BACKEND_ERROR"
    assert exc.value.status_code == 400
    assert ANTHROPIC_KEY not in str(exc.value)


def test_gemini_translates_messages_tools_and_response():
    system, contents = gemini_messages(
        {
            "messages": [
                {"role": "system", "content": "be concise"},
                {"role": "user", "content": "hello"},
            ]
        }
    )
    assert system == "be concise"
    assert contents == [{"role": "user", "parts": [{"text": "hello"}]}]

    result = gemini_response(
        "gemini-2.5-flash",
        {
            "responseId": "resp-1",
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "hi"},
                            {
                                "functionCall": {
                                    "name": "lookup",
                                    "args": {"q": "x"},
                                }
                            },
                        ]
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 3,
                "candidatesTokenCount": 4,
                "totalTokenCount": 7,
            },
        },
    )
    assert result["choices"][0]["message"]["content"] == "hi"
    assert result["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "lookup"
    assert result["usage"]["total_tokens"] == 7


@pytest.mark.asyncio
async def test_gemini_chat_and_stream_use_key_header():
    backend = GeminiBackend(api_key=GEMINI_KEY)
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["headers"] = dict(request.headers)
        seen.setdefault("paths", []).append(request.url.path)
        if "streamGenerateContent" in request.url.path:
            event = {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "streamed"}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 2,
                    "candidatesTokenCount": 1,
                },
            }
            return httpx.Response(
                200,
                text=f"data: {json.dumps(event)}\n\n",
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"parts": [{"text": "hello"}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 2,
                    "candidatesTokenCount": 1,
                },
            },
        )

    _client(backend, handler)
    try:
        result = await backend.chat("gemini-2.5-flash", OPENAI_PAYLOAD)
        chunks = [chunk async for chunk in backend.stream("gemini-2.5-flash", OPENAI_PAYLOAD)]
    finally:
        await backend.close()

    assert seen["headers"]["x-goog-api-key"] == GEMINI_KEY
    assert seen["paths"] == [
        "/v1beta/models/gemini-2.5-flash:generateContent",
        "/v1beta/models/gemini-2.5-flash:streamGenerateContent",
    ]
    assert result["choices"][0]["message"]["content"] == "hello"
    assert chunks[-1] == "[DONE]"
    assert any(
        json.loads(chunk)["choices"][0]["delta"].get("content") == "streamed"
        for chunk in chunks[:-1]
        if chunk != "[DONE]"
    )


def test_registry_builds_native_backends(tmp_path: Path, monkeypatch):
    path = tmp_path / "providers.yaml"
    path.write_text(
        """
providers:
  claude:
    type: anthropic
    base_url: https://api.anthropic.test/v1
    api_key_env: ANTHROPIC_TEST_KEY
  google:
    type: gemini
    base_url: https://generativelanguage.test/v1beta
    api_key_env: GEMINI_TEST_KEY
models:
  claude-chat:
    provider: claude
    upstream_model: claude-sonnet-4
  gemini-chat:
    provider: google
    upstream_model: gemini-2.5-flash
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(settings, "providers_config_file", path)
    monkeypatch.setenv("ANTHROPIC_TEST_KEY", ANTHROPIC_KEY)
    monkeypatch.setenv("GEMINI_TEST_KEY", GEMINI_KEY)

    registry = ProviderRegistry.from_settings(settings)
    assert registry is not None
    assert isinstance(registry.providers["claude"].backend, AnthropicBackend)
    assert isinstance(registry.providers["google"].backend, GeminiBackend)
    assert ANTHROPIC_KEY not in json.dumps(registry.status())
    assert GEMINI_KEY not in json.dumps(registry.status())


def test_gateway_chat_through_native_anthropic_provider(tmp_path: Path, monkeypatch):
    path = tmp_path / "providers.yaml"
    path.write_text(
        """
providers:
  claude:
    type: anthropic
    base_url: https://api.anthropic.test/v1
    api_key_env: ANTHROPIC_E2E_KEY
models:
  claude-chat:
    provider: claude
    upstream_model: claude-sonnet-4
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(settings, "providers_config_file", path)
    monkeypatch.setenv("ANTHROPIC_E2E_KEY", ANTHROPIC_KEY)

    registry = ProviderRegistry.from_settings(settings)
    assert registry is not None
    backend = registry.providers["claude"].backend

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "claude-sonnet-4"}]})
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "content": [{"type": "text", "text": "native ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    _client(backend, handler)
    scheduler = Scheduler(registry=registry)
    scheduler._semaphore = asyncio.Semaphore(8)
    scheduler._queue = asyncio.Queue(maxsize=16)
    model_manager._available.clear()
    model_manager._loaded.clear()
    model_manager._last_refresh = 0
    model_manager._provider_states.clear()
    for _api_mod in (
        "chat",
        "models",
        "health",
        "embeddings",
        "streaming",
        "metrics",
        "quota",
        "auth",
        "_common",
    ):
        monkeypatch.setattr(f"inference.api.{_api_mod}.scheduler", scheduler, raising=False)

    response = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "model": "claude-chat",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "native ok"
    assert ANTHROPIC_KEY not in response.text
