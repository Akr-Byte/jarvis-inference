"""Gateway integration tests against a mocked OpenAI-compatible upstream.

These exercise the full path — YAML config -> provider registry -> scheduler ->
HTTP API -> real OpenAICompatibleBackend -> mocked upstream transport — without
requiring a network service or real credentials.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from inference.config import settings
from inference.main import app
from inference.models import model_manager
from inference.provider_config import clear_provider_cache
from inference.provider_registry import ProviderRegistry
from inference.scheduler import Scheduler

CONFIG = """
providers:
  remote:
    type: openai
    base_url: https://api.example.invalid/v1
    api_key_env: TEST_OPENAI_KEY
    required: true
    max_concurrency: 2
models:
  remote-chat:
    provider: remote
    upstream_model: upstream-chat
  remote-embed:
    provider: remote
    upstream_model: upstream-embed
    capabilities: [embeddings]
embedding_model: remote-embed
"""

SECRET = "sk-integration-secret"


@pytest.fixture(autouse=True)
def _clear_provider_cache():
    clear_provider_cache()
    yield
    clear_provider_cache()


def _build(tmp_path: Path, monkeypatch, requests: list[dict]) -> TestClient:
    clear_provider_cache()
    path = tmp_path / "providers.yaml"
    path.write_text(CONFIG, encoding="utf-8")
    monkeypatch.setattr(settings, "providers_config_file", path)
    monkeypatch.setenv("TEST_OPENAI_KEY", SECRET)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        requests.append(
            {
                "method": request.method,
                "path": request.url.path,
                "authorization": request.headers.get("authorization"),
                "body": body,
            }
        )
        path = request.url.path
        if request.method == "GET" and path.endswith("/models"):
            return httpx.Response(
                200,
                json={"data": [{"id": "upstream-chat"}, {"id": "upstream-embed"}]},
            )
        if path.endswith("/chat/completions"):
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "hello from mock"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
                },
            )
        if path.endswith("/embeddings"):
            inputs = body["input"]
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": index, "embedding": [float(index), 0.5]}
                        for index in range(len(inputs))
                    ]
                },
            )
        return httpx.Response(404, json={"error": "unexpected upstream path"})

    registry = ProviderRegistry.from_settings(settings)
    assert registry is not None
    backend = registry.providers["remote"].backend
    backend._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        headers={"Authorization": f"Bearer {SECRET}"},
    )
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
    return TestClient(app)


def test_chat_completion_through_mock_openai_upstream(tmp_path, monkeypatch) -> None:
    requests: list[dict] = []
    client = _build(tmp_path, monkeypatch, requests)

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "remote-chat",
            "messages": [{"role": "user", "content": "say hello"}],
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "remote-chat"
    assert body["choices"][0]["message"]["content"] == "hello from mock"
    assert body["usage"]["total_tokens"] == 7
    assert SECRET not in response.text

    chat_calls = [item for item in requests if item["path"].endswith("/chat/completions")]
    assert len(chat_calls) == 1
    assert chat_calls[0]["authorization"] == f"Bearer {SECRET}"
    assert chat_calls[0]["body"]["model"] == "upstream-chat"
    assert chat_calls[0]["body"]["stream"] is False
    # The public model ID must never leak upstream to the remote provider.
    assert "remote-chat" not in json.dumps(chat_calls[0]["body"])


def test_embeddings_through_mock_openai_upstream(tmp_path, monkeypatch) -> None:
    requests: list[dict] = []
    client = _build(tmp_path, monkeypatch, requests)

    response = client.post(
        "/v1/embeddings",
        json={"model": "remote-embed", "input": ["first", "second"]},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["object"] == "list"
    assert body["model"] == "remote-embed"
    assert [item["index"] for item in body["data"]] == [0, 1]
    assert [item["embedding"] for item in body["data"]] == [[0.0, 0.5], [1.0, 0.5]]
    assert SECRET not in response.text

    embed_calls = [item for item in requests if item["path"].endswith("/embeddings")]
    assert len(embed_calls) == 1
    assert embed_calls[0]["authorization"] == f"Bearer {SECRET}"
    assert embed_calls[0]["body"] == {"model": "upstream-embed", "input": ["first", "second"]}
