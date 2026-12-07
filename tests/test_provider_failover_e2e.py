"""HTTP-level provider-outage/failover acceptance tests.

These exercise the full path — YAML config -> provider registry -> scheduler ->
HTTP API -> real OpenAICompatibleBackend -> mocked upstream transport — so a
provider outage is proven to fail over without leaking credentials or public
model ids, and without replaying ambiguous failures.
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
  primary:
    type: openai
    base_url: https://primary.example.invalid/v1
    api_key_env: PRIMARY_KEY
    required: true
    max_concurrency: 2
    circuit_failure_threshold: 1
  secondary:
    type: openai
    base_url: https://secondary.example.invalid/v1
    api_key_env: SECONDARY_KEY
    required: true
    max_concurrency: 2
    circuit_failure_threshold: 5
models:
  primary-chat:
    provider: primary
    upstream_model: upstream-primary
    fallback: [secondary-chat]
  secondary-chat:
    provider: secondary
    upstream_model: upstream-secondary
"""

PRIMARY_KEY = "sk-primary-secret"
SECONDARY_KEY = "sk-secondary-secret"


@pytest.fixture(autouse=True)
def _clear_provider_cache():
    clear_provider_cache()
    yield
    clear_provider_cache()


def _build(
    tmp_path: Path, monkeypatch, requests: list[dict], *, primary_outage: bool = True
) -> tuple[TestClient, Scheduler]:
    clear_provider_cache()
    path = tmp_path / "providers.yaml"
    path.write_text(CONFIG, encoding="utf-8")
    monkeypatch.setattr(settings, "providers_config_file", path)
    monkeypatch.setenv("PRIMARY_KEY", PRIMARY_KEY)
    monkeypatch.setenv("SECONDARY_KEY", SECONDARY_KEY)

    def make_handler(provider: str):
        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content) if request.content else {}
            requests.append(
                {
                    "provider": provider,
                    "path": request.url.path,
                    "authorization": request.headers.get("authorization"),
                    "body": body,
                }
            )
            if request.method == "GET" and request.url.path.endswith("/models"):
                # The catalog stays reachable; the outage is isolated to the
                # chat call so the circuit breaker records a real failure.
                return httpx.Response(
                    200,
                    json={"data": [{"id": f"upstream-{provider}"}]},
                )
            if provider == "primary" and primary_outage:
                # Connection failure is an unambiguous pre-generation error,
                # the only class of outage eligible for fallback replay.
                raise httpx.ConnectError("primary provider offline")
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": f"from {provider}"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
                },
            )

        return handler

    registry = ProviderRegistry.from_settings(settings)
    assert registry is not None
    for name, key in (("primary", PRIMARY_KEY), ("secondary", SECONDARY_KEY)):
        backend = registry.providers[name].backend
        backend._client = httpx.AsyncClient(
            transport=httpx.MockTransport(make_handler(name)),
            headers={"Authorization": f"Bearer {key}"},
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
    return TestClient(app), scheduler


def _chat(client: TestClient, **headers: str):
    return client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": "primary-chat",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )


def test_chat_fails_over_to_healthy_provider(tmp_path: Path, monkeypatch) -> None:
    requests: list[dict] = []
    client, _ = _build(tmp_path, monkeypatch, requests)

    response = _chat(client)

    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "from secondary"
    # The response is rewritten to the public id of the route that answered.
    assert response.json()["model"] == "secondary-chat"
    chat_calls = [item for item in requests if item["path"].endswith("/chat/completions")]
    assert [item["provider"] for item in chat_calls] == ["primary", "secondary"]
    assert chat_calls[1]["authorization"] == f"Bearer {SECONDARY_KEY}"
    assert chat_calls[1]["body"]["model"] == "upstream-secondary"
    assert "primary-chat" not in json.dumps(chat_calls[1]["body"])
    assert PRIMARY_KEY not in response.text


def test_failover_preserves_trace_and_attribution_headers(tmp_path: Path, monkeypatch) -> None:
    requests: list[dict] = []
    client, _ = _build(tmp_path, monkeypatch, requests)

    response = _chat(
        client,
        **{
            "X-Correlation-ID": "task-failover-1",
            "X-Jarvis-Tenant-ID": "tenant-acme",
            "X-Jarvis-Actor-ID": "user-alice",
        },
    )

    assert response.status_code == 200, response.text
    assert response.headers["X-Correlation-ID"] == "task-failover-1"
    assert response.headers["X-Jarvis-Tenant-ID"] == "tenant-acme"
    assert response.headers["X-Jarvis-Actor-ID"] == "user-alice"


def test_open_circuit_skips_failed_provider_on_next_request(tmp_path: Path, monkeypatch) -> None:
    requests: list[dict] = []
    client, scheduler = _build(tmp_path, monkeypatch, requests)

    assert _chat(client).status_code == 200
    assert (
        scheduler.registry is not None
        and scheduler.registry.providers["primary"].circuit.status()["state"] == "open"
    )

    assert _chat(client).status_code == 200
    chat_calls = [item for item in requests if item["path"].endswith("/chat/completions")]
    # Primary was attempted exactly once; its open circuit rejected the second
    # request before it reached the transport.
    assert [item["provider"] for item in chat_calls] == ["primary", "secondary", "secondary"]


def test_ambiguous_or_non_retryable_failure_is_not_replayed(tmp_path: Path, monkeypatch) -> None:
    """A 400 from primary must fail closed, never replayed on secondary."""
    requests: list[dict] = []
    client, scheduler = _build(tmp_path, monkeypatch, requests, primary_outage=False)

    primary = scheduler.registry.providers["primary"].backend

    def bad_request(request: httpx.Request) -> httpx.Response:
        requests.append(
            {
                "provider": "primary",
                "path": request.url.path,
                "authorization": request.headers.get("authorization"),
                "body": json.loads(request.content) if request.content else {},
            }
        )
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "upstream-primary"}]})
        return httpx.Response(400, json={"error": "bad request"})

    primary._client = httpx.AsyncClient(
        transport=httpx.MockTransport(bad_request),
        headers={"Authorization": f"Bearer {PRIMARY_KEY}"},
    )

    response = _chat(client)

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "BACKEND_ERROR"
    chat_calls = [item for item in requests if item["path"].endswith("/chat/completions")]
    assert [item["provider"] for item in chat_calls] == ["primary"]


def test_all_providers_down_returns_error_envelope(tmp_path: Path, monkeypatch) -> None:
    requests: list[dict] = []
    client, scheduler = _build(tmp_path, monkeypatch, requests)

    def offline(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline")

    assert scheduler.registry is not None
    for name in ("primary", "secondary"):
        backend = scheduler.registry.providers[name].backend
        backend._client = httpx.AsyncClient(
            transport=httpx.MockTransport(offline),
            headers={"Authorization": "Bearer x"},
        )

    response = _chat(client, **{"X-Correlation-ID": "task-all-down"})

    assert response.status_code == 503
    assert response.json()["error"]["correlation_id"] == "task-all-down"
    assert response.headers["X-Correlation-ID"] == "task-all-down"
