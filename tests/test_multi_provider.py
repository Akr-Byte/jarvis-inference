"""End-to-end routing tests across multiple configured providers."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from inference.config import settings
from inference.errors import InferenceError
from inference.main import app
from inference.models import model_manager
from inference.provider_config import clear_provider_cache
from inference.provider_registry import ProviderRegistry
from inference.scheduler import Scheduler

CONFIG = """
providers:
  alpha:
    type: ollama
    base_url: http://alpha:11434
    max_concurrency: 2
    circuit_failure_threshold: 1
  beta:
    type: ollama
    base_url: http://beta:11434
    max_concurrency: 3
    circuit_failure_threshold: 5
models:
  chat-a:
    provider: alpha
    upstream_model: upstream-a
  chat-b:
    provider: beta
    upstream_model: upstream-b
  embed-a:
    provider: beta
    upstream_model: upstream-embed
    capabilities: [embeddings]
"""

OPTIONAL_CONFIG = CONFIG.replace(
    "  beta:\n    type: ollama\n", "  beta:\n    type: ollama\n    required: false\n"
)
FALLBACK_CONFIG = CONFIG.replace(
    "  chat-a:\n    provider: alpha\n    upstream_model: upstream-a\n",
    "  chat-a:\n    provider: alpha\n    upstream_model: upstream-a\n    fallback: [chat-b]\n",
)


class FakeProvider:
    def __init__(self, name: str, models: list[str], protocol: str = "openai") -> None:
        self.name = name
        self.protocol = protocol
        self.models = list(models)
        self.healthy = True
        self.failure: Exception | None = None
        self.chat_calls: list[tuple[str, dict]] = []
        self.stream_calls: list[str] = []
        self.embedding_calls: list[tuple[str, list[str]]] = []

    async def health(self) -> bool:
        return self.healthy

    async def available_models(self) -> list[str]:
        return list(self.models)

    async def loaded_models(self) -> list[str]:
        return list(self.models)

    async def close(self) -> None:
        return None

    def _raise_failure(self) -> None:
        if self.failure is not None:
            raise self.failure

    async def chat(self, model: str, payload: dict) -> dict:
        self.chat_calls.append((model, dict(payload)))
        self._raise_failure()
        return {
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 3},
        }

    async def stream(self, model: str, payload: dict):
        self.stream_calls.append(model)
        self._raise_failure()
        yield json.dumps({"model": model, "choices": [{"delta": {"content": "he"}}]})
        yield json.dumps(
            {
                "model": model,
                "choices": [{"delta": {"content": "llo"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 2},
            }
        )
        yield "[DONE]"

    async def embeddings(self, model: str, inputs: list[str]) -> list[list[float]]:
        self.embedding_calls.append((model, list(inputs)))
        self._raise_failure()
        return [[float(index), 0.5] for index, _ in enumerate(inputs)]


@pytest.fixture(autouse=True)
def _clear_provider_cache():
    clear_provider_cache()
    yield
    clear_provider_cache()


def _build(
    tmp_path: Path, monkeypatch, config: str = CONFIG
) -> tuple[Scheduler, FakeProvider, FakeProvider]:
    clear_provider_cache()
    path = tmp_path / "providers.yaml"
    path.write_text(config, encoding="utf-8")
    monkeypatch.setattr(settings, "providers_config_file", path)
    registry = ProviderRegistry.from_settings(settings)
    assert registry is not None
    alpha = FakeProvider("alpha", ["upstream-a"])
    beta = FakeProvider("beta", ["upstream-b", "upstream-embed"])
    registry.providers["alpha"].backend = alpha
    registry.providers["beta"].backend = beta
    instance = Scheduler(registry=registry)
    instance._semaphore = asyncio.Semaphore(8)
    instance._queue = asyncio.Queue(maxsize=16)
    model_manager._available.clear()
    model_manager._loaded.clear()
    model_manager._last_refresh = 0
    model_manager._provider_states.clear()
    return instance, alpha, beta


IMAGE_CONFIG = """
providers:
  sd:
    type: ollama
    base_url: http://sd:8080
    required: false
models:
  sdxl-turbo:
    provider: sd
    upstream_model: sdxl-turbo
    capabilities: [image_generation]
"""


@pytest.mark.asyncio
async def test_image_route_availability_uses_provider_health_not_catalog(
    tmp_path, monkeypatch
) -> None:
    """sd-server reports a placeholder catalog id ("sd-cpp-local"), not the
    gateway route name; readiness must not mark the image model unavailable."""
    path = tmp_path / "providers.yaml"
    path.write_text(IMAGE_CONFIG, encoding="utf-8")
    monkeypatch.setattr(settings, "providers_config_file", path)
    registry = ProviderRegistry.from_settings(settings)
    assert registry is not None
    sd = FakeProvider("sd", ["sd-cpp-local"])
    registry.providers["sd"].backend = sd
    instance = Scheduler(registry=registry)
    instance._semaphore = asyncio.Semaphore(4)
    instance._queue = asyncio.Queue(maxsize=8)
    model_manager._available.clear()
    model_manager._loaded.clear()
    model_manager._last_refresh = 0
    model_manager._provider_states.clear()

    ready = await instance.readiness()
    assert ready["ready"] is True
    assert "sdxl-turbo" not in ready["unavailable_models"]


@pytest.mark.asyncio
async def test_chat_routes_each_model_to_its_provider(tmp_path, monkeypatch) -> None:
    scheduler, alpha, beta = _build(tmp_path, monkeypatch)

    first, second = await asyncio.gather(
        scheduler.chat({"model": "chat-a", "messages": []}),
        scheduler.chat({"model": "chat-b", "messages": []}),
    )

    assert first["model"] == "chat-a"
    assert second["model"] == "chat-b"
    assert [call[0] for call in alpha.chat_calls] == ["upstream-a"]
    assert [call[0] for call in beta.chat_calls] == ["upstream-b"]


@pytest.mark.asyncio
async def test_stream_routes_to_provider_and_keeps_public_model(tmp_path, monkeypatch) -> None:
    scheduler, alpha, _ = _build(tmp_path, monkeypatch)

    lease = await scheduler.prepare_stream({"model": "chat-a", "messages": []})
    assert lease.provider == "alpha"
    assert lease.protocol == "openai"
    stream = await scheduler.stream({"model": "chat-a"}, lease=lease)
    lines = [line async for line in stream]

    assert alpha.stream_calls == ["upstream-a"]
    assert lines[-1] == "[DONE]"
    assert json.loads(lines[0])["model"] == "upstream-a"


@pytest.mark.asyncio
async def test_embeddings_route_only_to_embedding_capable_model(tmp_path, monkeypatch) -> None:
    scheduler, _, beta = _build(tmp_path, monkeypatch)

    vectors = await scheduler.embeddings("embed-a", ["one", "two"])
    assert vectors == [[0.0, 0.5], [1.0, 0.5]]
    assert beta.embedding_calls == [("upstream-embed", ["one", "two"])]

    with pytest.raises(InferenceError) as exc:
        await scheduler.embeddings("chat-a", ["one"])
    assert exc.value.code == "INVALID_EMBEDDING_MODEL"


@pytest.mark.asyncio
async def test_provider_failure_is_isolated(tmp_path, monkeypatch) -> None:
    scheduler, alpha, beta = _build(tmp_path, monkeypatch)
    alpha.failure = InferenceError(
        "PROVIDER_UNAVAILABLE", "alpha down", True, 503, safe_to_retry=True
    )

    with pytest.raises(InferenceError) as exc:
        await scheduler.chat({"model": "chat-a", "messages": []})
    assert exc.value.code == "PROVIDER_UNAVAILABLE"
    assert scheduler.registry is not None
    assert scheduler.registry.providers["alpha"].circuit.status()["state"] == "open"
    assert scheduler.registry.providers["beta"].circuit.status()["state"] == "closed"

    result = await scheduler.chat({"model": "chat-b", "messages": []})
    assert result["model"] == "chat-b"

    # The open alpha circuit now rejects before reaching its backend.
    with pytest.raises(InferenceError) as exc:
        await scheduler.chat({"model": "chat-a", "messages": []})
    assert exc.value.code == "CIRCUIT_OPEN"
    assert len(alpha.chat_calls) == 1


@pytest.mark.asyncio
async def test_fallback_only_replays_unambiguous_failures(tmp_path, monkeypatch) -> None:
    config = CONFIG.replace(
        "  chat-a:\n    provider: alpha\n    upstream_model: upstream-a\n",
        "  chat-a:\n    provider: alpha\n    upstream_model: upstream-a\n    fallback: [chat-b]\n",
    )
    scheduler, alpha, beta = _build(tmp_path, monkeypatch, config)
    alpha.failure = InferenceError(
        "PROVIDER_UNAVAILABLE", "alpha down", True, 503, safe_to_retry=True
    )

    result = await scheduler.chat({"model": "chat-a", "messages": []})
    assert result["model"] == "chat-b"
    assert [call[0] for call in beta.chat_calls] == ["upstream-b"]

    # A timeout is ambiguous: the backend may already have generated tokens.
    scheduler, alpha, beta = _build(tmp_path, monkeypatch, config)
    alpha.failure = InferenceError("MODEL_TIMEOUT", "timed out", True, 504)
    with pytest.raises(InferenceError) as exc:
        await scheduler.chat({"model": "chat-a", "messages": []})
    assert exc.value.code == "MODEL_TIMEOUT"
    assert beta.chat_calls == []


@pytest.mark.asyncio
async def test_readiness_requires_all_configured_providers(tmp_path, monkeypatch) -> None:
    scheduler, alpha, _ = _build(tmp_path, monkeypatch)

    ready = await scheduler.readiness()
    assert ready["ready"] is True
    assert set(ready["providers"]) == {"alpha", "beta"}

    alpha.healthy = False
    not_ready = await scheduler.readiness()
    assert not_ready["ready"] is False
    assert not_ready["reason"] == "provider_unhealthy"
    assert not_ready["unhealthy_providers"] == ["alpha"]


@pytest.mark.asyncio
async def test_optional_provider_unhealthy_only_degrades_readiness(tmp_path, monkeypatch) -> None:
    scheduler, alpha, beta = _build(tmp_path, monkeypatch, OPTIONAL_CONFIG)
    beta.healthy = False

    ready = await scheduler.readiness()
    assert ready["ready"] is True
    assert ready["degraded"] is True
    assert ready["unhealthy_providers"] == []
    assert ready["optional_unhealthy_providers"] == ["beta"]
    assert "chat-b" in ready["unavailable_models"]
    assert alpha.healthy is True


@pytest.mark.asyncio
async def test_optional_provider_catalog_and_circuit_do_not_block_readiness(
    tmp_path, monkeypatch
) -> None:
    scheduler, _, beta = _build(tmp_path, monkeypatch, OPTIONAL_CONFIG)
    beta.models = []
    for _ in range(5):
        scheduler.registry.providers["beta"].circuit.failure()

    ready = await scheduler.readiness()
    assert ready["ready"] is True
    assert ready["degraded"] is True
    assert set(ready["unavailable_models"]) == {"chat-b", "embed-a"}
    assert scheduler.registry.providers["beta"].status()["required"] is False


@pytest.mark.asyncio
async def test_required_route_with_usable_fallback_stays_ready(tmp_path, monkeypatch) -> None:
    scheduler, alpha, beta = _build(tmp_path, monkeypatch, FALLBACK_CONFIG)
    alpha.healthy = False

    ready = await scheduler.readiness()
    assert ready["ready"] is True
    assert ready["degraded"] is True
    assert ready["unhealthy_providers"] == ["alpha"]
    assert "chat-a" not in ready["unavailable_models"]
    assert beta.healthy is True


@pytest.mark.asyncio
async def test_readiness_recovers_open_provider_once_probe_confirms(tmp_path, monkeypatch) -> None:
    """A passing provider readiness probe must close a half-open trial (GW-12 follow-up)."""
    scheduler, alpha, _ = _build(tmp_path, monkeypatch)
    scheduler.registry.providers["alpha"].circuit.failure()  # open the provider circuit

    not_ready = await scheduler.readiness()
    assert not_ready["ready"] is False
    assert not_ready["reason"] == "circuit_open"

    monkeypatch.setattr(scheduler.registry.providers["alpha"].circuit, "recovery_seconds", 0.0)
    ready = await scheduler.readiness()
    assert ready["ready"] is True
    assert scheduler.registry.providers["alpha"].circuit.status()["state"] == "closed"
    assert scheduler.registry.providers["alpha"].circuit.status()["half_open"] is False


def test_ready_endpoint_keeps_200_for_degraded_optional_routes(tmp_path, monkeypatch) -> None:
    scheduler, _, beta = _build(tmp_path, monkeypatch, OPTIONAL_CONFIG)
    beta.healthy = False
    beta.models = []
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
    client = TestClient(app)

    response = client.get("/ready")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["degraded"] is True
    assert body["unhealthy_providers"] == []
    assert body["optional_unhealthy_providers"] == ["beta"]
    assert set(body["unavailable_models"]) == {"chat-b", "embed-a"}
    assert body["missing_models"] == []
    assert body["providers"]["beta"]["required"] is False


def test_ready_endpoint_fails_for_required_missing_model(tmp_path, monkeypatch) -> None:
    scheduler, alpha, _ = _build(tmp_path, monkeypatch)
    alpha.models = []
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
    client = TestClient(app)

    response = client.get("/ready")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    assert body["reason"] == "models_missing"
    assert body["missing_models"] == ["chat-a"]
    assert "chat-b" not in body["missing_models"]


def test_capabilities_reflect_configured_routes(tmp_path, monkeypatch) -> None:
    scheduler, _, _ = _build(tmp_path, monkeypatch)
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
    client = TestClient(app)

    capabilities = client.get("/v1/capabilities")
    assert capabilities.status_code == 200
    body = capabilities.json()
    assert "provider_routing" in body["features"]
    assert body["providers"] == ["alpha", "beta"]
    by_id = {m["id"]: m for m in body["models"]}
    assert by_id["embed-a"]["capabilities"] == ["embeddings"]
    assert by_id["embed-a"]["provider"] == "beta"
    assert by_id["chat-a"]["capabilities"] == ["chat", "streaming"]
    assert by_id["chat-a"]["provider"] == "alpha"
    # Advertised context windows (explicit or gateway default) for discovery clients.
    for entry in (by_id["embed-a"], by_id["chat-a"]):
        assert entry["context_length"] == entry["max_model_len"] > 0

    models = client.get("/v1/models")
    assert models.status_code == 200
    data = models.json()["data"]
    by_id = {item["id"]: item for item in data}
    assert len(data) == len(by_id) == 3
    assert set(by_id) == {"chat-a", "chat-b", "embed-a"}
    assert by_id["embed-a"]["capabilities"] == ["embeddings"]
    assert by_id["embed-a"]["provider"] == "beta"
    assert by_id["chat-a"]["capabilities"] == ["chat", "streaming"]

    providers = client.get("/v1/providers")
    assert providers.status_code == 200
    detail = providers.json()
    assert detail["models"]["chat-a"]["provider"] == "alpha"
    assert detail["models"]["chat-a"]["upstream_model"] == "upstream-a"
    assert "api_key" not in json.dumps(detail)


def test_chat_rejects_embedding_only_model(tmp_path, monkeypatch) -> None:
    scheduler, _, beta = _build(tmp_path, monkeypatch)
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
    client = TestClient(app)

    response = client.post(
        "/v1/chat/completions",
        json={"model": "embed-a", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "UNKNOWN_MODEL"
    assert beta.chat_calls == []


@pytest.mark.asyncio
async def test_provider_waiter_does_not_hold_global_slot(tmp_path, monkeypatch) -> None:
    """A request queued behind a busy provider must not consume a global permit.

    Acquisition order is provider -> global: otherwise waiters for one busy
    provider hold every global permit and starve requests routed to other
    providers with free slots (head-of-line blocking), and the dashboard's
    "global slots in use" counts requests that are not running.
    """
    scheduler, alpha, _ = _build(tmp_path, monkeypatch)
    scheduler._semaphore = asyncio.Semaphore(2)
    scheduler.registry.providers["alpha"].semaphore = asyncio.Semaphore(1)

    release = asyncio.Event()

    async def slow_chat(model: str, payload: dict) -> dict:
        await release.wait()
        return {
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }

    alpha.chat = slow_chat  # type: ignore[method-assign]

    first = asyncio.create_task(scheduler.chat({"model": "chat-a", "messages": []}))
    for _ in range(50):
        if scheduler._semaphore._value == 1:
            break
        await asyncio.sleep(0)
    assert scheduler._semaphore._value == 1  # first holds one global permit

    second = asyncio.create_task(scheduler.chat({"model": "chat-a", "messages": []}))
    for _ in range(50):
        await asyncio.sleep(0)
    # Second is waiting on alpha's provider slot; it must NOT hold a global one.
    assert scheduler.registry.providers["alpha"].semaphore._value == 0
    assert scheduler._semaphore._value == 1

    release.set()
    await asyncio.gather(first, second)
    assert scheduler._semaphore._value == 2
    assert scheduler.registry.providers["alpha"].semaphore._value == 1


@pytest.mark.asyncio
async def test_service_task_admission_is_visible_and_released(tmp_path, monkeypatch) -> None:
    """Non-backend tasks (image renders) appear as active and free their slot."""
    scheduler, _, _ = _build(tmp_path, monkeypatch)
    scheduler._semaphore = asyncio.Semaphore(2)

    async with scheduler.admit_service_task(
        model="chat-a", request_id="sd-1", kind="image", source="newsroom"
    ):
        active = scheduler.status()["active_requests"]
        assert [(a["request_id"], a["kind"]) for a in active] == [("sd-1", "image")]
        assert scheduler._semaphore._value == 1

    assert scheduler.status()["active_requests"] == []
    assert scheduler._semaphore._value == 2
