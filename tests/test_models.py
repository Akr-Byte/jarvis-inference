import pytest

from inference.config import Settings
from inference.errors import InferenceError
from inference.models import ModelManager


class Backend:
    async def available_models(self) -> list[str]:
        return ["qwen3:1.7b", "qwen3:4b"]

    async def loaded_models(self) -> list[str]:
        return ["qwen3:1.7b"]


class LimitedBackend:
    async def available_models(self) -> list[str]:
        return ["qwen3:1.7b"]

    async def loaded_models(self) -> list[str]:
        return []


class BrokenBackend:
    async def available_models(self) -> list[str]:
        raise RuntimeError("offline")

    async def loaded_models(self) -> list[str]:
        return []


@pytest.mark.asyncio
async def test_model_manager_tracks_warm_and_cold_requests() -> None:
    manager = ModelManager()
    warm = await manager.ensure_available(Backend(), "qwen3:1.7b")
    cold = await manager.ensure_available(Backend(), "qwen3:4b")
    manager.activate("qwen3:1.7b", warm)
    manager.activate("qwen3:4b", cold)
    manager.record_loaded("qwen3:4b")

    state = manager.status()
    assert warm is True
    assert cold is False
    assert state["loaded_models"] == ["qwen3:4b"]
    assert state["warm_requests"] == 1
    assert state["cold_requests"] == 1


@pytest.mark.asyncio
async def test_model_manager_rejects_missing_model() -> None:
    manager = ModelManager()
    with pytest.raises(InferenceError) as exc:
        await manager.ensure_available(LimitedBackend(), "qwen3:4b")

    assert exc.value.code == "MODEL_UNAVAILABLE"


@pytest.mark.asyncio
async def test_model_manager_reports_backend_failure() -> None:
    manager = ModelManager()
    with pytest.raises(InferenceError) as exc:
        await manager.ensure_available(BrokenBackend(), "qwen3:1.7b")

    assert exc.value.code == "BACKEND_UNAVAILABLE"


def test_model_manager_rejects_unknown_model() -> None:
    manager = ModelManager()
    with pytest.raises(InferenceError) as exc:
        manager.validate("not-a-model")

    assert exc.value.code == "UNKNOWN_MODEL"


def test_model_manager_rejects_embedding_model_for_chat() -> None:
    manager = ModelManager()
    with pytest.raises(InferenceError) as exc:
        manager.validate_chat("nomic-embed-text")

    assert exc.value.code == "UNKNOWN_MODEL"


@pytest.mark.asyncio
async def test_llamacpp_refresh_reuses_available_model_catalog() -> None:
    class CountingLlamaBackend:
        name = "llama.cpp"

        def __init__(self) -> None:
            self.available_calls = 0
            self.loaded_calls = 0

        async def available_models(self) -> list[str]:
            self.available_calls += 1
            return ["qwen3:1.7b"]

        async def loaded_models(self) -> list[str]:
            self.loaded_calls += 1
            return ["qwen3:1.7b"]

    manager = ModelManager()
    backend = CountingLlamaBackend()

    assert await manager.refresh(backend, force=True)
    assert backend.available_calls == 1
    assert backend.loaded_calls == 0
    assert manager.status()["loaded_models"] == ["qwen3:1.7b"]


def test_validate_chat_resolves_role_aliases(monkeypatch) -> None:
    """Role aliases (providers.yaml) validate against their concrete target."""
    monkeypatch.setattr(Settings, "model_aliases", property(lambda self: {"coding": "qwen3.5-4b"}))
    monkeypatch.setattr(Settings, "models", property(lambda self: ("qwen3.5-4b",)))
    manager = ModelManager()
    assert manager.validate_chat("coding").id == "qwen3.5-4b"
    assert manager.validate_chat("qwen3.5-4b").id == "qwen3.5-4b"
