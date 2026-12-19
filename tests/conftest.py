"""Test-only defaults for exercising unauthenticated local API paths."""

import pytest

from inference.config import settings


@pytest.fixture(autouse=True)
def allow_insecure_test_gateway(monkeypatch):
    # Tests use an in-process gateway. Production startup has no such override.
    monkeypatch.setattr(settings, "allow_insecure_no_auth", True)


@pytest.fixture(autouse=True)
def reset_ready_cache_between_tests():
    from inference.api.health import reset_ready_cache

    reset_ready_cache()
    yield
    reset_ready_cache()


@pytest.fixture(autouse=True)
def stable_test_model_registry(monkeypatch):
    """Keep API/scheduler unit tests independent of the production default.

    Request-handling tests historically use concrete Ollama-style IDs, while the
    shipped gateway now registers a single llama.cpp alias. Register both so the
    tests exercise their intended behaviour and the production default is still
    covered by the dedicated config tests.
    """
    monkeypatch.setattr(
        "inference.config.MODEL_REGISTRY",
        "${DEFAULT_MODEL},qwen3:1.7b,qwen3:4b,qwen3:8b".replace("${DEFAULT_MODEL}", __import__("inference.config", fromlist=["settings"]).settings.default_model),
    )
