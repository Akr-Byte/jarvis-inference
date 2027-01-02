"""Provider registry/factory tests: construction, secrets and status."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from inference.backends.llamacpp import LlamaCppBackend
from inference.backends.ollama import OllamaBackend
from inference.backends.openai_compatible import OpenAICompatibleBackend
from inference.config import Settings, settings
from inference.provider_config import ProviderConfigError, clear_provider_cache
from inference.provider_registry import ProviderRegistry

CONFIG = """
providers:
  local:
    type: ollama
    base_url: http://ollama:11434
    max_concurrency: 3
  engine:
    type: llamacpp
    base_url: http://llama:8081
  remote:
    type: openai
    base_url: https://api.example.com/v1
    api_key_env: REMOTE_API_KEY
    max_concurrency: 2
models:
  qwen3:1.7b:
    provider: local
  local-model:
    provider: engine
  gpt-4o-mini:
    provider: remote
    upstream_model: gpt-4o-mini-2024-07-18
  nomic-embed-text:
    provider: local
    capabilities: [embeddings]
embedding_model: nomic-embed-text
"""


@pytest.fixture(autouse=True)
def _clear_cache():
    clear_provider_cache()
    yield
    clear_provider_cache()


def _write(tmp_path: Path) -> Path:
    path = tmp_path / "providers.yaml"
    path.write_text(CONFIG, encoding="utf-8")
    return path


def test_registry_resolves_role_aliases(tmp_path: Path, monkeypatch) -> None:
    """Aliases resolve to their target route; concrete ids still win."""
    monkeypatch.setenv("REMOTE_API_KEY", "sk-test")
    path = tmp_path / "providers.yaml"
    path.write_text(
        CONFIG + "\naliases:\n  coding: local-model\n  automation: qwen3:1.7b\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(settings, "providers_config_file", path)
    registry = ProviderRegistry.from_settings(settings)
    assert registry is not None
    assert registry.route("coding") is registry.route("local-model")
    assert registry.route("automation") is registry.route("qwen3:1.7b")
    assert registry.route("local-model") is not None
    assert registry.route("no-such-model") is None


def test_registry_builds_typed_backends(tmp_path: Path, monkeypatch) -> None:
    path = _write(tmp_path)
    monkeypatch.setattr(settings, "providers_config_file", path)
    monkeypatch.setenv("REMOTE_API_KEY", "sk-remote-secret")

    registry = ProviderRegistry.from_settings(settings)

    assert registry is not None
    assert set(registry.providers) == {"local", "engine", "remote"}
    assert isinstance(registry.providers["local"].backend, OllamaBackend)
    assert registry.providers["local"].backend.base_url == "http://ollama:11434"
    assert isinstance(registry.providers["engine"].backend, LlamaCppBackend)
    assert registry.providers["engine"].backend.base_url == "http://llama:8081"
    remote = registry.providers["remote"]
    assert isinstance(remote.backend, OpenAICompatibleBackend)
    assert remote.backend.base_url == "https://api.example.com/v1"
    assert remote.semaphore is not None
    assert registry.embedding_model == "nomic-embed-text"
    assert registry.provider("local").models == ["nomic-embed-text", "qwen3:1.7b"]


def test_registry_applies_connect_timeout_to_every_backend(tmp_path: Path, monkeypatch) -> None:
    config = """
providers:
  local:
    type: ollama
    base_url: http://ollama:11434
    connect_timeout_seconds: 2
  engine:
    type: llamacpp
    base_url: http://llama:8081
    connect_timeout_seconds: 3
  remote:
    type: openai
    base_url: https://api.example.com/v1
    api_key_env: REMOTE_API_KEY
    connect_timeout_seconds: 4
models:
  a: {provider: local}
  b: {provider: engine}
  c: {provider: remote}
"""
    path = tmp_path / "providers.yaml"
    path.write_text(config, encoding="utf-8")
    monkeypatch.setattr(settings, "providers_config_file", path)
    monkeypatch.setenv("REMOTE_API_KEY", "sk-remote-secret")

    registry = ProviderRegistry.from_settings(settings)
    assert registry is not None
    assert registry.providers["local"].backend._client.timeout.connect == 2.0
    assert registry.providers["engine"].backend._client.timeout.connect == 3.0
    assert registry.providers["remote"].backend._client.timeout.connect == 4.0
    assert registry.providers["local"].status()["required"] is True
    assert registry.providers["remote"].status()["required"] is True
    assert registry.providers["local"].status()["timeout_seconds"] == (
        settings.backend_http_timeout_seconds
    )
    assert registry.providers["local"].status()["connect_timeout_seconds"] == 2.0
    assert registry.providers["remote"].status()["connect_timeout_seconds"] == 4.0


def test_registry_status_never_exposes_secrets(tmp_path: Path, monkeypatch) -> None:
    path = _write(tmp_path)
    monkeypatch.setattr(settings, "providers_config_file", path)
    monkeypatch.setenv("REMOTE_API_KEY", "sk-remote-secret")

    registry = ProviderRegistry.from_settings(settings)
    assert registry is not None
    rendered = json.dumps(registry.status())

    assert "sk-remote-secret" not in rendered
    assert "api_key" not in rendered


def test_registry_reads_secret_from_file(tmp_path: Path, monkeypatch) -> None:
    secret = tmp_path / "token"
    secret.write_text("sk-from-file\n", encoding="utf-8")
    path = tmp_path / "providers.yaml"
    path.write_text(
        CONFIG.replace("    api_key_env: REMOTE_API_KEY", f"    api_key_file: {secret}"),
        encoding="utf-8",
    )
    monkeypatch.setattr(settings, "providers_config_file", path)

    registry = ProviderRegistry.from_settings(settings)
    assert registry is not None
    assert registry.providers["remote"].backend._api_key == "sk-from-file"


def test_registry_requires_configured_secret(tmp_path: Path, monkeypatch) -> None:
    path = _write(tmp_path)
    monkeypatch.setattr(settings, "providers_config_file", path)
    monkeypatch.delenv("REMOTE_API_KEY", raising=False)

    with pytest.raises(ProviderConfigError, match="REMOTE_API_KEY"):
        ProviderRegistry.from_settings(settings)


def test_optional_provider_without_secret_is_unavailable_not_fatal(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "providers.yaml"
    path.write_text(
        CONFIG.replace(
            "    api_key_env: REMOTE_API_KEY\n    max_concurrency: 2",
            "    api_key_env: OPTIONAL_REMOTE_KEY\n    required: false\n    max_concurrency: 2",
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(settings, "providers_config_file", path)
    monkeypatch.delenv("OPTIONAL_REMOTE_KEY", raising=False)

    registry = ProviderRegistry.from_settings(settings)

    assert registry is not None
    assert registry.providers["remote"].backend._api_key == ""
    assert registry.providers["remote"].required is False


def test_registry_returns_none_without_config(monkeypatch) -> None:
    monkeypatch.setattr(settings, "providers_config_file", None)
    assert ProviderRegistry.from_settings(settings) is None


def test_settings_expose_routes_from_document(tmp_path: Path, monkeypatch) -> None:
    path = _write(tmp_path)
    monkeypatch.setattr(settings, "providers_config_file", path)
    configured = Settings()
    configured.providers_config_file = path

    assert configured.models == ("qwen3:1.7b", "local-model", "gpt-4o-mini")
    assert configured.embedding_models == ("nomic-embed-text",)
    assert configured.default_embedding_model == "nomic-embed-text"
    assert "nomic-embed-text" in configured.inference_models
    assert configured.model_routes["gpt-4o-mini"].upstream_model == ("gpt-4o-mini-2024-07-18")


def test_registry_rejects_context_length_above_gateway_max(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("REMOTE_API_KEY", "sk-test")
    path = tmp_path / "providers.yaml"
    path.write_text(
        CONFIG.replace(
            "  qwen3:1.7b:\n    provider: local\n",
            "  qwen3:1.7b:\n    provider: local\n    context_length: 262144\n",
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(settings, "providers_config_file", path)
    monkeypatch.setattr(settings, "max_context_length", 131072)
    with pytest.raises(ProviderConfigError, match="exceeds MAX_CONTEXT_LENGTH"):
        ProviderRegistry.from_settings(settings)
