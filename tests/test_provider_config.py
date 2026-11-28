"""Validation tests for the typed provider/model routing document."""

from __future__ import annotations

from pathlib import Path

import pytest

from inference.provider_config import (
    ProviderConfigError,
    clear_provider_cache,
    load_provider_document,
    parse_provider_document,
)


def _document() -> dict:
    return {
        "providers": {
            "local": {"type": "ollama", "base_url": "http://ollama:11434/"},
            "remote": {
                "type": "openai",
                "base_url": "https://api.example.com/v1",
                "api_key_env": "REMOTE_API_KEY",
                "max_concurrency": 2,
                "circuit_failure_threshold": 4,
                "circuit_recovery_seconds": 30,
                "timeout_seconds": 120,
            },
        },
        "models": {
            "qwen3:1.7b": {"provider": "local"},
            "gpt-4o-mini": {
                "provider": "remote",
                "upstream_model": "gpt-4o-mini-2024-07-18",
            },
            "nomic-embed-text": {
                "provider": "local",
                "capabilities": ["embeddings"],
            },
        },
        "embedding_model": "nomic-embed-text",
    }


def test_parse_document_normalizes_types_and_defaults() -> None:
    document = parse_provider_document(_document())

    assert document.providers["local"].type == "ollama"
    assert document.providers["local"].base_url == "http://ollama:11434"
    assert document.providers["remote"].type == "openai_compatible"
    assert document.providers["remote"].max_concurrency == 2
    assert document.models["qwen3:1.7b"].upstream_model == "qwen3:1.7b"
    assert document.models["qwen3:1.7b"].capabilities == ("chat", "streaming")
    assert document.models["gpt-4o-mini"].upstream_model == "gpt-4o-mini-2024-07-18"
    assert document.chat_models == ("qwen3:1.7b", "gpt-4o-mini")
    assert document.embedding_models == ("nomic-embed-text",)
    assert document.default_embedding_model == "nomic-embed-text"


def test_parse_document_rejects_embedded_credentials() -> None:
    raw = _document()
    raw["providers"]["remote"]["base_url"] = "https://user:pass@api.example.com/v1"

    with pytest.raises(ProviderConfigError, match="embedded credentials"):
        parse_provider_document(raw)


def test_parse_document_rejects_inline_api_key() -> None:
    raw = _document()
    raw["providers"]["remote"].pop("api_key_env")
    raw["providers"]["remote"]["api_key"] = "sk-do-not-store"

    with pytest.raises(ProviderConfigError, match="api_key_env or api_key_file"):
        parse_provider_document(raw)


def test_parse_document_rejects_two_secret_sources() -> None:
    raw = _document()
    raw["providers"]["remote"]["api_key_file"] = "/run/secrets/key"

    with pytest.raises(ProviderConfigError, match="only one of"):
        parse_provider_document(raw)


def test_parse_document_rejects_unknown_provider() -> None:
    raw = _document()
    raw["models"]["qwen3:1.7b"]["provider"] = "missing"

    with pytest.raises(ProviderConfigError, match="is not defined"):
        parse_provider_document(raw)


def test_parse_document_rejects_fallback_cycle() -> None:
    raw = _document()
    raw["models"]["qwen3:1.7b"]["fallback"] = ["gpt-4o-mini"]
    raw["models"]["gpt-4o-mini"]["fallback"] = ["qwen3:1.7b"]

    with pytest.raises(ProviderConfigError, match="fallback cycle"):
        parse_provider_document(raw)


def test_parse_document_requires_models_and_providers() -> None:
    with pytest.raises(ProviderConfigError, match="at least one provider"):
        parse_provider_document({"providers": {}, "models": {}})
    with pytest.raises(ProviderConfigError, match="at least one model"):
        parse_provider_document({"providers": {"local": {"type": "ollama"}}, "models": {}})


def test_parse_document_rejects_unsafe_model_id() -> None:
    raw = _document()
    raw["models"]["bad model"] = {"provider": "local"}

    with pytest.raises(ProviderConfigError, match="not a safe identifier"):
        parse_provider_document(raw)


def test_load_document_is_cached_until_file_changes(tmp_path: Path) -> None:
    path = tmp_path / "providers.yaml"
    path.write_text(
        "providers:\n"
        "  local:\n"
        "    type: ollama\n"
        "models:\n"
        "  qwen3:1.7b:\n"
        "    provider: local\n",
        encoding="utf-8",
    )
    clear_provider_cache()

    first = load_provider_document(path)
    assert first is not None
    assert first.source == str(path)
    assert load_provider_document(path) is first

    path.write_text(
        "providers:\n"
        "  local:\n"
        "    type: ollama\n"
        "models:\n"
        "  qwen3:4b:\n"
        "    provider: local\n",
        encoding="utf-8",
    )
    second = load_provider_document(path)
    assert second is not None
    assert set(second.models) == {"qwen3:4b"}
    clear_provider_cache()


def test_load_document_reports_unreadable_file(tmp_path: Path) -> None:
    with pytest.raises(ProviderConfigError, match="unable to read"):
        load_provider_document(tmp_path / "missing.yaml")
