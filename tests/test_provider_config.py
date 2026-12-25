"""Validation tests for the typed provider/model routing document."""

from __future__ import annotations

from pathlib import Path

import pytest

from inference.provider_config import (
    CAPABILITIES,
    ProviderConfigError,
    clear_provider_cache,
    load_provider_document,
    normalize_capability,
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


def test_provider_specific_capability_aliases_are_normalized() -> None:
    raw = _document()
    raw["models"]["gpt-4o-mini"]["capabilities"] = [
        "chat",
        "streaming",
        "function_calling",
        "json_mode",
        "image",
    ]
    document = parse_provider_document(raw)

    assert document.models["gpt-4o-mini"].capabilities == (
        "chat",
        "streaming",
        "tools",
        "structured_output",
        "vision",
    )
    assert normalize_capability("tool-use") == "tools"
    assert set(CAPABILITIES).issuperset(document.models["gpt-4o-mini"].capabilities)


def test_fallback_validation_uses_normalized_capabilities() -> None:
    raw = _document()
    raw["models"]["gpt-4o-mini"]["capabilities"] = ["chat", "streaming", "function_calling"]
    raw["models"]["gpt-4o-mini"]["fallback"] = ["qwen3:1.7b"]

    with pytest.raises(ProviderConfigError, match="must support capabilities"):
        parse_provider_document(raw)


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


def test_required_defaults_true_and_parses_explicit_values() -> None:
    document = parse_provider_document(_document())
    assert document.providers["local"].required is True
    assert document.providers["remote"].required is True

    raw = _document()
    raw["providers"]["local"]["required"] = False
    raw["providers"]["remote"]["required"] = "no"
    document = parse_provider_document(raw)
    assert document.providers["local"].required is False
    assert document.providers["remote"].required is False

    raw = _document()
    raw["providers"]["local"]["required"] = "yes"
    assert parse_provider_document(raw).providers["local"].required is True


def test_required_rejects_invalid_values() -> None:
    for value in ("maybe", 2, []):
        raw = _document()
        raw["providers"]["local"]["required"] = value
        with pytest.raises(ProviderConfigError, match="must be a boolean"):
            parse_provider_document(raw)


def test_connect_timeout_is_parsed_and_validated() -> None:
    raw = _document()
    raw["providers"]["remote"]["connect_timeout_seconds"] = 7
    assert parse_provider_document(raw).providers["remote"].connect_timeout_seconds == 7.0

    raw["providers"]["remote"]["connect_timeout_seconds"] = 0
    with pytest.raises(ProviderConfigError, match="positive number"):
        parse_provider_document(raw)


def test_chat_fallback_rejects_embeddings_only_target() -> None:
    raw = _document()
    raw["models"]["qwen3:1.7b"]["fallback"] = ["nomic-embed-text"]

    with pytest.raises(ProviderConfigError, match="must support the chat capability"):
        parse_provider_document(raw)


def test_embeddings_fallback_allows_embeddings_only_target() -> None:
    raw = _document()
    raw["models"]["alt-embed"] = {"provider": "local", "capabilities": ["embeddings"]}
    raw["models"]["nomic-embed-text"]["fallback"] = ["alt-embed"]

    document = parse_provider_document(raw)
    assert document.models["nomic-embed-text"].fallback == ("alt-embed",)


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
        "providers:\n  local:\n    type: ollama\nmodels:\n  qwen3:1.7b:\n    provider: local\n",
        encoding="utf-8",
    )
    clear_provider_cache()

    first = load_provider_document(path)
    assert first is not None
    assert first.source == str(path)
    assert load_provider_document(path) is first

    path.write_text(
        "providers:\n  local:\n    type: ollama\nmodels:\n  qwen3:4b:\n    provider: local\n",
        encoding="utf-8",
    )
    second = load_provider_document(path)
    assert second is not None
    assert set(second.models) == {"qwen3:4b"}
    clear_provider_cache()


def test_load_document_reports_unreadable_file(tmp_path: Path) -> None:
    with pytest.raises(ProviderConfigError, match="unable to read"):
        load_provider_document(tmp_path / "missing.yaml")


def test_parse_sampling_defaults_and_validation() -> None:
    doc = _document()
    doc["models"]["qwen3:1.7b"]["sampling"] = {
        "temperature": 0.6,
        "top_p": 0.95,
        "repeat_penalty": 1.05,
    }
    parsed = parse_provider_document(doc)
    assert parsed.models["qwen3:1.7b"].sampling == (
        ("temperature", 0.6),
        ("top_p", 0.95),
        ("repeat_penalty", 1.05),
    )

    for bad in ({"bogus_key": 1}, {"temperature": "hot"}, {"temperature": 3.0}):
        doc = _document()
        doc["models"]["qwen3:1.7b"]["sampling"] = bad
        with pytest.raises(ProviderConfigError):
            parse_provider_document(doc)


def test_parse_role_aliases() -> None:
    doc = _document()
    doc["aliases"] = {"default": "qwen3:1.7b", "coding": "gpt-4o-mini"}
    parsed = parse_provider_document(doc)
    assert parsed.aliases == {"default": "qwen3:1.7b", "coding": "gpt-4o-mini"}


def test_alias_validation_rejects_unknown_and_colliding_targets() -> None:
    doc = _document()
    doc["aliases"] = {"coding": "no-such-model"}
    with pytest.raises(ProviderConfigError, match="references unknown model"):
        parse_provider_document(doc)

    doc = _document()
    doc["aliases"] = {"qwen3:1.7b": "gpt-4o-mini"}
    with pytest.raises(ProviderConfigError, match="collides with a concrete model id"):
        parse_provider_document(doc)

    # Embeddings-only targets are valid alias targets (embeddings role).
    doc = _document()
    doc["aliases"] = {"embeddings": "nomic-embed-text"}
    parsed = parse_provider_document(doc)
    assert parsed.aliases == {"embeddings": "nomic-embed-text"}

    # Image-generation targets are valid alias targets (image role).
    doc = _document()
    doc["models"]["sdxl-turbo"] = {
        "provider": "local",
        "capabilities": ["image_generation"],
    }
    doc["aliases"] = {"image": "sdxl-turbo"}
    parsed = parse_provider_document(doc)
    assert parsed.aliases == {"image": "sdxl-turbo"}


def test_parse_context_length_and_validation() -> None:
    doc = _document()
    doc["models"]["qwen3:1.7b"]["context_length"] = 131072
    parsed = parse_provider_document(doc)
    assert parsed.models["qwen3:1.7b"].context_length == 131072
    assert parsed.models["gpt-4o-mini"].context_length is None

    for bad in (0, -5, "big", 1.5):
        doc = _document()
        doc["models"]["qwen3:1.7b"]["context_length"] = bad
        with pytest.raises(ProviderConfigError, match="positive integer"):
            parse_provider_document(doc)


def test_audio_capabilities_and_aliases_are_supported() -> None:
    assert normalize_capability("tts") == "audio_speech"
    assert normalize_capability("speech") == "audio_speech"
    assert normalize_capability("stt") == "audio_transcription"
    assert normalize_capability("whisper") == "whisper"
    assert "audio_speech" in CAPABILITIES
    assert "audio_transcription" in CAPABILITIES

    document = _document()
    document["providers"]["tts"] = {"type": "llamacpp", "base_url": "http://tts:8080"}
    document["providers"]["whisper"] = {"type": "llamacpp", "base_url": "http://whisper:8080"}
    document["models"]["speech-local"] = {
        "provider": "tts",
        "upstream_model": "speech-local",
        "capabilities": ["audio_speech"],
    }
    document["models"]["whisper-local"] = {
        "provider": "whisper",
        "upstream_model": "whisper-local",
        "capabilities": ["audio_transcription"],
    }
    document["aliases"] = {"speech": "speech-local", "transcription": "whisper-local"}
    parsed = parse_provider_document(document)
    assert parsed.models["speech-local"].supports("audio_speech")
    assert parsed.models["whisper-local"].supports("audio_transcription")
    assert parsed.aliases["speech"] == "speech-local"


def test_video_provider_types_and_model_pricing_are_supported() -> None:
    raw = _document()
    raw["providers"]["kling"] = {
        "type": "kling",
        "base_url": "https://api-singapore.klingai.com",
        "api_key_env": "KLING_API_KEY",
        "required": False,
    }
    raw["providers"]["runway"] = {
        "type": "runway",
        "base_url": "https://api.dev.runwayml.com",
        "api_key_env": "RUNWAYML_API_SECRET",
        "required": False,
    }
    raw["providers"]["wan"] = {
        "type": "local_video",
        "model_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "max_concurrency": 1,
    }
    raw["models"]["kling-video"] = {
        "provider": "kling",
        "upstream_model": "kling-3.0",
        "capabilities": ["video_generation", "text_to_video"],
        "video_cost_per_second_usd": 0.08,
    }
    raw["models"]["runway-video"] = {
        "provider": "runway",
        "upstream_model": "gen4_turbo",
        "capabilities": ["video_generation", "image_to_video"],
        "video_cost_per_second_usd": 0.10,
    }
    parsed = parse_provider_document(raw)
    assert parsed.providers["kling"].type == "kling"
    assert parsed.providers["runway"].type == "runway"
    assert parsed.providers["wan"].type == "local_video"
    assert parsed.providers["wan"].model_path == "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
    assert parsed.models["kling-video"].video_cost_per_second_usd == 0.08
    assert parsed.models["runway-video"].video_cost_per_second_usd == 0.10


def test_model_pricing_rejects_negative_values() -> None:
    raw = _document()
    raw["models"]["gpt-4o-mini"]["input_cost_per_million_tokens"] = -0.1
    with pytest.raises(ProviderConfigError, match="non-negative number"):
        parse_provider_document(raw)


def test_provider_example_declares_video_adapters_and_modalities() -> None:
    example = Path(__file__).resolve().parents[1] / "config" / "providers.example.yaml"
    clear_provider_cache()
    document = load_provider_document(example)
    assert document is not None
    assert document.providers["kling"].type == "kling"
    assert document.providers["runway"].type == "runway"
    assert document.models["kling-text-to-video"].supports("text_to_video")
    assert document.models["runway-image-to-video"].supports("image_to_video")
    assert document.models["sd-image"].supports("image_editing")
