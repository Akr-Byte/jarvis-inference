"""Typed provider and model routing configuration.

The gateway keeps its legacy environment-driven backend selection when no
provider file is configured.  When ``INFERENCE_PROVIDERS_CONFIG`` points at a
YAML document, that document becomes the source of truth for providers and
model-to-provider routes.

Only non-secret values live in the document.  Remote credentials are read from
an environment variable or a mounted secret file at provider construction time.
"""

from __future__ import annotations

import math
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

PROVIDER_TYPES = {
    "ollama": "ollama",
    "llamacpp": "llamacpp",
    "llama.cpp": "llamacpp",
    "ik_llamacpp": "ik_llamacpp",
    "ik-llamacpp": "ik_llamacpp",
    "ik_llama": "ik_llamacpp",
    "openai": "openai_compatible",
    "openai_compatible": "openai_compatible",
    "openai-compatible": "openai_compatible",
    "openrouter": "openai_compatible",
    "groq": "openai_compatible",
    "xai": "openai_compatible",
    "grok": "openai_compatible",
    "cerebras": "openai_compatible",
    "cloudflare": "openai_compatible",
    "cloudflare_workers_ai": "openai_compatible",
    "workers_ai": "openai_compatible",
    "anthropic": "anthropic",
    "gemini": "gemini",
    "google": "gemini",
    "kling": "kling",
    "runway": "runway",
    "local_video": "local_video",
    "local-video": "local_video",
}
CAPABILITIES = frozenset(
    {
        "chat",
        "streaming",
        "embeddings",
        "tools",
        "structured_output",
        "vision",
        "reasoning",
        "image_generation",
        "audio_speech",
        "audio_transcription",
        "image_editing",
        "video_generation",
        "image_to_video",
        "text_to_video",
        "ocr",
        "reranking",
        "batch",
    }
)
# Provider-specific names are normalized at parse time so routing, fallbacks
# and /v1/capabilities all advertise the same canonical vocabulary.
CAPABILITY_ALIASES = {
    "tool": "tools",
    "tool_use": "tools",
    "function_calling": "tools",
    "functions": "tools",
    "json": "structured_output",
    "json_mode": "structured_output",
    "json_object": "structured_output",
    "structured": "structured_output",
    "image": "vision",
    "multimodal": "vision",
    "tts": "audio_speech",
    "speech": "audio_speech",
    "speech_synthesis": "audio_speech",
    "stt": "audio_transcription",
    "asr": "audio_transcription",
    "transcription": "audio_transcription",
    "image_edit": "image_editing",
    "inpainting": "image_editing",
    "video": "video_generation",
    "text2video": "text_to_video",
    "t2v": "text_to_video",
    "i2v": "image_to_video",
    "optical_character_recognition": "ocr",
    "rank": "reranking",
    "rerank": "reranking",
}


def normalize_capability(value: str) -> str:
    key = value.strip().lower().replace("-", "_")
    return CAPABILITY_ALIASES.get(key, key)


_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_PROVIDER_KEYS = frozenset(
    {
        "type",
        "base_url",
        "model_path",
        "api_key_env",
        "api_key_file",
        "max_concurrency",
        "max_batch_size",
        "circuit_failure_threshold",
        "circuit_recovery_seconds",
        "timeout_seconds",
        "connect_timeout_seconds",
        "required",
    }
)
_MODEL_KEYS = frozenset(
    {
        "provider",
        "upstream_model",
        "capabilities",
        "fallback",
        "sampling",
        "context_length",
        "input_cost_per_million_tokens",
        "output_cost_per_million_tokens",
        "image_cost_usd",
        "video_cost_per_second_usd",
        "audio_cost_per_second_usd",
    }
)
_TOP_LEVEL_KEYS = frozenset(
    {"providers", "models", "embedding_model", "aliases", "model_roles", "workloads"}
)


class ProviderConfigError(ValueError):
    """Raised when provider/model routing configuration is invalid."""


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    type: str
    kind: str = ""  # original declared type (e.g. groq/openrouter) for display
    base_url: str = ""
    model_path: str = ""
    api_key_env: str | None = None
    api_key_file: str | None = None
    max_concurrency: int | None = None
    max_batch_size: int | None = None
    circuit_failure_threshold: int | None = None
    circuit_recovery_seconds: float | None = None
    timeout_seconds: float | None = None
    connect_timeout_seconds: float | None = None
    required: bool = True


@dataclass(frozen=True)
class ModelRoute:
    id: str
    provider: str
    upstream_model: str
    capabilities: tuple[str, ...] = ("chat", "streaming")
    fallback: tuple[str, ...] = ()
    sampling: tuple[tuple[str, float], ...] = ()
    # Advertised context window for discovery clients (Hermes/Forge/OpenCode
    # size their windows from /v1/models). None = gateway-wide default.
    context_length: int | None = None
    input_cost_per_million_tokens: float | None = None
    output_cost_per_million_tokens: float | None = None
    image_cost_usd: float | None = None
    video_cost_per_second_usd: float | None = None
    audio_cost_per_second_usd: float | None = None

    def supports(self, capability: str) -> bool:
        return capability in self.capabilities

    def supports_capabilities(self, capabilities: tuple[str, ...]) -> bool:
        """Whether this route can serve every capability required by another route."""
        return set(capabilities).issubset(self.capabilities)


@dataclass(frozen=True)
class ProviderDocument:
    providers: Mapping[str, ProviderConfig]
    models: Mapping[str, ModelRoute]
    embedding_model: str | None = None
    source: str | None = None
    # Stable role names (e.g. "coding", "automation") -> concrete model id.
    # Consumers reference roles; the gateway owns which engine/model serves
    # each role, so model swaps never require consumer changes.
    aliases: Mapping[str, str] = field(default_factory=dict)
    # Three-category role bindings (smaller/coding/remote). Values are model ids
    # or aliases. Missing roles fall back to legacy defaults for compat.
    model_roles: Mapping[str, str] = field(default_factory=dict)
    # Workload -> routing defaults (role/policy/constraints). Optional.
    workloads: Mapping[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def chat_models(self) -> tuple[str, ...]:
        return tuple(model_id for model_id, route in self.models.items() if route.supports("chat"))

    @property
    def embedding_models(self) -> tuple[str, ...]:
        return tuple(
            model_id for model_id, route in self.models.items() if route.supports("embeddings")
        )

    @property
    def default_embedding_model(self) -> str | None:
        if self.embedding_model:
            return self.embedding_model
        embedding = self.embedding_models
        return embedding[0] if embedding else None


def _error(source: str | None, message: str) -> ProviderConfigError:
    prefix = f"{source}: " if source else ""
    return ProviderConfigError(prefix + message)


def _mapping(value: Any, label: str, source: str | None) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise _error(source, f"{label} must be a mapping")
    result: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise _error(source, f"{label} keys must be strings")
        result[key] = item
    return result


def _string(value: Any, label: str, source: str | None, *, required: bool = True) -> str:
    if value is None:
        if required:
            raise _error(source, f"{label} is required")
        return ""
    if not isinstance(value, str) or not value.strip():
        raise _error(source, f"{label} must be a non-empty string")
    return value.strip()


def _positive_int(value: Any, label: str, source: str | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise _error(source, f"{label} must be a positive integer")
    return value


def _positive_float(value: Any, label: str, source: str | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _error(source, f"{label} must be a positive number")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise _error(source, f"{label} must be a finite positive number") from None
    if not math.isfinite(number) or number <= 0:
        raise _error(source, f"{label} must be a finite positive number")
    return number


def _boolean(value: Any, label: str, source: str | None, *, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
    raise _error(source, f"{label} must be a boolean")


def _validate_base_url(value: str, label: str, source: str | None) -> str:
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"}:
        raise _error(source, f"{label} must use http or https")
    if not parsed.hostname:
        raise _error(source, f"{label} must include a host")
    if parsed.username or parsed.password:
        # Credentials must come from api_key_env/api_key_file, never a URL.
        raise _error(source, f"{label} must not contain embedded credentials")
    if parsed.query or parsed.fragment:
        raise _error(source, f"{label} must not contain a query or fragment")
    return value.rstrip("/")


def _parse_provider(name: str, raw: Any, source: str | None) -> ProviderConfig:
    if not _SAFE_NAME.fullmatch(name):
        raise _error(source, f"provider name '{name}' is not a safe identifier")
    data = _mapping(raw, f"providers.{name}", source)
    if "api_key" in data:
        raise _error(
            source,
            f"providers.{name}.api_key is not allowed; use api_key_env or api_key_file",
        )
    unknown = sorted(set(data) - _PROVIDER_KEYS)
    if unknown:
        raise _error(
            source,
            f"providers.{name} has unsupported key(s): {', '.join(unknown)}",
        )
    raw_type = _string(data.get("type"), f"providers.{name}.type", source).lower()
    provider_type = PROVIDER_TYPES.get(raw_type)
    if provider_type is None:
        raise _error(
            source,
            f"providers.{name}.type '{raw_type}' is not supported",
        )
    base_url = _string(
        data.get("base_url"),
        f"providers.{name}.base_url",
        source,
        required=provider_type in {"openai_compatible", "anthropic", "gemini"},
    )
    if base_url:
        base_url = _validate_base_url(base_url, f"providers.{name}.base_url", source)
    model_path = _string(
        data.get("model_path"), f"providers.{name}.model_path", source, required=False
    )
    api_key_env = data.get("api_key_env")
    if api_key_env is not None:
        api_key_env = _string(api_key_env, f"providers.{name}.api_key_env", source)
        if not _ENV_NAME.fullmatch(api_key_env):
            raise _error(
                source,
                f"providers.{name}.api_key_env must be an environment variable name",
            )
    api_key_file = data.get("api_key_file")
    if api_key_file is not None:
        api_key_file = _string(api_key_file, f"providers.{name}.api_key_file", source)
    if api_key_env and api_key_file:
        raise _error(
            source,
            f"providers.{name} must set only one of api_key_env or api_key_file",
        )
    return ProviderConfig(
        name=name,
        type=provider_type,
        kind=raw_type,
        base_url=base_url,
        model_path=model_path,
        api_key_env=api_key_env,
        api_key_file=api_key_file,
        max_concurrency=_positive_int(
            data.get("max_concurrency"), f"providers.{name}.max_concurrency", source
        ),
        max_batch_size=_positive_int(
            data.get("max_batch_size"), f"providers.{name}.max_batch_size", source
        ),
        circuit_failure_threshold=_positive_int(
            data.get("circuit_failure_threshold"),
            f"providers.{name}.circuit_failure_threshold",
            source,
        ),
        circuit_recovery_seconds=_positive_float(
            data.get("circuit_recovery_seconds"),
            f"providers.{name}.circuit_recovery_seconds",
            source,
        ),
        timeout_seconds=_positive_float(
            data.get("timeout_seconds"), f"providers.{name}.timeout_seconds", source
        ),
        connect_timeout_seconds=_positive_float(
            data.get("connect_timeout_seconds"),
            f"providers.{name}.connect_timeout_seconds",
            source,
        ),
        required=_boolean(data.get("required"), f"providers.{name}.required", source, default=True),
    )


def _parse_capabilities(value: Any, label: str, source: str | None) -> tuple[str, ...]:
    if value is None:
        return ("chat", "streaming")
    if not isinstance(value, list) or not value:
        raise _error(source, f"{label} must be a non-empty list")
    capabilities: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise _error(
                source,
                f"{label} entries must be one of: {', '.join(sorted(CAPABILITIES))}",
            )
        capability = normalize_capability(item)
        if capability not in CAPABILITIES:
            raise _error(
                source,
                f"{label} entries must be one of: {', '.join(sorted(CAPABILITIES))}",
            )
        if capability not in capabilities:
            capabilities.append(capability)
    if "streaming" in capabilities and "chat" not in capabilities:
        raise _error(source, f"{label} streaming requires chat")
    return tuple(capabilities)


def _parse_fallback(value: Any, label: str, source: str | None) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, list):
        items = value
    else:
        raise _error(source, f"{label} must be a model id or list of model ids")
    result: list[str] = []
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise _error(source, f"{label} entries must be model ids")
        if item.strip() not in result:
            result.append(item.strip())
    return tuple(result)


_SAMPLING_RANGES: dict[str, tuple[float, float]] = {
    "temperature": (0.0, 2.0),
    "top_p": (0.0, 1.0),
    "top_k": (0.0, 100000.0),
    "min_p": (0.0, 1.0),
    "repeat_penalty": (0.0, 3.0),
    "presence_penalty": (-2.0, 2.0),
    "frequency_penalty": (-2.0, 2.0),
}


def _parse_sampling(value: Any, label: str, source: str | None) -> tuple[tuple[str, float], ...]:
    """Route-level sampling defaults (applied only when the client omits a key)."""
    if value is None:
        return ()
    data = _mapping(value, label, source)
    unknown = sorted(set(data) - set(_SAMPLING_RANGES))
    if unknown:
        raise _error(source, f"{label} has unsupported key(s): {', '.join(unknown)}")
    parsed: list[tuple[str, float]] = []
    for key, raw in data.items():
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise _error(source, f"{label}.{key} must be a number")
        try:
            number = float(raw)
        except (OverflowError, ValueError):
            raise _error(source, f"{label}.{key} must be finite") from None
        if not math.isfinite(number):
            raise _error(source, f"{label}.{key} must be finite")
        low, high = _SAMPLING_RANGES[key]
        if not (low <= number <= high):
            raise _error(source, f"{label}.{key} must be between {low:g} and {high:g}")
        if key == "top_p" and number <= 0:
            raise _error(source, f"{label}.top_p must be greater than 0")
        parsed.append((key, number))
    return tuple(parsed)


def _parse_model(model_id: str, raw: Any, source: str | None) -> ModelRoute:
    if not _SAFE_NAME.fullmatch(model_id):
        raise _error(source, f"model id '{model_id}' is not a safe identifier")
    data = _mapping(raw, f"models.{model_id}", source)
    unknown = sorted(set(data) - _MODEL_KEYS)
    if unknown:
        raise _error(
            source,
            f"models.{model_id} has unsupported key(s): {', '.join(unknown)}",
        )
    provider = _string(data.get("provider"), f"models.{model_id}.provider", source)
    upstream = _string(
        data.get("upstream_model"),
        f"models.{model_id}.upstream_model",
        source,
        required=False,
    )
    context_length = _positive_int(
        data.get("context_length"), f"models.{model_id}.context_length", source
    )

    def price(field: str) -> float | None:
        value = data.get(field)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _error(source, f"models.{model_id}.{field} must be a finite non-negative number")
        try:
            number = float(value)
        except (OverflowError, ValueError):
            raise _error(
                source, f"models.{model_id}.{field} must be a finite non-negative number"
            ) from None
        if not math.isfinite(number) or number < 0:
            raise _error(source, f"models.{model_id}.{field} must be a finite non-negative number")
        return number

    if "context_length" in data and context_length is None:
        raise _error(source, f"models.{model_id}.context_length must be a positive integer")
    return ModelRoute(
        id=model_id,
        provider=provider,
        upstream_model=upstream or model_id,
        context_length=context_length,
        input_cost_per_million_tokens=price("input_cost_per_million_tokens"),
        output_cost_per_million_tokens=price("output_cost_per_million_tokens"),
        image_cost_usd=price("image_cost_usd"),
        video_cost_per_second_usd=price("video_cost_per_second_usd"),
        audio_cost_per_second_usd=price("audio_cost_per_second_usd"),
        capabilities=_parse_capabilities(
            data.get("capabilities"), f"models.{model_id}.capabilities", source
        ),
        fallback=_parse_fallback(data.get("fallback"), f"models.{model_id}.fallback", source),
        sampling=_parse_sampling(data.get("sampling"), f"models.{model_id}.sampling", source),
    )


def _validate_fallbacks(models: Mapping[str, ModelRoute], source: str | None) -> None:
    for route in models.values():
        for target in route.fallback:
            if target not in models:
                raise _error(
                    source,
                    f"models.{route.id}.fallback references unknown model '{target}'",
                )
            if target == route.id:
                raise _error(source, f"models.{route.id}.fallback cannot reference itself")
            target_route = models[target]
            if "chat" in route.capabilities and not target_route.supports("chat"):
                raise _error(
                    source,
                    f"models.{route.id}.fallback '{target}' must support the chat capability",
                )
            if not target_route.supports_capabilities(route.capabilities):
                raise _error(
                    source,
                    f"models.{route.id}.fallback '{target}' must support capabilities: "
                    + ", ".join(route.capabilities),
                )

    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(model_id: str, path: list[str]) -> None:
        if model_id in visited:
            return
        if model_id in visiting:
            cycle = " -> ".join([*path, model_id])
            raise _error(source, f"fallback cycle detected: {cycle}")
        visiting.add(model_id)
        for target in models[model_id].fallback:
            visit(target, [*path, model_id])
        visiting.remove(model_id)
        visited.add(model_id)

    for model_id in models:
        visit(model_id, [])


def _validate_aliases(
    models: Mapping[str, ModelRoute], aliases: Mapping[str, str], source: str | None
) -> None:
    for alias, target in aliases.items():
        if not _SAFE_NAME.fullmatch(alias):
            raise _error(source, f"alias '{alias}' is not a safe identifier")
        if alias in models:
            raise _error(
                source,
                f"alias '{alias}' collides with a concrete model id; choose a distinct role name",
            )
        route = models.get(target)
        if route is None:
            raise _error(source, f"aliases.{alias} references unknown model '{target}'")
        if not (
            route.supports("chat")
            or route.supports("embeddings")
            or route.supports("image_generation")
            or route.supports("audio_speech")
            or route.supports("audio_transcription")
            or route.supports("video_generation")
            or route.supports("image_to_video")
            or route.supports("text_to_video")
            or route.supports("reranking")
        ):
            raise _error(
                source,
                f"aliases.{alias} target '{target}' must support chat, embeddings, "
                "image_generation, audio_speech, audio_transcription, video_generation, or reranking",
            )


def parse_provider_document(raw: Any, *, source: str | None = None) -> ProviderDocument:
    data = _mapping(raw, "document", source)
    unknown = sorted(set(data) - _TOP_LEVEL_KEYS)
    if unknown:
        raise _error(source, f"unsupported top-level key(s): {', '.join(unknown)}")
    providers_raw = _mapping(data.get("providers"), "providers", source)
    models_raw = _mapping(data.get("models"), "models", source)
    if not providers_raw:
        raise _error(source, "providers must define at least one provider")
    if not models_raw:
        raise _error(source, "models must define at least one model route")
    providers = {
        name: _parse_provider(name, value, source) for name, value in providers_raw.items()
    }
    models = {
        model_id: _parse_model(model_id, value, source) for model_id, value in models_raw.items()
    }
    for route in models.values():
        if route.provider not in providers:
            raise _error(
                source,
                f"models.{route.id}.provider '{route.provider}' is not defined",
            )
    _validate_fallbacks(models, source)
    aliases_raw = _mapping(data.get("aliases"), "aliases", source)
    aliases = {
        name: _string(target, f"aliases.{name}", source) for name, target in aliases_raw.items()
    }
    _validate_aliases(models, aliases, source)

    model_roles_raw = _mapping(data.get("model_roles"), "model_roles", source)
    allowed_roles = {"smaller", "coding", "remote"}
    unknown_roles = sorted(set(model_roles_raw) - allowed_roles)
    if unknown_roles:
        raise _error(source, f"model_roles has unsupported key(s): {', '.join(unknown_roles)}")
    model_roles: dict[str, str] = {}
    for role, target in model_roles_raw.items():
        if target is None or (isinstance(target, str) and not target.strip()):
            continue
        target = _string(target, f"model_roles.{role}", source)
        if target not in models and target not in aliases:
            raise _error(source, f"model_roles.{role} references unknown model/alias '{target}'")
        model_roles[role] = target

    workloads_raw = _mapping(data.get("workloads"), "workloads", source)
    workloads: dict[str, dict[str, Any]] = {}
    for name, value in workloads_raw.items():
        if not _SAFE_NAME.fullmatch(name):
            raise _error(source, f"workload '{name}' is not a safe identifier")
        workloads[name] = _mapping(value, f"workloads.{name}", source)

    embedding_model = data.get("embedding_model")
    if embedding_model is not None:
        embedding_model = _string(embedding_model, "embedding_model", source)
        embedding_route = models.get(embedding_model)
        if embedding_route is None:
            raise _error(
                source,
                f"embedding_model '{embedding_model}' is not defined in models",
            )
        if not embedding_route.supports("embeddings"):
            raise _error(
                source,
                f"embedding_model '{embedding_model}' does not declare the embeddings capability",
            )
    return ProviderDocument(
        providers=providers,
        models=models,
        aliases=aliases,
        embedding_model=embedding_model,
        model_roles=model_roles,
        workloads=workloads,
        source=source,
    )


_cache_lock = threading.Lock()
_cache: dict[Path, tuple[tuple[int, int], ProviderDocument]] = {}


def load_provider_document(path: Path | None) -> ProviderDocument | None:
    """Load and validate a provider document, caching by path mtime and size."""
    if path is None:
        return None
    resolved = Path(path).expanduser()
    try:
        stat = resolved.stat()
    except OSError as exc:
        raise ProviderConfigError(
            f"unable to read provider configuration '{resolved}': {exc}"
        ) from exc
    stamp = (stat.st_mtime_ns, stat.st_size)
    with _cache_lock:
        cached = _cache.get(resolved)
        if cached is not None and cached[0] == stamp:
            return cached[1]
    try:
        raw = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ProviderConfigError(
            f"unable to read provider configuration '{resolved}': {exc}"
        ) from exc
    except yaml.YAMLError as exc:
        raise ProviderConfigError(
            f"unable to parse provider configuration '{resolved}': {exc}"
        ) from exc
    document = parse_provider_document(raw, source=str(resolved))
    with _cache_lock:
        _cache[resolved] = (stamp, document)
    return document


def clear_provider_cache() -> None:
    """Test helper: drop parsed documents so a rewritten file is re-read."""
    with _cache_lock:
        _cache.clear()
