"""Provider runtime registry and factory."""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from inference.backends.anthropic import AnthropicBackend
from inference.backends.gemini import GeminiBackend
from inference.backends.ik_llamacpp import IkLlamaCppBackend
from inference.backends.kling import KlingVideoBackend
from inference.backends.llamacpp import LlamaCppBackend
from inference.backends.local_video import LocalVideoBackend
from inference.backends.ollama import OllamaBackend
from inference.backends.openai_compatible import OpenAICompatibleBackend
from inference.backends.runway import RunwayVideoBackend
from inference.circuit import CircuitBreaker
from inference.provider_config import (
    ModelRoute,
    ProviderConfig,
    ProviderConfigError,
    ProviderDocument,
    load_provider_document,
)


def _read_secret(config: ProviderConfig) -> str | None:
    if config.api_key_env:
        value = os.getenv(config.api_key_env, "").strip()
        if not value:
            if config.required:
                raise ProviderConfigError(
                    f"provider '{config.name}' requires environment variable "
                    f"{config.api_key_env} to be set"
                )
            return None
        return value
    if config.api_key_file:
        path = Path(config.api_key_file).expanduser()
        try:
            value = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            if not config.required:
                return None
            raise ProviderConfigError(
                f"provider '{config.name}' could not read api_key_file: {exc}"
            ) from exc
        if not value:
            if not config.required:
                return None
            raise ProviderConfigError(f"provider '{config.name}' api_key_file is empty")
        return value
    return None


@dataclass
class ProviderRuntime:
    config: ProviderConfig
    backend: Any
    circuit: CircuitBreaker
    semaphore: asyncio.Semaphore | None = None
    cache_key: str = ""
    last_health: bool | None = None
    last_health_at: float | None = None
    models: list[str] = field(default_factory=list)
    required: bool = True
    timeout_seconds: float | None = None
    connect_timeout_seconds: float | None = None

    @property
    def name(self) -> str:
        return self.config.name

    async def check_health(self) -> bool:
        healthy = await self.backend.health()
        self.last_health = healthy
        self.last_health_at = time.time()
        return healthy

    def status(self) -> dict[str, Any]:
        return {
            "type": self.config.type,
            "base_url": self.config.base_url or None,
            "models": list(self.models),
            "max_concurrency": self.config.max_concurrency,
            "concurrency_limit": self.config.max_concurrency,
            "timeout_seconds": self.timeout_seconds,
            "connect_timeout_seconds": self.connect_timeout_seconds,
            "required": self.required,
            "health": self.last_health,
            "health_checked_seconds_ago": (
                round(max(0.0, time.time() - self.last_health_at), 2)
                if self.last_health_at
                else None
            ),
            "circuit": self.circuit.status(),
        }


class ProviderRegistry:
    def __init__(self, document: ProviderDocument, settings: Any) -> None:
        max_context = int(getattr(settings, "max_context_length", 0) or 0)
        if max_context > 0:
            for route in document.models.values():
                if route.context_length is not None and route.context_length > max_context:
                    raise ProviderConfigError(
                        f"models.{route.id}.context_length ({route.context_length}) exceeds "
                        f"MAX_CONTEXT_LENGTH ({max_context})"
                    )
        self.document = document
        self.source = document.source
        self.routes: dict[str, ModelRoute] = dict(document.models)
        self.aliases: dict[str, str] = dict(getattr(document, "aliases", {}) or {})
        self.providers: dict[str, ProviderRuntime] = {}
        self.embedding_model = document.default_embedding_model
        self._settings = settings
        self._build()

    @classmethod
    def from_settings(cls, settings: Any) -> ProviderRegistry | None:
        document = load_provider_document(settings.providers_config_file)
        if document is None or not document.models:
            return None
        return cls(document, settings)

    def _build(self) -> None:
        settings = self._settings
        for config in self.document.providers.values():
            api_key = _read_secret(config)
            timeout = config.timeout_seconds or settings.backend_http_timeout_seconds
            connect_timeout = config.connect_timeout_seconds or min(10.0, timeout)
            connections = config.max_concurrency or settings.max_concurrent_requests
            backend: Any
            if config.type == "ollama":
                backend = OllamaBackend(
                    config.base_url or None,
                    timeout_seconds=timeout,
                    max_connections=connections,
                    api_key=api_key,
                    connect_timeout_seconds=config.connect_timeout_seconds,
                    max_batch_size=config.max_batch_size,
                )
            elif config.type == "llamacpp":
                backend = LlamaCppBackend(
                    config.base_url or None,
                    timeout_seconds=timeout,
                    max_connections=connections,
                    api_key=api_key,
                    connect_timeout_seconds=config.connect_timeout_seconds,
                    max_batch_size=config.max_batch_size,
                )
            elif config.type == "ik_llamacpp":
                backend = IkLlamaCppBackend(
                    config.base_url or None,
                    timeout_seconds=timeout,
                    max_connections=connections,
                    api_key=api_key,
                    connect_timeout_seconds=config.connect_timeout_seconds,
                    max_batch_size=config.max_batch_size,
                )
            elif config.type == "anthropic":
                backend = AnthropicBackend(
                    config.base_url,
                    api_key=api_key,
                    timeout_seconds=timeout,
                    connect_timeout_seconds=config.connect_timeout_seconds,
                    max_connections=connections,
                    name=config.name,
                    max_batch_size=config.max_batch_size,
                )
            elif config.type == "kling":
                backend = KlingVideoBackend(
                    config.base_url, api_key=api_key, timeout_seconds=timeout
                )
            elif config.type == "runway":
                backend = RunwayVideoBackend(
                    config.base_url, api_key=api_key, timeout_seconds=timeout
                )
            elif config.type == "local_video":
                backend = LocalVideoBackend(
                    config.model_path or "wan-local",
                    timeout_seconds=timeout,
                    base_url=config.base_url,
                    api_key=api_key or "",
                )
            elif config.type == "gemini":
                backend = GeminiBackend(
                    config.base_url,
                    api_key=api_key,
                    timeout_seconds=timeout,
                    connect_timeout_seconds=config.connect_timeout_seconds,
                    max_connections=connections,
                    name=config.name,
                    max_batch_size=config.max_batch_size,
                )
            else:
                backend = OpenAICompatibleBackend(
                    config.base_url,
                    api_key=api_key,
                    timeout_seconds=timeout,
                    connect_timeout_seconds=config.connect_timeout_seconds,
                    max_connections=connections,
                    name=config.name,
                    max_batch_size=config.max_batch_size,
                )
            circuit = CircuitBreaker(
                config.circuit_failure_threshold or settings.circuit_failure_threshold,
                config.circuit_recovery_seconds or settings.circuit_recovery_seconds,
                settings.circuit_trial_timeout_seconds,
            )
            semaphore = (
                asyncio.Semaphore(config.max_concurrency)
                if config.max_concurrency is not None
                else None
            )
            required = config.required
            models = sorted(
                route.id for route in self.routes.values() if route.provider == config.name
            )
            self.providers[config.name] = ProviderRuntime(
                config=config,
                backend=backend,
                circuit=circuit,
                semaphore=semaphore,
                cache_key=f"provider:{config.name}",
                models=models,
                required=required,
                timeout_seconds=timeout,
                connect_timeout_seconds=connect_timeout,
            )

    def provider(self, name: str) -> ProviderRuntime | None:
        return self.providers.get(name)

    def route(self, model: str) -> ModelRoute | None:
        direct = self.routes.get(model)
        if direct is not None:
            return direct
        target = self.aliases.get(model)
        return self.routes.get(target) if target else None

    def embedding_route(self, model: str) -> ModelRoute | None:
        route = self.route(model)
        if route is not None and route.supports("embeddings"):
            return route
        return None

    def status(self) -> dict[str, Any]:
        return {name: runtime.status() for name, runtime in self.providers.items()}

    async def close(self) -> None:
        for runtime in self.providers.values():
            try:
                await runtime.backend.close()
            except Exception:  # pragma: no cover - shutdown must be best effort
                pass
