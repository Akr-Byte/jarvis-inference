from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

from .config import settings
from .errors import InferenceError


@dataclass(frozen=True)
class ModelSpec:
    id: str
    thinking: bool = False


@dataclass
class _ProviderState:
    available: set[str] = field(default_factory=set)
    loaded: set[str] = field(default_factory=set)
    last_refresh: float = 0.0


# Model families that accept Ollama's `think` parameter. Sending `think` to a
# non-thinking model makes every request fail with a backend 400 (GW-10).
THINKING_MODEL_FAMILIES = frozenset({"qwen3", "qwen3.5", "deepseek-r1", "gpt-oss"})


def supports_thinking(model: str) -> bool:
    """Whether the model family accepts an explicit `think` flag.

    Matches the family token, `family-size` forms (e.g. `qwen3-30b-a3b-q6`,
    `qwen3.5-9b`) and `family:tag` forms (`qwen3:8b`).
    """
    family = model.split(":", 1)[0].strip().lower()
    base = family.split("-", 1)[0]
    if family in THINKING_MODEL_FAMILIES or base in THINKING_MODEL_FAMILIES:
        return True
    return any(family.startswith(prefix) for prefix in THINKING_MODEL_FAMILIES)


class ModelManager:
    def __init__(self) -> None:
        self._lock = Lock()
        self._refresh_lock = asyncio.Lock()
        self._refresh_locks: dict[str, asyncio.Lock] = {}
        self._active: str | None = None
        self._available: set[str] = set()
        self._loaded: set[str] = set()
        self._last_refresh = 0.0
        self._last_load: dict[str, float] = {}
        self._last_unload: dict[str, float] = {}
        self._warm_requests = 0
        self._cold_requests = 0
        self._provider_states: dict[str, _ProviderState] = {}

    def _spec(self, model: str, allowed: tuple[str, ...]) -> ModelSpec:
        if model not in allowed:
            raise InferenceError(
                "UNKNOWN_MODEL",
                f"Unknown model '{model}'. Use one of: {', '.join(settings.models)}",
                False,
                400,
            )
        return ModelSpec(model, thinking=supports_thinking(model))

    def validate(self, model: str) -> ModelSpec:
        from inference.profiles import canonical_model_reference

        resolved = canonical_model_reference(model)
        resolved = settings.model_aliases.get(resolved, resolved)
        return self._spec(resolved, settings.inference_models)

    def validate_chat(self, model: str) -> ModelSpec:
        # Role aliases (providers.yaml `aliases:`) and semantic profile
        # selectors resolve to their concrete target here — the single gate
        # every chat path funnels through.
        from inference.profiles import canonical_model_reference

        resolved = canonical_model_reference(model)
        resolved = settings.model_aliases.get(resolved, resolved)
        return self._spec(resolved, settings.models)

    async def _fetch_models(self, backend: Any) -> tuple[set[str], set[str]]:
        available_fn = getattr(backend, "available_models", None)
        if not callable(available_fn):
            # Service backends without a model catalog still have to refresh
            # successfully so their health-based availability can be assessed.
            return set(), set()
        available = set(await available_fn())
        if (
            getattr(backend, "reuse_model_catalog", False)
            or getattr(backend, "name", "") == "llama.cpp"
        ):
            # llama-server and generic OpenAI-compatible providers expose the
            # same catalog for available and loaded models.
            loaded = set(available)
        else:
            loaded_fn = getattr(backend, "loaded_models", None)
            loaded = set(await loaded_fn()) if callable(loaded_fn) else set(available)
        return available, loaded

    def _refresh_lock_for(self, cache_key: str | None) -> asyncio.Lock:
        key = cache_key or "__legacy__"
        with self._lock:
            lock = self._refresh_locks.get(key)
            if lock is None:
                lock = asyncio.Lock()
                self._refresh_locks[key] = lock
            return lock

    async def refresh(
        self, backend: Any, force: bool = False, cache_key: str | None = None
    ) -> bool:
        async with self._refresh_lock_for(cache_key):
            now = time.monotonic()
            if cache_key is None:
                if not force and now - self._last_refresh < settings.model_refresh_seconds:
                    return True
                previous_loaded = self._loaded
            else:
                state = self._provider_states.setdefault(cache_key, _ProviderState())
                if not force and now - state.last_refresh < settings.model_refresh_seconds:
                    return True
                previous_loaded = state.loaded
            try:
                available, loaded = await self._fetch_models(backend)
            except Exception:
                return False
            now = time.monotonic()
            with self._lock:
                for model in loaded - previous_loaded:
                    self._last_load[model] = now
                for model in previous_loaded - loaded:
                    self._last_unload[model] = now
                if cache_key is None:
                    self._available = available
                    self._loaded = loaded
                    self._last_refresh = now
                else:
                    state = self._provider_states.setdefault(cache_key, _ProviderState())
                    state.available = available
                    state.loaded = loaded
                    state.last_refresh = now
            return True

    def _availability(self, cache_key: str | None) -> tuple[set[str], set[str]]:
        with self._lock:
            if cache_key is None:
                return set(self._available), set(self._loaded)
            state = self._provider_states.get(cache_key)
            if state is None:
                return set(), set()
            return set(state.available), set(state.loaded)

    def available_models_for(self, cache_key: str | None) -> set[str]:
        return self._availability(cache_key)[0]

    async def ensure_available(
        self,
        backend: Any,
        model: str,
        *,
        public: str | None = None,
        cache_key: str | None = None,
    ) -> bool:
        public_model = public or model
        self.validate(public_model)
        refreshed = await self.refresh(backend, cache_key=cache_key)
        if not refreshed:
            raise InferenceError(
                "BACKEND_UNAVAILABLE",
                "Unable to query backend model state",
                True,
                503,
                safe_to_retry=True,
            )
        available, loaded = self._availability(cache_key)
        if model not in available:
            raise InferenceError(
                "MODEL_UNAVAILABLE",
                f"Model '{public_model}' is configured but not installed on the backend",
                True,
                503,
                safe_to_retry=True,
            )
        return model in loaded

    def activate(self, model: str, warm: bool) -> None:
        self.validate(model)
        with self._lock:
            self._active = model
            if warm:
                self._warm_requests += 1
            else:
                self._cold_requests += 1

    def record_loaded(self, model: str, *, cache_key: str | None = None) -> None:
        now = time.monotonic()
        with self._lock:
            if cache_key is None:
                if settings.max_loaded_models <= 1:
                    for previous in tuple(self._loaded):
                        if previous != model:
                            self._last_unload[previous] = now
                    self._loaded = {model}
                else:
                    self._loaded.add(model)
            else:
                state = self._provider_states.setdefault(cache_key, _ProviderState())
                state.loaded.add(model)
            self._last_load[model] = self._last_load.get(model, now)

    def record_unloaded(self, model: str, *, cache_key: str | None = None) -> None:
        now = time.monotonic()
        with self._lock:
            if cache_key is None:
                self._loaded.discard(model)
            else:
                state = self._provider_states.get(cache_key)
                if state is not None:
                    state.loaded.discard(model)
            self._last_unload[model] = now

    def status(self) -> dict[str, object]:
        with self._lock:
            available = set(self._available)
            loaded = set(self._loaded)
            provider_models: dict[str, dict[str, object]] = {}
            for key, state in self._provider_states.items():
                available |= state.available
                loaded |= state.loaded
                provider_models[key] = {
                    "available": sorted(state.available),
                    "loaded": sorted(state.loaded),
                    "last_refresh_seconds_ago": (
                        round(max(0.0, time.monotonic() - state.last_refresh), 2)
                        if state.last_refresh
                        else None
                    ),
                }
            loaded_sorted = sorted(loaded)
            return {
                "active_model": self._active,
                "configured_models": list(settings.models),
                "available_models": sorted(available),
                "loaded_models": loaded_sorted,
                "warm_models": loaded_sorted,
                "max_loaded_models": settings.max_loaded_models,
                "warm_requests": self._warm_requests,
                "cold_requests": self._cold_requests,
                "last_refresh_seconds_ago": (
                    round(max(0.0, time.monotonic() - self._last_refresh), 2)
                    if self._last_refresh
                    else None
                ),
                "provider_models": provider_models,
            }


model_manager = ModelManager()
