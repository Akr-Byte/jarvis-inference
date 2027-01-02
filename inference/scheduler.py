from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from jarvis_core import normalize_usage

from inference.admission import get_local_admission_controller
from inference.backends.llamacpp import LlamaCppBackend
from inference.backends.ollama import OllamaBackend
from inference.circuit import CircuitBreaker, CircuitOpenError, CircuitState
from inference.config import settings
from inference.errors import InferenceError
from inference.errors import safe_exc_text as _safe_exc_text
from inference.metrics import (
    ACTIVE_MODEL,
    ACTIVE_REQUEST_AGE,
    ACTIVE_REQUESTS,
    BACKEND_ERRORS,
    CANCELLED_REQUESTS,
    CIRCUIT_STATE,
    FALLBACKS,
    GENERATION_DURATION,
    LATENCY,
    MODEL_LOAD,
    PROVIDER_ACTIVE,
    PROVIDER_CIRCUIT,
    PROVIDER_CONCURRENCY_LIMIT,
    PROVIDER_ERRORS,
    PROVIDER_HEALTH,
    PROVIDER_LATENCY,
    PROVIDER_REQUESTS,
    QUEUE,
    QUEUE_TIMEOUTS,
    QUEUE_WAIT,
    REQUESTS,
    RESOURCE_REJECTIONS,
    STALE_REQUESTS,
    TOKEN_ESTIMATE_RATIO,
    TOKENS,
    TOKENS_PER_SECOND,
    TTFT,
)
from inference.models import model_manager
from inference.provider_config import ModelRoute
from inference.provider_registry import ProviderRegistry, ProviderRuntime
from inference.resources import admit_request
from inference.runs import arecord_run
from inference.scheduler_context import (  # noqa: F401  (re-exported for callers/tests)
    TOKENIZER_ADMISSION_RATIO,
    _admit_context_window,
    _check_context_window,
    _compact_payload,
    _context_limits,
    _prompt_payload,
    _with_output_budget,
    estimate_prompt_tokens,
    rough_token_estimate,
    split_embedding_chunks,
)
from inference.scheduler_routing import (  # noqa: F401  (re-exported for callers/tests)
    _LEGACY_CAPABILITIES,
    ResolvedRoute,
    _enforce_request_capabilities,
    _has_image_content,
    _require_capability,
)
from inference.shared_store import get_shared_store, shared_store_path

logger = logging.getLogger(__name__)


def _circuit_success(circuit: Any, token: Any = 0) -> None:
    if hasattr(circuit, "resolve_success"):
        circuit.resolve_success(token)
    else:
        circuit.success()


def _circuit_failure(circuit: Any, token: Any = 0) -> None:
    if hasattr(circuit, "resolve_failure"):
        circuit.resolve_failure(token)
    else:
        circuit.failure()


def _circuit_abandon(circuit: Any, token: Any = 0) -> None:
    if hasattr(circuit, "abandon_trial_if"):
        circuit.abandon_trial_if(token)
    elif token:
        circuit.abandon_trial()


class StreamLine(str):
    """A raw SSE line carrying its decoded JSON event for downstream reuse."""

    event: dict[str, Any] | None

    def __new__(cls, raw: str, event: dict[str, Any] | None) -> StreamLine:
        obj = super().__new__(cls, raw)
        obj.event = event
        return obj


@dataclass
class StreamLease:
    """An admitted streaming request whose slot must be released exactly once."""

    model: str
    request_id: str
    released: bool = False
    payload: dict[str, Any] | None = None
    task: asyncio.Task[Any] | None = None
    provider: str | None = None
    backend: Any | None = None
    upstream_model: str | None = None
    protocol: str | None = None
    circuit: CircuitBreaker | None = None
    cache_key: str | None = None
    lease_key: str = ""
    slot_key: str = ""
    queue_seconds: float | None = None
    tenant: str | None = None
    actor: str | None = None
    source: str | None = None
    circuit_trial_started: int = 0
    terminal_status: str | None = None
    error_code: str | None = None
    route_context_length: int | None = None
    allow_fallback: bool = True

    def cancel(self) -> None:
        """Cancel the task driving this stream, if it is still running."""
        if self.task is not None and not self.task.done():
            self.task.cancel()


async def _aclose_quietly(iterator: Any) -> None:
    """Close an async iterator, shielded so cleanup survives cancellation.

    Used for upstream backend streams: on client disconnect the consuming
    generators are cancelled/closed, and without an explicit aclose the
    backend's httpx stream (and the generation behind it) lingers until
    the event-loop asyncgen finalizer runs — or forever at shutdown.
    """
    aclose = getattr(iterator, "aclose", None)
    if aclose is None:
        return
    try:
        await asyncio.wait_for(asyncio.shield(aclose()), timeout=5)
    except Exception:
        pass


class Scheduler:
    def __init__(self, registry: ProviderRegistry | None = None) -> None:
        self._semaphore = asyncio.Semaphore(settings.max_concurrent_requests)
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=settings.max_queue_size)
        self._ollama = OllamaBackend()
        self._llama = LlamaCppBackend()
        self._registry = (
            registry if registry is not None else ProviderRegistry.from_settings(settings)
        )
        self._active: dict[str, dict[str, Any]] = {}
        self._embedding_cache: OrderedDict[tuple[str, str], list[float]] = OrderedDict()
        self._embedding_cache_bytes = 0
        self._leases: dict[str, StreamLease] = {}
        self._model_active: dict[str, int] = {}
        self._provider_active: dict[str, int] = {}
        self._request_counter = 0
        self._sweeper_task: asyncio.Task[None] | None = None
        self._runtime_maintenance = False
        self._circuits = {
            "ollama": CircuitBreaker(
                settings.circuit_failure_threshold,
                settings.circuit_recovery_seconds,
                settings.circuit_trial_timeout_seconds,
            ),
            "llama.cpp": CircuitBreaker(
                settings.circuit_failure_threshold,
                settings.circuit_recovery_seconds,
                settings.circuit_trial_timeout_seconds,
            ),
        }
        if self._registry is not None:
            for runtime in self._registry.providers.values():
                PROVIDER_CONCURRENCY_LIMIT.labels(provider=runtime.name).set(
                    runtime.config.max_concurrency or 0
                )
                self._record_circuit(runtime.circuit, runtime.name)

    @property
    def backend(self) -> OllamaBackend | LlamaCppBackend:
        if self._registry is not None:
            route = self._registry.route(settings.default_model)
            if route is None:
                route = next(iter(self._registry.routes.values()), None)
            if route is not None:
                runtime = self._registry.provider(route.provider)
                if runtime is not None:
                    return runtime.backend
        return self._llama if settings.llamacpp_base_url else self._ollama

    @property
    def circuit(self) -> CircuitBreaker:
        return self._circuit_for(self.backend.name)

    @property
    def registry(self) -> ProviderRegistry | None:
        return self._registry

    @property
    def default_embedding_model(self) -> str:
        return settings.default_embedding_model

    def _circuit_for(self, provider: str) -> CircuitBreaker:
        if provider not in self._circuits:
            self._circuits[provider] = CircuitBreaker(
                settings.circuit_failure_threshold,
                settings.circuit_recovery_seconds,
                settings.circuit_trial_timeout_seconds,
            )
        return self._circuits[provider]

    def _legacy_route(self, model: str) -> ResolvedRoute:
        backend = self._llama if settings.llamacpp_base_url else self._ollama
        provider = backend.name
        # Legacy mode has no provider document, so aliases normally resolve
        # to themselves; if one is configured, map it upstream to its target.
        upstream_model = settings.model_aliases.get(model, model)
        return ResolvedRoute(
            model=model,
            upstream_model=upstream_model,
            provider=provider,
            backend=backend,
            circuit=self._circuit_for(provider),
            protocol=getattr(backend, "protocol", "ollama"),
            capabilities=_LEGACY_CAPABILITIES,
        )

    def _resolve_model(self, model: str) -> ResolvedRoute:
        from inference.profiles import canonical_model_reference

        model = canonical_model_reference(model)
        if self._registry is None:
            return self._legacy_route(model)
        route = self._registry.route(model)
        if route is None or not route.supports("chat"):
            raise InferenceError(
                "UNKNOWN_MODEL",
                f"Unknown chat model '{model}'",
                False,
                400,
            )
        runtime = self._registry.provider(route.provider)
        if runtime is None:
            raise InferenceError(
                "PROVIDER_NOT_CONFIGURED",
                f"Model '{model}' is routed to an undefined provider",
                False,
                503,
            )
        return self._route_for_runtime(route, runtime)

    def _resolve_embedding(self, model: str) -> ResolvedRoute:
        if self._registry is None:
            return self._legacy_route(model)
        route = self._registry.embedding_route(model)
        if route is None:
            configured = ", ".join(settings.embedding_models) or "(none)"
            raise InferenceError(
                "INVALID_EMBEDDING_MODEL",
                f"Model '{model}' is not configured as an embedding model. "
                f"Use one of: {configured}",
                False,
                400,
            )
        runtime = self._registry.provider(route.provider)
        if runtime is None:
            raise InferenceError(
                "PROVIDER_NOT_CONFIGURED",
                f"Model '{model}' is routed to an undefined provider",
                False,
                503,
            )
        return self._route_for_runtime(route, runtime)

    @staticmethod
    def _route_for_runtime(route: ModelRoute, runtime: ProviderRuntime) -> ResolvedRoute:
        return ResolvedRoute(
            model=route.id,
            upstream_model=route.upstream_model,
            provider=runtime.name,
            backend=runtime.backend,
            circuit=runtime.circuit,
            semaphore=runtime.semaphore,
            cache_key=runtime.cache_key,
            protocol=getattr(runtime.backend, "protocol", "openai"),
            fallback=route.fallback,
            route=route,
            capabilities=tuple(route.capabilities),
        )

    def _new_request_id(self) -> str:
        self._request_counter += 1
        return f"inf-{self._request_counter:08d}"

    def _enqueue(self) -> None:
        if self._runtime_maintenance:
            raise InferenceError(
                "RUNTIME_MAINTENANCE",
                "The inference runtime is being changed; retry shortly",
                True,
                503,
            )
        try:
            self._queue.put_nowait(object())
        except asyncio.QueueFull as exc:
            raise InferenceError("QUEUE_FULL", "Inference queue is full", True, 429) from exc
        QUEUE.set(self._queue.qsize())

    def _dequeue(self) -> None:
        """Remove one admitted request from the waiting queue without yielding."""
        self._queue.get_nowait()
        self._queue.task_done()
        QUEUE.set(self._queue.qsize())

    async def _release(self) -> None:
        """Remove a request that exits before acquiring an inference slot."""
        await self._queue.get()
        self._queue.task_done()
        QUEUE.set(self._queue.qsize())

    async def _renew_shared_admission_lease(
        self,
        store: Any,
        owner: str,
        ttl: float,
        scopes: tuple[str, ...],
        request_task: asyncio.Task[Any] | None,
    ) -> None:
        """Keep global and provider leases alive for the lifetime of a request."""
        interval = max(5.0, ttl / 3.0)
        while True:
            await asyncio.sleep(interval)
            try:
                for scope in scopes:
                    if not store.renew_admission_lease(scope, owner, ttl):
                        logger.error("shared admission lease expired before renewal: %s", scope)
                        if request_task is not None and not request_task.done():
                            request_task.cancel()
                        return
            except Exception:
                logger.exception("failed to renew shared admission leases: %s", owner)
                if request_task is not None and not request_task.done():
                    request_task.cancel()
                return

    async def _acquire_slot(
        self,
        model: str,
        enqueued: float,
        request_id: str,
        route: ResolvedRoute | None = None,
        *,
        kind: str = "chat",
        tenant: str | None = None,
        actor: str | None = None,
        source: str | None = None,
        deadline: float | None = None,
        weight: int = 1,
    ) -> str:
        # One deadline governs both waits (and any fallback re-acquire):
        # previously each wait got a fresh queue_timeout budget, so worst-case
        # queueing was 2x the configured limit despite the error message.
        if deadline is None:
            deadline = asyncio.get_running_loop().time() + settings.queue_timeout_seconds
        provider_semaphore = route.semaphore if route is not None else None
        provider_limit = None
        registry = getattr(self, "_registry", None)
        if route is not None and registry is not None:
            runtime = registry.provider(route.provider)
            provider_limit = runtime.config.max_concurrency if runtime is not None else None

        try:
            shared_store = get_shared_store()
        except Exception as exc:
            raise InferenceError(
                "SHARED_STORE_UNAVAILABLE",
                "Shared admission storage could not be opened",
                True,
                503,
            ) from exc
        if shared_store_path() and shared_store is None:
            raise InferenceError(
                "SHARED_STORE_UNAVAILABLE",
                "Shared admission storage is configured but unavailable",
                True,
                503,
            )

        shared_lease_owner: str | None = None
        shared_lease_task: asyncio.Task[None] | None = None
        shared_lease_scopes: tuple[str, ...] = ()
        shared_lease_ttl = (
            max(
                settings.chat_timeout_seconds,
                settings.stream_timeout_seconds,
                settings.embedding_timeout_seconds,
                settings.backend_http_timeout_seconds,
                settings.ocr_timeout_seconds,
            )
            + 300.0
        )
        acquired_scopes: list[str] = []
        if shared_store is not None:
            shared_lease_owner = f"{os.getpid()}:{uuid.uuid4().hex}"
            scope_limits = [("inference-global", settings.max_concurrent_requests)]
            if provider_limit is not None and route is not None:
                scope_limits.insert(0, (f"inference-provider:{route.provider}", provider_limit))
            try:
                while True:
                    for scope, limit in scope_limits:
                        acquired = await asyncio.to_thread(
                            shared_store.acquire_admission_lease,
                            scope,
                            shared_lease_owner,
                            limit,
                            shared_lease_ttl,
                        )
                        if acquired:
                            acquired_scopes.append(scope)
                        else:
                            break
                    if len(acquired_scopes) == len(scope_limits):
                        break
                    for acquired_scope in acquired_scopes:
                        await asyncio.to_thread(
                            shared_store.release_admission_lease,
                            acquired_scope,
                            shared_lease_owner,
                        )
                    acquired_scopes.clear()
                    remaining = deadline - asyncio.get_running_loop().time()
                    if remaining <= 0:
                        raise TimeoutError
                    await asyncio.sleep(min(0.1, remaining))
                shared_lease_scopes = tuple(acquired_scopes)
            except TimeoutError as exc:
                for acquired_scope in acquired_scopes:
                    try:
                        await asyncio.to_thread(
                            shared_store.release_admission_lease,
                            acquired_scope,
                            shared_lease_owner,
                        )
                    except Exception:
                        pass
                QUEUE_WAIT.labels(model=model).observe(time.perf_counter() - enqueued)
                QUEUE_TIMEOUTS.inc()
                REQUESTS.labels(model=model, status="error").inc()
                raise InferenceError(
                    "QUEUE_TIMEOUT",
                    f"Shared inference capacity wait exceeded {settings.queue_timeout_seconds:.1f}s",
                    True,
                    429,
                ) from exc
            except InferenceError:
                raise
            except Exception as exc:
                for acquired_scope in acquired_scopes:
                    try:
                        await asyncio.to_thread(
                            shared_store.release_admission_lease,
                            acquired_scope,
                            shared_lease_owner,
                        )
                    except Exception:
                        pass
                raise InferenceError(
                    "SHARED_STORE_UNAVAILABLE",
                    "Shared admission storage is temporarily unavailable",
                    True,
                    503,
                ) from exc
            except BaseException:
                for acquired_scope in acquired_scopes:
                    try:
                        await asyncio.to_thread(
                            shared_store.release_admission_lease,
                            acquired_scope,
                            shared_lease_owner,
                        )
                    except Exception:
                        pass
                raise

        local_admission_weight: int | None = None
        local_acquired_provider = False
        local_acquired_global = False
        local_admission = None
        try:
            # Acquire local semaphores after shared lease to avoid holding process-local
            # capacity while waiting on cross-worker coordination.
            if provider_semaphore is not None:
                try:
                    await asyncio.wait_for(
                        provider_semaphore.acquire(),
                        timeout=max(0.0, deadline - asyncio.get_running_loop().time()),
                    )
                except TimeoutError as exc:
                    QUEUE_WAIT.labels(model=model).observe(time.perf_counter() - enqueued)
                    QUEUE_TIMEOUTS.inc()
                    REQUESTS.labels(model=model, status="error").inc()
                    raise InferenceError(
                        "QUEUE_TIMEOUT",
                        f"Provider queue wait exceeded {settings.queue_timeout_seconds:.1f}s",
                        True,
                        429,
                    ) from exc
                local_acquired_provider = True
            try:
                await asyncio.wait_for(
                    self._semaphore.acquire(),
                    timeout=max(0.0, deadline - asyncio.get_running_loop().time()),
                )
            except TimeoutError as exc:
                QUEUE_WAIT.labels(model=model).observe(time.perf_counter() - enqueued)
                QUEUE_TIMEOUTS.inc()
                REQUESTS.labels(model=model, status="error").inc()
                raise InferenceError(
                    "QUEUE_TIMEOUT",
                    f"Inference queue wait exceeded {settings.queue_timeout_seconds:.1f}s",
                    True,
                    429,
                ) from exc
            local_acquired_global = True
            local_admission = get_local_admission_controller(settings.max_concurrent_requests)
            try:
                local_admission_weight = await local_admission.acquire(
                    weight,
                    timeout=max(0.0, deadline - asyncio.get_running_loop().time()),
                )
            except TimeoutError as exc:
                QUEUE_WAIT.labels(model=model).observe(time.perf_counter() - enqueued)
                QUEUE_TIMEOUTS.inc()
                REQUESTS.labels(model=model, status="error").inc()
                raise InferenceError(
                    "QUEUE_TIMEOUT",
                    f"Global admission wait exceeded {settings.queue_timeout_seconds:.1f}s",
                    True,
                    429,
                ) from exc
        except BaseException:
            if local_admission is not None and local_admission_weight is not None:
                local_admission.release(local_admission_weight)
            if local_acquired_global:
                self._semaphore.release()
            if local_acquired_provider and provider_semaphore is not None:
                provider_semaphore.release()
            if shared_store is not None and shared_lease_owner:
                for acquired_scope in shared_lease_scopes:
                    try:
                        await asyncio.to_thread(
                            shared_store.release_admission_lease,
                            acquired_scope,
                            shared_lease_owner,
                        )
                    except Exception:
                        logger.exception(
                            "failed to release shared admission lease after local wait failure: %s",
                            shared_lease_owner,
                        )
            raise

        if shared_store is not None and shared_lease_owner:
            shared_lease_task = asyncio.create_task(
                self._renew_shared_admission_lease(
                    shared_store,
                    shared_lease_owner,
                    shared_lease_ttl,
                    shared_lease_scopes,
                    asyncio.current_task(),
                ),
                name=f"admission-lease-{shared_lease_owner}",
            )
        # Publish the weight used by weighted local admission in the active entry.
        provider = route.provider if route is not None else self.backend.name
        QUEUE_WAIT.labels(model=model).observe(time.perf_counter() - enqueued)
        # Unique internal slot key: a caller-supplied `request_id` may collide
        # across concurrent requests and must not overwrite an active entry or
        # unbalance semaphore accounting. Echoed `request_id` stays separate.
        slot_key = request_id
        suffix = 0
        while slot_key in self._active:
            suffix += 1
            slot_key = f"{request_id}#{suffix}"
        self._active[slot_key] = {
            "request_id": request_id,
            "slot_key": slot_key,
            "model": model,
            "backend": provider,
            "provider": provider,
            "provider_semaphore": provider_semaphore,
            "local_admission": local_admission,
            "local_admission_weight": local_admission_weight,
            "weight": weight,
            "shared_lease_owner": shared_lease_owner,
            "shared_lease_task": shared_lease_task,
            "shared_lease_scopes": shared_lease_scopes,
            "started_at": time.time(),
            "started_monotonic": time.perf_counter(),
            "last_progress_monotonic": time.perf_counter(),
            "kind": kind,
            "tenant": tenant,
            "actor": actor,
            "source": source or "unknown",
            "streamed_chunks": 0,
            "streamed_chars": 0,
        }
        ACTIVE_REQUESTS.inc()
        self._provider_active[provider] = self._provider_active.get(provider, 0) + 1
        PROVIDER_ACTIVE.labels(provider=provider).set(self._provider_active[provider])
        # Recompute the oldest-active gauge across ALL active entries instead
        # of stomping it to zero on every admission (GW-20).
        if self._active:
            oldest = min(entry["started_monotonic"] for entry in self._active.values())
            ACTIVE_REQUEST_AGE.set(max(0.0, time.perf_counter() - oldest))
        else:
            ACTIVE_REQUEST_AGE.set(0)
        return slot_key

    def _note_stream_progress(self, slot_key: str, content: str = "") -> None:
        """Credit one streamed chunk to the active entry (dashboard visibility).

        Backends emit roughly one chunk per generated token (llama.cpp SSE
        tokens, Ollama fragments), so the chunk count is a live *estimate*
        of completion tokens until the terminal usage event lands. Entries
        are at most MAX_CONCURRENT_REQUESTS, so the scan is trivial.
        """
        entry = getattr(self, "_active", {}).get(slot_key)
        if entry is None:
            # Backcompat for callers passing the echoed request_id — only
            # when it identifies exactly one active entry.
            matches = [
                candidate
                for candidate in getattr(self, "_active", {}).values()
                if candidate.get("request_id") == slot_key
            ]
            if len(matches) == 1:
                entry = matches[0]
        if entry is None:
            return
        entry["streamed_chunks"] = int(entry.get("streamed_chunks") or 0) + 1
        entry["streamed_chars"] = int(entry.get("streamed_chars") or 0) + len(content)
        entry["last_progress_monotonic"] = time.perf_counter()

    @staticmethod
    def _apply_sampling_defaults(payload: dict[str, Any], route: ResolvedRoute) -> dict[str, Any]:
        """Fill route-level sampling defaults the client omitted (client wins)."""
        model_route = getattr(route, "route", None)
        sampling = getattr(model_route, "sampling", ()) or ()
        if not sampling:
            return payload
        out = dict(payload)
        for key, value in sampling:
            out.setdefault(key, value)
        return out

    @staticmethod
    def _observe_estimate_ratio(
        model: str, payload: dict[str, Any], actual_prompt_tokens: int | None
    ) -> None:
        """Calibration trail: backend-reported prompt tokens vs heuristic estimate."""
        if not actual_prompt_tokens:
            return
        try:
            estimated = estimate_prompt_tokens(
                _prompt_payload(payload) or payload.get("messages", [])
            )
        except Exception:
            return
        if estimated > 0:
            TOKEN_ESTIMATE_RATIO.labels(model=model).observe(actual_prompt_tokens / estimated)

    def _release_provider_entry(self, entry: dict[str, Any]) -> None:
        provider_semaphore = entry.get("provider_semaphore")
        if provider_semaphore is not None:
            provider_semaphore.release()
        provider = entry.get("provider")
        if provider:
            count = max(0, self._provider_active.get(provider, 0) - 1)
            if count:
                self._provider_active[provider] = count
            else:
                self._provider_active.pop(provider, None)
            PROVIDER_ACTIVE.labels(provider=provider).set(count)

    def _release_shared_admission(self, entry: dict[str, Any]) -> None:
        """Stop lease renewal and release every shared reservation for an entry."""
        local_admission = entry.get("local_admission")
        local_weight = entry.get("local_admission_weight")
        if local_admission is not None and local_weight:
            try:
                local_admission.release(local_weight)
            except Exception:
                logger.exception("failed to release local weighted admission")
        lease_task = entry.get("shared_lease_task")
        if lease_task is not None and not lease_task.done():
            lease_task.cancel()
        lease_owner = entry.get("shared_lease_owner")
        if not lease_owner:
            return
        try:
            store = get_shared_store()
            if store is not None:
                for scope in entry.get("shared_lease_scopes", ("inference-global",)):
                    store.release_admission_lease(scope, lease_owner)
        except Exception:
            logger.exception("failed to release shared admission lease: %s", lease_owner)

    def _release_slot(self, slot_key: str, model: str) -> None:
        # Direct slot-key pop only: callers thread the exact key returned by
        # _acquire_slot, so duplicate client request IDs can never release the
        # WRONG request's slot/semaphores.
        entry = self._active.pop(slot_key, None)
        if entry is None:
            # The slot was already reclaimed by the stale sweeper (GW-15);
            # releasing again would double-count the semaphore.
            return
        self._semaphore.release()
        self._release_provider_entry(entry)
        self._release_shared_admission(entry)
        ACTIVE_REQUESTS.dec()
        if self._active:
            oldest = min(item["started_monotonic"] for item in self._active.values())
            ACTIVE_REQUEST_AGE.set(max(0.0, time.perf_counter() - oldest))
        else:
            ACTIVE_REQUEST_AGE.set(0)

    def _activate_model(self, model: str) -> None:
        """Count active requests per model so concurrency>1 stays accurate."""
        count = self._model_active.get(model, 0) + 1
        self._model_active[model] = count
        ACTIVE_MODEL.labels(model=model).set(count)

    def _deactivate_model(self, model: str) -> None:
        count = max(0, self._model_active.get(model, 0) - 1)
        if count:
            self._model_active[model] = count
        else:
            self._model_active.pop(model, None)
        ACTIVE_MODEL.labels(model=model).set(count)

    @staticmethod
    def _prepare_budget_seconds() -> float:
        """Upper bound for model load/prepare before execution starts."""
        return min(max(0.0, settings.chat_timeout_seconds), 300.0)

    @property
    def stale_request_seconds(self) -> float:
        """Age after which an active slot must belong to an abandoned request.

        A live request may spend the prepare budget (model load/availability)
        and then its full execution timeout, so reclaiming at 1.1x execution
        alone killed live requests on large prepare budgets. Embeddings add
        their own execution timeout to the prepare budget.
        """
        prepare = self._prepare_budget_seconds()
        execution = max(
            settings.chat_timeout_seconds,
            settings.stream_timeout_seconds,
            prepare + settings.embedding_timeout_seconds,
        )
        return 1.1 * (prepare + execution)

    def sweep_stale(self) -> list[str]:
        """Reclaim slots held by abandoned requests (GW-15).

        Streams are swept on IDLE age (no chunk progress), matching the
        per-chunk idle deadline in the read loop: a stream still producing
        tokens is never killed for being old, however long its total
        generation runs. Non-streaming kinds use total age against prepare +
        execution budgets. Returns swept keys.
        """
        now = time.perf_counter()
        swept: list[str] = []
        prepare_budget = self._prepare_budget_seconds()
        for slot_key, entry in list(self._active.items()):
            kind = entry.get("kind") or "chat"
            started = entry["started_monotonic"]
            if kind == "stream":
                last = entry.get("last_progress_monotonic") or started
                # No chunk yet -> the read loop allows the chat-timeout TTFT
                # budget (prefill) after prepare; only idle AFTER the first
                # chunk is bounded by the stream timeout. Count chunks instead
                # of comparing timestamps: started/last_progress are two
                # separate clock reads and are never exactly equal.
                idle_limit = settings.stream_timeout_seconds
                if int(entry.get("streamed_chunks") or 0) == 0:
                    idle_limit = prepare_budget + max(idle_limit, settings.chat_timeout_seconds)
                if now - last <= 1.1 * idle_limit:
                    continue
            elif kind == "embeddings":
                # Model load/prepare can consume the full prepare budget before
                # the embedding call's own timeout starts.
                if now - started <= 1.1 * (settings.embedding_timeout_seconds + prepare_budget):
                    continue
            else:
                execution_limit = {
                    "image": settings.sd_timeout_seconds,
                    "audio_speech": settings.tts_timeout_seconds,
                    "audio_transcription": settings.whisper_timeout_seconds,
                    "ocr": settings.ocr_timeout_seconds,
                }.get(kind, settings.chat_timeout_seconds)
                if now - started <= 1.1 * (prepare_budget + execution_limit):
                    continue
            model = entry["model"]
            self._active.pop(slot_key, None)
            self._semaphore.release()
            self._release_provider_entry(entry)
            self._release_shared_admission(entry)
            ACTIVE_REQUESTS.dec()
            STALE_REQUESTS.inc()
            swept.append(slot_key)
            lease = None
            lease_key_found = None
            for key, value in list(self._leases.items()):
                # Match on the unique slot key: a client-supplied
                # request_id may duplicate across concurrent requests, and
                # cancelling by request_id swept the *healthy* duplicate.
                if getattr(value, "slot_key", "") == slot_key:
                    lease_key_found = key
                    lease = value
                    break
            if lease is None:
                # Legacy leases without a slot_key: fall back to request_id
                # only when it identifies exactly one lease.
                matches = [
                    (key, value)
                    for key, value in list(self._leases.items())
                    if not getattr(value, "slot_key", "")
                    and value.request_id == entry.get("request_id")
                ]
                if len(matches) == 1:
                    lease_key_found, lease = matches[0]
            if lease is not None and lease_key_found is not None:
                self._leases.pop(lease_key_found, None)
                # The sweep already released the slot. Marking the lease released
                # prevents a late `release_stream` from releasing it twice, and
                # cancelling the driving task stops the abandoned backend
                # generation; cancelling also runs the request's own cleanup.
                lease.released = True
                lease.cancel()
                # Balance this swept streaming request's `_activate_model`
                # increment; its own `_deactivate_model` is suppressed by
                # `lease.released`, and other same-model requests are untouched.
                self._deactivate_model(model)
            elif not any(other["model"] == model for other in self._active.values()):
                self._model_active.pop(model, None)
                ACTIVE_MODEL.labels(model=model).set(0)
        if self._active:
            oldest = min(item["started_monotonic"] for item in self._active.values())
            ACTIVE_REQUEST_AGE.set(max(0.0, time.perf_counter() - oldest))
        else:
            ACTIVE_REQUEST_AGE.set(0)
        if swept:
            logger.warning("swept stale inference slots: %s", ",".join(swept))
        return swept

    def start_sweeper(self) -> None:
        """Start the background loop that periodically sweeps stale slots."""
        if self._sweeper_task is not None and not self._sweeper_task.done():
            return
        self._sweeper_task = asyncio.create_task(self._sweep_loop(), name="scheduler-sweeper")

    async def _sweep_loop(self) -> None:
        while True:
            await asyncio.sleep(min(30.0, max(5.0, self.stale_request_seconds / 10.0)))
            try:
                self.sweep_stale()
            except Exception:
                logger.exception("stale request sweep failed; continuing")

    def _backend_failure(
        self,
        exc: InferenceError,
        route: ResolvedRoute | None = None,
        *,
        owns_trial: int = 0,
    ) -> None:
        provider = route.provider if route is not None else self.backend.name
        circuit = route.circuit if route is not None else self.circuit
        health_codes = {
            "BACKEND_ERROR",
            "BACKEND_UNAVAILABLE",
            "PROVIDER_UNAVAILABLE",
            "MODEL_TIMEOUT",
            "EMBEDDING_TIMEOUT",
            "INFERENCE_ERROR",
            # A truncated/incomplete stream is a backend health signal, not a
            # success: repeated incomplete streams must trip the circuit.
            "STREAM_INCOMPLETE",
        }
        if exc.code in health_codes:
            # Only trip the circuit for provider-side failures. Non-retryable
            # 4xx errors (bad input/oversized prompt, schema/validation) are
            # caller faults and must not open the circuit for healthy traffic.
            if exc.retryable or exc.status_code >= 500 or exc.code == "STREAM_INCOMPLETE":
                _circuit_failure(circuit, owns_trial)
            else:
                _circuit_abandon(circuit, owns_trial)
            BACKEND_ERRORS.labels(backend=provider, code=exc.code).inc()
            PROVIDER_ERRORS.labels(provider=provider, code=exc.code).inc()
        elif owns_trial:
            # Non-health failure (e.g. context limit/module unavailable) still
            # must resolve a half-open trial this request consumed.
            _circuit_abandon(circuit, owns_trial)
        self._record_circuit(circuit, provider)

    def _record_circuit(
        self, circuit: CircuitBreaker | None = None, provider: str | None = None
    ) -> None:
        circuit = circuit or self.circuit
        provider = provider or self.backend.name
        CIRCUIT_STATE.labels(backend=provider).set(1 if circuit.status()["state"] == "open" else 0)
        PROVIDER_CIRCUIT.labels(provider=provider).set(
            1 if circuit.status()["state"] == "open" else 0
        )

    def _check_circuit(
        self, circuit: CircuitBreaker | None = None, provider: str | None = None
    ) -> int:
        """Admit via circuit; return the consumed half-open trial token (0 if none)."""
        circuit = circuit or self.circuit
        provider = provider or self.backend.name
        was_half_open = circuit.state is CircuitState.HALF_OPEN
        try:
            circuit.allow()
        except CircuitOpenError as exc:
            self._record_circuit(circuit, provider)
            raise InferenceError(
                "CIRCUIT_OPEN",
                "Inference backend is temporarily unavailable",
                True,
                503,
                safe_to_retry=True,
            ) from exc
        if not was_half_open:
            return 0
        if hasattr(circuit, "current_trial_token"):
            return circuit.current_trial_token()
        return 1

    @staticmethod
    async def _record_inference_metrics(
        model: str,
        data: dict[str, Any],
        request_id: str | None = None,
        provider: str | None = None,
        tenant: str | None = None,
        actor: str | None = None,
        source: str | None = None,
        stream: bool = False,
        status: str = "succeeded",
        queue_seconds: float | None = None,
        time_to_first_token_seconds: float | None = None,
        wall_seconds: float | None = None,
        kind: str = "chat",
        record: bool = True,
    ) -> None:
        timing = data.get("_inference") or {}
        load = float(timing.get("load_seconds") or 0)
        generation = float(timing.get("generation_seconds") or 0)
        queue = float(
            queue_seconds if queue_seconds is not None else (timing.get("queue_seconds") or 0)
        )
        if load:
            MODEL_LOAD.labels(model=model).observe(load)
        if generation:
            GENERATION_DURATION.labels(model=model).observe(generation)
        # Tolerant parsing (nested cached/reasoning detail counters,
        # non-numeric coercion) lives in jarvis_core.normalize_usage.
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        _normalized = normalize_usage(usage)
        prompt = _normalized.input_tokens
        completion = _normalized.output_tokens
        total = _normalized.total_tokens
        cached = _normalized.cached_tokens
        reasoning = _normalized.reasoning_tokens
        if completion and generation:
            TOKENS_PER_SECOND.labels(model=model).observe(completion / generation)
        # Prefer real wall-clock latency when available; fall back to a
        # backend-timing estimate (generation + load + queue).
        wall = wall_seconds if wall_seconds is not None else (generation + load + queue)
        latency_ms = int(max(0.0, wall) * 1000)
        total_seconds = max(0.001, wall)
        tps = (
            completion / total_seconds if completion else (total / total_seconds if total else None)
        )
        total_tps = total / total_seconds if total else None
        if not record:
            return
        await arecord_run(
            {
                "run_id": request_id or data.get("id") or "",
                "request_id": request_id or data.get("id") or "",
                "model": model,
                "provider": provider or "",
                "status": status,
                "kind": kind,
                "stream": stream,
                "tenant": tenant,
                "actor": actor,
                "source": source or "unknown",
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": total,
                "cached_tokens": cached,
                "reasoning_tokens": reasoning,
                "latency_ms": latency_ms,
                "queue_seconds": queue or None,
                "load_seconds": load or None,
                "generation_seconds": generation or None,
                "wall_seconds": round(max(0.0, wall), 4),
                "time_to_first_token_seconds": time_to_first_token_seconds,
                "tokens_per_second": tps,
                "total_tokens_per_second": total_tps,
                "usage": usage,
                "timing": timing,
            }
        )

    async def _prepare(self, model: str, *, chat: bool = True) -> tuple[bool, int]:
        route = self._resolve_model(model) if chat else self._resolve_embedding(model)
        if chat:
            model_manager.validate_chat(model)
        else:
            model_manager.validate(model)
        was_half_open = self._check_circuit(route.circuit, route.provider)
        try:
            warm = await asyncio.wait_for(
                model_manager.ensure_available(
                    route.backend,
                    route.upstream_model,
                    public=model,
                    cache_key=route.cache_key,
                ),
                timeout=settings.chat_timeout_seconds
                if settings.chat_timeout_seconds < 30
                else min(settings.chat_timeout_seconds, 300.0),
            )
            return warm, was_half_open
        except asyncio.CancelledError:
            if was_half_open:
                _circuit_abandon(route.circuit, was_half_open)
                self._record_circuit(route.circuit, route.provider)
            raise
        except TimeoutError as exc:
            error = InferenceError("MODEL_TIMEOUT", "model preparation timed out", True, 504)
            self._backend_failure(error, route, owns_trial=was_half_open)
            raise error from exc
        except InferenceError as exc:
            self._backend_failure(exc, route, owns_trial=was_half_open)
            raise

    async def _embed_inputs(self, route: ResolvedRoute, inputs: list[str]) -> list[list[float]]:
        """Embed with exact-match caching + long-input chunking.

        Embeddings are a pure function of (model, text), so cache hits skip
        the backend entirely (bounded LRU; clustering retries re-embed the
        same articles constantly). Inputs over the chunk budget are split
        into <=1500-token pieces (the embed model caps single inputs at
        2048 tokens), embedded in one backend batch, and mean-pooled
        length-weighted + renormalized.
        """
        cache = getattr(self, "_embedding_cache", None)
        results: list[list[float] | None] = [None] * len(inputs)
        pending: dict[int, list[str]] = {}
        for idx, text in enumerate(inputs):
            key = (
                route.model,
                hashlib.sha256(str(text).encode("utf-8")).hexdigest(),
            )
            if cache is not None and key in cache:
                cache.move_to_end(key)
                results[idx] = list(cache[key])
            else:
                pending[idx] = split_embedding_chunks(str(text))
        if pending:
            flat: list[str] = []
            spans: list[tuple[int, list[float]]] = []
            for idx, chunks in pending.items():
                flat.extend(chunks)
                spans.append((idx, [float(rough_token_estimate(c)) for c in chunks]))
            vectors: list[list[float]] = []
            # Normal short inputs: batch like before. Chunked long inputs: send one
            # piece at a time so total tokens stay within server batch/ubatch limits,
            # but issue the single-piece calls concurrently (bounded) instead of
            # serializing hundreds of pieces under the total embedding timeout.
            chunked = any(len(chunks) > 1 for chunks in pending.values())
            backend_batch_limit = max(1, int(getattr(route.backend, "max_batch_size", 32) or 32))
            embed_batch = 1 if chunked else min(32, backend_batch_limit)
            batches = [flat[_off : _off + embed_batch] for _off in range(0, len(flat), embed_batch)]
            if len(batches) == 1:
                vectors.extend(await route.backend.embeddings(route.upstream_model, batches[0]))
            else:
                semaphore = asyncio.Semaphore(4)

                async def _embed_batch(batch: list[str]) -> list[list[float]]:
                    async with semaphore:
                        return await route.backend.embeddings(route.upstream_model, batch)

                tasks = [asyncio.create_task(_embed_batch(batch)) for batch in batches]
                try:
                    results_batches = await asyncio.gather(*tasks)
                except BaseException:
                    for sibling in tasks:
                        sibling.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    raise
                for batch_vectors in results_batches:
                    vectors.extend(batch_vectors)
            if len(vectors) != len(flat):
                raise InferenceError(
                    "BACKEND_ERROR",
                    f"embedding backend returned {len(vectors)} vectors for {len(flat)} inputs",
                    True,
                    503,
                )
            offset = 0
            for idx, weights in spans:
                if len(weights) == 1:
                    # Single chunk: return the backend vector untouched
                    # (no renormalization — preserves prior behavior exactly).
                    pooled = list(vectors[offset])
                else:
                    dim = len(vectors[offset])
                    total_w = sum(weights) or 1.0
                    pooled = [0.0] * dim
                    for j, w in enumerate(weights):
                        vec = vectors[offset + j]
                        scale = w / total_w
                        for d in range(dim):
                            pooled[d] += vec[d] * scale
                    norm = math.sqrt(sum(v * v for v in pooled))
                    if norm > 0:
                        pooled = [v / norm for v in pooled]
                results[idx] = pooled
                offset += len(weights)
                if cache is not None:
                    ckey = (
                        route.model,
                        hashlib.sha256(str(inputs[idx]).encode("utf-8")).hexdigest(),
                    )
                    old_vec = cache.get(ckey)
                    if old_vec is not None:
                        self._embedding_cache_bytes -= len(old_vec) * 28
                    cache[ckey] = list(pooled)
                    self._embedding_cache_bytes += len(pooled) * 28
                    while len(cache) > 1024 or self._embedding_cache_bytes > 64 * 1024 * 1024:
                        _k, _v = cache.popitem(last=False)
                        self._embedding_cache_bytes -= len(_v) * 28
        return [r if r is not None else [] for r in results]

    async def embeddings(
        self,
        model: str,
        inputs: list[str],
        request_id: str | None = None,
        source: str | None = None,
        *,
        tenant: str | None = None,
        actor: str | None = None,
        record: bool = True,
    ) -> list[list[float]]:
        if self._registry is None:
            if self.backend.name == "llama.cpp" and not settings.llamacpp_embeddings:
                raise InferenceError(
                    "CAPABILITY_UNSUPPORTED",
                    "The configured llama.cpp runtime does not enable embeddings",
                    False,
                    400,
                )
            model_manager.validate(model)
            if settings.model_aliases.get(model, model) != settings.embedding_model:
                raise InferenceError(
                    "INVALID_EMBEDDING_MODEL",
                    f"Model '{model}' is not configured as the embedding model",
                    False,
                    400,
                )
            route = self._legacy_route(model)
        else:
            model_manager.validate(model)
            route = self._resolve_embedding(model)
            if not hasattr(route.backend, "embeddings"):
                raise InferenceError(
                    "CAPABILITY_UNSUPPORTED",
                    f"Provider '{route.provider}' does not implement embeddings",
                    False,
                    400,
                )
        if len(inputs) > settings.max_embedding_batch_size:
            raise InferenceError(
                "EMBEDDING_BATCH_TOO_LARGE",
                f"Embedding batch exceeds the limit of {settings.max_embedding_batch_size} inputs",
                False,
                400,
            )
        request_id = request_id or self._new_request_id()
        _cache = getattr(self, "_embedding_cache", None)
        if _cache is not None and inputs:
            _keys = [
                (route.model, hashlib.sha256(str(t).encode("utf-8")).hexdigest()) for t in inputs
            ]
            if all(k in _cache for k in _keys):
                # Full cache hit: skip queue/slot/backend entirely (pure
                # function of model+text), still record + meter the run.
                _hit_started = time.perf_counter()
                vectors = []
                for _k in _keys:
                    _cache.move_to_end(_k)
                    vectors.append(list(_cache[_k]))
                estimated_tokens = max(
                    1,
                    (sum(len(str(item)) for item in inputs) + 2 * len(inputs)) // 3,
                )
                if record:
                    try:
                        await arecord_run(
                            {
                                "run_id": request_id,
                                "request_id": request_id,
                                "model": model,
                                "provider": route.provider,
                                "status": "succeeded",
                                "stream": False,
                                "prompt_tokens": estimated_tokens,
                                "total_tokens": estimated_tokens,
                                "latency_ms": int((time.perf_counter() - _hit_started) * 1000),
                                "kind": "embeddings",
                                "source": source or "unknown",
                                "tenant": tenant,
                                "actor": actor,
                            }
                        )
                    except Exception:
                        logger.debug("record_run failed for cached embeddings", exc_info=True)
                # Cache hits do not exercise the backend; never mutate circuit state.
                REQUESTS.labels(model=model, status="success").inc()
                PROVIDER_REQUESTS.labels(
                    provider=route.provider, model=model, status="success"
                ).inc()
                return vectors
        self._enqueue()
        enqueued = time.perf_counter()
        acquired = False
        queued = True
        trial_started = 0
        started = time.perf_counter()
        try:
            try:
                slot_key = await self._acquire_slot(
                    model, enqueued, request_id, route, kind="embeddings"
                )
                acquired = True
                self._dequeue()
                queued = False
                try:
                    warm, trial_started = await self._prepare(model, chat=False)
                except InferenceError:
                    # `_prepare` records `_backend_failure` + releases the
                    # half-open trial; nothing more to record here (GW-15).
                    REQUESTS.labels(model=model, status="error").inc()
                    PROVIDER_REQUESTS.labels(
                        provider=route.provider, model=model, status="error"
                    ).inc()
                    raise
                try:
                    admit_request()
                except InferenceError:
                    # `_prepare` started a half-open trial; rejecting admission
                    # produces no verdict, so release the trial (GW-15).
                    RESOURCE_REJECTIONS.inc()
                    if trial_started:
                        _circuit_abandon(route.circuit, trial_started)
                    raise
                model_manager.activate(model, warm)
                self._activate_model(model)
                try:
                    vectors = await asyncio.wait_for(
                        self._embed_inputs(route, inputs),
                        timeout=settings.embedding_timeout_seconds,
                    )
                    estimated_tokens = max(
                        1,
                        sum(rough_token_estimate(str(item)) for item in inputs),
                    )
                    if record:
                        try:
                            await arecord_run(
                                {
                                    "run_id": request_id,
                                    "request_id": request_id,
                                    "model": model,
                                    "provider": route.provider,
                                    "status": "succeeded",
                                    "stream": False,
                                    "prompt_tokens": estimated_tokens,
                                    "total_tokens": estimated_tokens,
                                    "latency_ms": int((time.perf_counter() - started) * 1000),
                                    "kind": "embeddings",
                                    "source": source or "unknown",
                                    "tenant": tenant,
                                    "actor": actor,
                                }
                            )
                        except Exception:
                            pass
                    _circuit_success(route.circuit, trial_started)
                    self._record_circuit(route.circuit, route.provider)
                    self._record_loaded(route)
                    REQUESTS.labels(model=model, status="success").inc()
                    PROVIDER_REQUESTS.labels(
                        provider=route.provider, model=model, status="success"
                    ).inc()
                    PROVIDER_LATENCY.labels(provider=route.provider, model=model).observe(
                        time.perf_counter() - started
                    )
                    return vectors
                except InferenceError as exc:
                    self._backend_failure(exc, route, owns_trial=trial_started)
                    REQUESTS.labels(model=model, status="error").inc()
                    PROVIDER_REQUESTS.labels(
                        provider=route.provider, model=model, status="error"
                    ).inc()
                    if record:
                        try:
                            await arecord_run(
                                {
                                    "run_id": request_id,
                                    "request_id": request_id,
                                    "model": model,
                                    "provider": route.provider,
                                    "status": "failed",
                                    "kind": "embeddings",
                                    "source": source or "unknown",
                                    "tenant": tenant,
                                    "actor": actor,
                                    "error": exc.code,
                                    "latency_ms": int((time.perf_counter() - started) * 1000),
                                }
                            )
                        except Exception:
                            pass
                    raise
                except TimeoutError as exc:
                    error = InferenceError(
                        "EMBEDDING_TIMEOUT",
                        f"Embedding request timed out after {settings.embedding_timeout_seconds:.1f}s",
                        True,
                        504,
                    )
                    self._backend_failure(error, route, owns_trial=trial_started)
                    REQUESTS.labels(model=model, status="error").inc()
                    PROVIDER_REQUESTS.labels(
                        provider=route.provider, model=model, status="error"
                    ).inc()
                    if record:
                        try:
                            await arecord_run(
                                {
                                    "run_id": request_id,
                                    "request_id": request_id,
                                    "model": model,
                                    "provider": route.provider,
                                    "status": "failed",
                                    "kind": "embeddings",
                                    "source": source or "unknown",
                                    "tenant": tenant,
                                    "actor": actor,
                                    "error_code": error.code,
                                    "error_message": str(error)[:300],
                                    "error": error.code,
                                    "latency_ms": int((time.perf_counter() - started) * 1000),
                                }
                            )
                        except Exception:
                            pass
                    raise error from exc
                except asyncio.CancelledError:
                    CANCELLED_REQUESTS.labels(kind="embedding").inc()
                    if trial_started:
                        _circuit_abandon(route.circuit, trial_started)
                        trial_started = 0
                    raise
                except Exception as exc:
                    error = InferenceError("INFERENCE_ERROR", _safe_exc_text(exc), True, 503)
                    self._backend_failure(error, route, owns_trial=trial_started)
                    REQUESTS.labels(model=model, status="error").inc()
                    PROVIDER_REQUESTS.labels(
                        provider=route.provider, model=model, status="error"
                    ).inc()
                    if record:
                        try:
                            await arecord_run(
                                {
                                    "run_id": request_id,
                                    "request_id": request_id,
                                    "model": model,
                                    "provider": route.provider,
                                    "status": "failed",
                                    "kind": "embeddings",
                                    "source": source or "unknown",
                                    "tenant": tenant,
                                    "actor": actor,
                                    "error_code": error.code,
                                    "error_message": str(error)[:300],
                                    "error": error.code,
                                    "latency_ms": int((time.perf_counter() - started) * 1000),
                                }
                            )
                        except Exception:
                            pass
                    raise error from exc
                finally:
                    LATENCY.labels(model=model).observe(time.perf_counter() - started)
                    self._deactivate_model(model)
            except asyncio.CancelledError:
                if not acquired:
                    CANCELLED_REQUESTS.labels(kind="queued").inc()
                if trial_started:
                    _circuit_abandon(route.circuit, trial_started)
                raise
        finally:
            if acquired:
                self._release_slot(slot_key, model)
            if queued:
                await self._release()

    def _record_loaded(self, route: ResolvedRoute) -> None:
        if route.cache_key is None:
            model_manager.record_loaded(route.model)
        else:
            model_manager.record_loaded(route.upstream_model, cache_key=route.cache_key)

    async def chat(
        self,
        payload: dict[str, Any],
        request_id: str | None = None,
        tenant: str | None = None,
        actor: str | None = None,
        source: str | None = None,
        allow_fallback: bool = True,
        kind: str = "chat",
        record: bool = True,
    ) -> dict[str, Any]:
        from inference.profiles import (
            apply_profile_guardrails,
            canonical_model_reference,
            resolve_profile_for_request,
        )

        original_model = str(payload.get("model") or settings.default_model)
        profile = resolve_profile_for_request(
            model=original_model,
            profile=payload.get("profile") if isinstance(payload.get("profile"), str) else None,
        )
        model = canonical_model_reference(original_model)
        model_manager.validate_chat(model)
        route = self._resolve_model(model)
        if profile is not None:
            payload = apply_profile_guardrails(profile, payload)
            payload["__jarvis_profile"] = profile.name
        payload = {key: value for key, value in payload.items() if key != "profile"}
        _enforce_request_capabilities(route, payload)
        request_id = request_id or self._new_request_id()
        attempted = {route.model}
        base_payload = dict(payload)
        pending_candidates = list(route.fallback)
        required_capabilities = tuple(route.capabilities)
        compacted_after_overflow = False
        while True:
            in_backend = False
            try:
                route_payload = await _admit_context_window(
                    dict(base_payload),
                    route.backend,
                    model=route.upstream_model,
                    metric_model=route.model,
                    route_context_length=(route.route.context_length if route.route else None),
                )
                route_payload = dict(route_payload)
                route_payload.setdefault("max_tokens", settings.max_output_tokens)
                in_backend = True
                return await self._chat_once(
                    route,
                    route_payload,
                    request_id,
                    tenant=tenant,
                    actor=actor,
                    source=source,
                    kind=kind,
                    record=record,
                )
            except InferenceError as exc:
                if (
                    in_backend
                    and exc.code == "CONTEXT_LIMIT_EXCEEDED"
                    and not compacted_after_overflow
                ):
                    route_ctx = route.route.context_length if route.route else None
                    effective, output_budget = _context_limits(base_payload, route_ctx)
                    compacted = _compact_payload(
                        base_payload, effective, output_budget, force_drop=True
                    )
                    if compacted is not None:
                        compacted_after_overflow = True
                        base_payload = dict(compacted)
                        continue
                allow_unsafe_fallback = (not in_backend) or exc.code == "CONTEXT_LIMIT_EXCEEDED"
                fallback = (
                    self._fallback_route(
                        route,
                        attempted,
                        exc,
                        candidates=pending_candidates,
                        required_capabilities=required_capabilities,
                        require_safe=not allow_unsafe_fallback,
                    )
                    if allow_fallback
                    else None
                )
                if fallback is None:
                    raise
                FALLBACKS.labels(
                    model=route.model,
                    fallback=fallback.model,
                    reason=exc.code,
                ).inc()
                attempted.add(fallback.model)
                pending_candidates = [c for c in pending_candidates if c != fallback.model]
                for candidate in fallback.fallback:
                    if candidate not in attempted and candidate not in pending_candidates:
                        pending_candidates.append(candidate)
                route = fallback
                compacted_after_overflow = False

    def _fallback_route(
        self,
        route: ResolvedRoute,
        attempted: set[str],
        exc: InferenceError,
        *,
        candidates: list[str] | None = None,
        required_capabilities: tuple[str, ...] | None = None,
        require_safe: bool = True,
    ) -> ResolvedRoute | None:
        # Only failures that provably happened before generation started are
        # eligible by default. Timeouts, read failures and post-stream errors
        # are ambiguous and are never replayed.
        if require_safe and not exc.safe_to_retry:
            return None
        pool = list(candidates) if candidates is not None else list(route.fallback)
        if not pool:
            return None
        required = (
            required_capabilities
            if required_capabilities is not None
            else tuple(route.capabilities)
        )
        for candidate in pool:
            if candidate in attempted:
                continue
            target = self._registry.route(candidate) if self._registry else None
            source = route.route
            if target is None or (
                source is not None and not target.supports_capabilities(required)
            ):
                continue
            try:
                return self._resolve_model(candidate)
            except InferenceError:
                continue
        return None

    async def _chat_once(
        self,
        route: ResolvedRoute,
        payload: dict[str, Any],
        request_id: str,
        tenant: str | None = None,
        actor: str | None = None,
        source: str | None = None,
        *,
        kind: str = "chat",
        record: bool = True,
    ) -> dict[str, Any]:
        model = route.model
        payload = {key: value for key, value in payload.items() if not str(key).startswith("__")}
        payload = self._apply_sampling_defaults(payload, route)
        self._enqueue()
        enqueued = time.perf_counter()
        acquired = False
        queued = True
        trial_started = 0
        started = time.perf_counter()
        try:
            try:
                slot_key = await self._acquire_slot(
                    model,
                    enqueued,
                    request_id,
                    route,
                    kind="chat",
                    tenant=tenant,
                    actor=actor,
                    source=source,
                )
                acquired = True
                self._dequeue()
                queued = False
                try:
                    warm, trial_started = await self._prepare(model)
                except InferenceError:
                    # `_prepare` records `_backend_failure` + releases the
                    # half-open trial; nothing more to record here (GW-15).
                    REQUESTS.labels(model=model, status="error").inc()
                    PROVIDER_REQUESTS.labels(
                        provider=route.provider, model=model, status="error"
                    ).inc()
                    raise
                try:
                    admit_request()
                except InferenceError:
                    # `_prepare` started a half-open trial; rejecting admission
                    # produces no verdict, so release the trial (GW-15).
                    RESOURCE_REJECTIONS.inc()
                    if trial_started:
                        _circuit_abandon(route.circuit, trial_started)
                    raise
                model_manager.activate(model, warm)
                self._activate_model(model)
                try:
                    result = await asyncio.wait_for(
                        route.backend.chat(route.upstream_model, payload),
                        timeout=settings.chat_timeout_seconds,
                    )
                    _circuit_success(route.circuit, trial_started)
                    self._record_circuit(route.circuit, route.provider)
                    self._record_loaded(route)
                    usage = result.get("usage", {}) if isinstance(result.get("usage"), dict) else {}
                    _n = normalize_usage(usage)
                    prompt_n = _n.input_tokens
                    completion_n = _n.output_tokens
                    try:
                        TOKENS.labels(model=model, kind="prompt").inc(int(prompt_n) or 0)
                        TOKENS.labels(model=model, kind="completion").inc(int(completion_n) or 0)
                    except (TypeError, ValueError):
                        pass
                    try:
                        self._observe_estimate_ratio(model, payload, prompt_n)
                        await self._record_inference_metrics(
                            model,
                            result,
                            request_id=request_id,
                            provider=route.provider,
                            tenant=tenant,
                            source=source,
                            actor=actor,
                            wall_seconds=max(0.0, time.perf_counter() - started),
                            queue_seconds=max(0.0, time.perf_counter() - enqueued),
                            kind=kind,
                            record=record,
                        )
                    except Exception:
                        logger.warning("run accounting failed after successful chat", exc_info=True)
                    REQUESTS.labels(model=model, status="success").inc()
                    PROVIDER_REQUESTS.labels(
                        provider=route.provider, model=model, status="success"
                    ).inc()
                    PROVIDER_LATENCY.labels(provider=route.provider, model=model).observe(
                        time.perf_counter() - started
                    )
                    # The gateway's public model id must not leak an upstream
                    # provider alias back to Jarvis clients.
                    result["model"] = model
                    return result
                except asyncio.CancelledError:
                    CANCELLED_REQUESTS.labels(kind="chat").inc()
                    # Only release this request's own half-open trial; an
                    # unconditional abandon could kill another request's
                    # in-flight trial (the outer handler guards on the flag).
                    if trial_started:
                        _circuit_abandon(route.circuit, trial_started)
                        trial_started = 0
                    raise
                except InferenceError as exc:
                    self._backend_failure(exc, route, owns_trial=trial_started)
                    REQUESTS.labels(model=model, status="error").inc()
                    PROVIDER_REQUESTS.labels(
                        provider=route.provider, model=model, status="error"
                    ).inc()
                    raise
                except TimeoutError as exc:
                    error = InferenceError(
                        "MODEL_TIMEOUT",
                        f"Inference request timed out after {settings.chat_timeout_seconds:.1f}s",
                        True,
                        504,
                    )
                    self._backend_failure(error, route, owns_trial=trial_started)
                    REQUESTS.labels(model=model, status="error").inc()
                    PROVIDER_REQUESTS.labels(
                        provider=route.provider, model=model, status="error"
                    ).inc()
                    raise error from exc
                except Exception as exc:
                    error = InferenceError("INFERENCE_ERROR", _safe_exc_text(exc), True, 503)
                    self._backend_failure(error, route, owns_trial=trial_started)
                    REQUESTS.labels(model=model, status="error").inc()
                    PROVIDER_REQUESTS.labels(
                        provider=route.provider, model=model, status="error"
                    ).inc()
                    raise error from exc
                finally:
                    LATENCY.labels(model=model).observe(time.perf_counter() - started)
                    self._deactivate_model(model)
            except asyncio.CancelledError:
                if not acquired:
                    CANCELLED_REQUESTS.labels(kind="queued").inc()
                if trial_started:
                    _circuit_abandon(route.circuit, trial_started)
                raise
        finally:
            if acquired:
                self._release_slot(slot_key, model)
            if queued:
                await self._release()

    def validate_service_capability(self, model: str, capability: str) -> None:
        """Best-effort capability guard for non-chat passthrough services.

        Legacy single-backend mode has no provider document, so there is
        nothing to validate. With a registry, the requested role must resolve
        to a route that declares the capability.
        """
        if self._registry is None:
            return
        route = self._registry.route(model)
        if route is None or not route.supports(capability):
            raise InferenceError(
                "UNKNOWN_MODEL",
                f"Model '{model}' does not support {capability}",
                False,
                400,
            )

    @asynccontextmanager
    async def admit_service_task(
        self,
        *,
        model: str,
        request_id: str,
        kind: str = "image",
        tenant: str | None = None,
        actor: str | None = None,
        source: str | None = None,
        weight: int = 1,
    ) -> AsyncIterator[None]:
        """Admit a non-backend task (e.g. an sd-server render) through the slots.

        Service passthroughs bypass the chat/stream paths, so without this
        they are invisible on the dashboard and uncapped by the provider's
        admission limit. The task holds the provider slot (when the model is
        registered) plus a global slot for its duration, appears in
        ``active_requests`` with ``kind``, and is released exactly once.
        Route resolution is best-effort: an unregistered model still gets
        global admission.
        """
        route = None
        if self._registry is not None:
            base = self._registry.route(model)
            runtime = self._registry.provider(base.provider) if base is not None else None
            if base is not None and runtime is not None:
                route = self._route_for_runtime(base, runtime)
        self._enqueue()
        enqueued = time.perf_counter()
        acquired = False
        queued = True
        try:
            slot_key = await self._acquire_slot(
                model,
                enqueued,
                request_id,
                route,
                kind=kind,
                tenant=tenant,
                actor=actor,
                source=source,
                weight=weight,
            )
            acquired = True
            self._dequeue()
            queued = False
            admit_request()
            yield
        finally:
            if acquired:
                self._release_slot(slot_key, model)
            if queued:
                await self._release()

    async def prepare_stream(
        self,
        payload: dict[str, Any],
        request_id: str | None = None,
        *,
        tenant: str | None = None,
        actor: str | None = None,
        source: str | None = None,
        allow_fallback: bool = True,
    ) -> StreamLease:
        """Admit a stream before HTTP headers are committed by StreamingResponse."""
        from inference.profiles import (
            apply_profile_guardrails,
            canonical_model_reference,
            resolve_profile_for_request,
        )

        original_model = str(payload.get("model") or settings.default_model)
        profile = resolve_profile_for_request(
            model=original_model,
            profile=payload.get("profile") if isinstance(payload.get("profile"), str) else None,
        )
        model = canonical_model_reference(original_model)
        model_manager.validate_chat(model)
        route = self._resolve_model(model)
        if profile is not None:
            payload = apply_profile_guardrails(profile, payload)
            payload["__jarvis_profile"] = profile.name
        payload = {key: value for key, value in payload.items() if key != "profile"}
        _require_capability(route, "streaming", "stream=true")
        _enforce_request_capabilities(route, payload)
        request_id = request_id or self._new_request_id()
        base_payload = dict(payload)
        self._enqueue()
        enqueued = time.perf_counter()
        queue_deadline = asyncio.get_running_loop().time() + settings.queue_timeout_seconds
        acquired = False
        queued = True
        lease_created = False
        trial_started = 0
        attempted = {route.model}
        pending_candidates = list(route.fallback)
        required_capabilities = tuple(route.capabilities)
        try:
            slot_key = await self._acquire_slot(
                route.model,
                enqueued,
                request_id,
                route,
                kind="stream",
                tenant=tenant,
                actor=actor,
                source=source,
                deadline=queue_deadline,
            )
            acquired = True
            self._dequeue()
            queued = False
            # Mirror chat()'s fallback loop, keeping each candidate's original
            # payload so a smaller primary window cannot permanently truncate
            # context for a larger fallback window.
            while True:
                in_prepare = False
                try:
                    admitted = await _admit_context_window(
                        dict(base_payload),
                        route.backend,
                        model=route.upstream_model,
                        metric_model=route.model,
                        route_context_length=(route.route.context_length if route.route else None),
                    )
                    admitted = dict(admitted)
                    admitted.setdefault("max_tokens", settings.max_output_tokens)
                    in_prepare = True
                    warm, trial_started = await self._prepare(route.model)
                    payload = admitted
                    break
                except asyncio.CancelledError:
                    if trial_started:
                        _circuit_abandon(route.circuit, trial_started)
                        trial_started = 0
                    raise
                except InferenceError as exc:
                    fallback = (
                        self._fallback_route(
                            route,
                            attempted,
                            exc,
                            candidates=pending_candidates,
                            required_capabilities=required_capabilities,
                            require_safe=in_prepare,
                        )
                        if allow_fallback
                        else None
                    )
                    if fallback is None:
                        REQUESTS.labels(model=route.model, status="error").inc()
                        PROVIDER_REQUESTS.labels(
                            provider=route.provider, model=route.model, status="error"
                        ).inc()
                        raise
                    FALLBACKS.labels(
                        model=route.model, fallback=fallback.model, reason=exc.code
                    ).inc()
                    attempted.add(fallback.model)
                    pending_candidates = [c for c in pending_candidates if c != fallback.model]
                    for candidate in fallback.fallback:
                        if candidate not in attempted and candidate not in pending_candidates:
                            pending_candidates.append(candidate)
                    trial_started = 0
                    if acquired:
                        self._release_slot(slot_key, route.model)
                        acquired = False
                    route = fallback
                    # Re-enter the queue for the fallback route and keep the
                    # original deadline so failover cannot extend queueing
                    # beyond queue_timeout_seconds. The queue token is
                    # released by the finally block if acquisition fails.
                    self._enqueue()
                    queued = True
                    slot_key = await self._acquire_slot(
                        route.model,
                        enqueued,
                        request_id,
                        route,
                        kind="stream",
                        tenant=tenant,
                        actor=actor,
                        source=source,
                        deadline=queue_deadline,
                    )
                    acquired = True
                    self._dequeue()
                    queued = False
            try:
                admit_request()
            except InferenceError:
                # `_prepare` started a half-open trial; rejecting admission
                # produces no verdict, so release the trial (GW-15).
                RESOURCE_REJECTIONS.inc()
                if trial_started:
                    _circuit_abandon(route.circuit, trial_started)
                raise
            model_manager.activate(route.model, warm)
            self._activate_model(route.model)
            payload = self._apply_sampling_defaults(payload, route)
            lease = StreamLease(
                model=route.model,
                request_id=request_id,
                payload=payload,
                provider=route.provider,
                backend=route.backend,
                upstream_model=route.upstream_model,
                protocol=route.protocol,
                circuit=route.circuit,
                cache_key=route.cache_key,
                tenant=tenant,
                actor=actor,
                source=source,
                circuit_trial_started=trial_started,
                route_context_length=(route.route.context_length if route.route else None),
                allow_fallback=allow_fallback,
            )
            lease.lease_key = f"{request_id}#{uuid.uuid4().hex}"
            lease.slot_key = slot_key
            lease.queue_seconds = max(0.0, time.perf_counter() - enqueued)
            self._leases[lease.lease_key] = lease
            lease_created = True
            return lease
        except asyncio.CancelledError:
            if not acquired:
                CANCELLED_REQUESTS.labels(kind="queued").inc()
            if trial_started:
                _circuit_abandon(route.circuit, trial_started)
            raise
        finally:
            # Preparation failures must not leak the semaphore or queue token.
            if acquired and not lease_created:
                self._release_slot(slot_key, route.model)
            if queued:
                await self._release()

    def release_stream(self, lease: StreamLease) -> None:
        """Release a prepared stream slot idempotently (also used by response cleanup)."""
        if lease.released:
            return
        lease.released = True
        self._leases.pop(lease.lease_key or lease.request_id, None)
        self._deactivate_model(lease.model)
        self._release_slot(lease.slot_key or lease.request_id, lease.model)

    async def stream(
        self,
        payload: dict[str, Any],
        request_id: str | None = None,
        *,
        lease: StreamLease | None = None,
        tenant: str | None = None,
        actor: str | None = None,
        source: str | None = None,
    ) -> AsyncIterator[str]:
        """Return a streaming iterator, admitting the request before the first body byte."""
        prepared = lease or await self.prepare_stream(
            payload, request_id, tenant=tenant, actor=actor, source=source
        )
        return self._stream_with_compaction_retry(prepared.payload or payload, prepared)

    async def _stream_with_compaction_retry(
        self, payload: dict[str, Any], lease: StreamLease
    ) -> AsyncIterator[str]:
        tried_compaction = False
        current_payload = payload
        current_lease = lease
        while True:
            emitted = False
            try:
                async for chunk in self._stream_prepared(current_payload, current_lease):
                    emitted = True
                    yield chunk
                return
            except InferenceError as exc:
                if emitted or tried_compaction or exc.code != "CONTEXT_LIMIT_EXCEEDED":
                    raise
                route_ctx = current_lease.route_context_length
                effective, output_budget = _context_limits(current_payload, route_ctx)
                compacted = _compact_payload(
                    current_payload, effective, output_budget, force_drop=True
                )
                if compacted is None:
                    raise
                tried_compaction = True
                compacted = dict(compacted)
                compacted.setdefault("max_tokens", settings.max_output_tokens)
                retry_payload = dict(compacted)
                retry_payload["model"] = current_lease.model
                # Re-admit so reservation/output budget match the compacted prompt.
                current_lease = await self.prepare_stream(
                    retry_payload,
                    current_lease.request_id,
                    tenant=current_lease.tenant,
                    actor=current_lease.actor,
                    source=current_lease.source,
                    allow_fallback=current_lease.allow_fallback,
                )
                current_payload = current_lease.payload or compacted

    async def _stream_prepared(
        self, payload: dict[str, Any], lease: StreamLease
    ) -> AsyncIterator[str]:
        model = lease.model
        route = (
            ResolvedRoute(
                model=lease.model,
                upstream_model=lease.upstream_model or lease.model,
                provider=lease.provider or self.backend.name,
                backend=lease.backend or self.backend,
                circuit=lease.circuit or self.circuit,
                cache_key=lease.cache_key,
                protocol=lease.protocol or "ollama",
            )
            if lease.backend is not None or lease.provider is not None
            else self._resolve_model(lease.model)
        )
        payload = dict(payload)
        for key in [key for key in payload if str(key).startswith("__")]:
            payload.pop(key, None)
        payload.setdefault("max_tokens", settings.max_output_tokens)
        started: float | None = None
        first_token: float | None = None
        # The stale sweeper cancels this task if the client abandons the
        # stream and normal cleanup never runs.
        lease.task = asyncio.current_task()
        prompt = 0
        completion = 0
        cached_tokens = 0
        reasoning_tokens = 0
        stream_total: int | None = None
        generation = 0.0
        upstream: Any = None
        chunk_timeout = settings.stream_timeout_seconds
        try:
            started = time.perf_counter()
            saw_done = False
            try:
                upstream = aiter(route.backend.stream(route.upstream_model, payload))
                while True:
                    try:
                        # Bound the wait for the *next* upstream chunk, not the
                        # total generation. Long CPU-bound generations may run
                        # longer than this as long as the backend keeps producing
                        # chunks; a stalled backend still fails promptly.
                        # The FIRST chunk additionally waits through engine-side
                        # queueing and full prompt prefill, which on CPU engines
                        # routinely exceeds the idle budget for long contexts
                        # (measured >600s TTFT at ~100k tokens); give it the
                        # (larger) chat timeout, matching the non-streaming
                        # path's total budget.
                        chunk_timeout = (
                            settings.chat_timeout_seconds
                            if first_token is None
                            else settings.stream_timeout_seconds
                        )
                        async with asyncio.timeout(chunk_timeout):
                            line = await anext(upstream)
                    except StopAsyncIteration:
                        break
                    now = time.perf_counter()
                    if first_token is None:
                        first_token = now
                        TTFT.labels(model=model).observe(now - started)
                    try:
                        event = json.loads(line)
                    except (TypeError, ValueError):
                        event = None
                    if not isinstance(event, dict):
                        event = None
                    if event and event.get("error"):
                        # Mid-stream provider error payload (OpenAI-style
                        # data: {"error": ...}, Anthropic error events):
                        # fail the stream instead of masking it as success.
                        raise InferenceError(
                            "BACKEND_ERROR",
                            f"provider stream error: {str(event['error'])[:300]}",
                            False,
                            502,
                        )
                    if line.strip() == "[DONE]":
                        # OpenAI-style providers end with the [DONE]
                        # sentinel instead of Ollama's done event (GW-21).
                        saw_done = True
                    if event and event.get("done"):
                        saw_done = True
                        load = float(event.get("load_duration") or 0) / 1e9
                        generation = float(event.get("eval_duration") or 0) / 1e9
                        prompt = int(event.get("prompt_eval_count") or 0)
                        completion = int(event.get("eval_count") or 0)
                        if load:
                            MODEL_LOAD.labels(model=model).observe(load)
                        if generation:
                            GENERATION_DURATION.labels(model=model).observe(generation)
                        if prompt:
                            TOKENS.labels(model=model, kind="prompt").inc(prompt)
                        if completion:
                            TOKENS.labels(model=model, kind="completion").inc(completion)
                            if generation:
                                TOKENS_PER_SECOND.labels(model=model).observe(
                                    completion / generation
                                )
                    openai_usage = event.get("usage") if event else None
                    if isinstance(openai_usage, dict) and openai_usage:
                        # OpenAI-style usage chunk (with
                        # stream_options.include_usage); it always
                        # immediately precedes [DONE].
                        saw_done = True
                        _stream_usage = normalize_usage(openai_usage)
                        prompt = _stream_usage.input_tokens
                        completion = _stream_usage.output_tokens
                        cached_tokens = _stream_usage.cached_tokens
                        reasoning_tokens = _stream_usage.reasoning_tokens
                        stream_total = _stream_usage.total_tokens or None
                        if prompt:
                            TOKENS.labels(model=model, kind="prompt").inc(prompt)
                        if completion:
                            TOKENS.labels(model=model, kind="completion").inc(completion)
                    _content = ""
                    if event:
                        _choices = event.get("choices") or []
                        if _choices and isinstance(_choices[0], dict):
                            _content = str((_choices[0].get("delta") or {}).get("content") or "")
                        if not _content and isinstance(event.get("message"), dict):
                            _content = str(event["message"].get("content") or "")
                    _timings = event.get("timings") if event else None
                    if isinstance(_timings, dict):
                        _gen_ms = float(_timings.get("predicted_ms") or 0)
                        if _gen_ms > 0:
                            generation = _gen_ms / 1000.0
                    self._note_stream_progress(lease.slot_key or lease.request_id, _content)
                    # Pass the already-decoded event to the API layer so a
                    # per-token SSE line is never parsed twice.
                    yield StreamLine(line, event)
                if not saw_done:
                    # A backend stream that ends without its terminal event is
                    # an incomplete generation, not a success (GW-20).
                    raise InferenceError(
                        "STREAM_INCOMPLETE",
                        "backend stream ended without a done event",
                        True,
                        502,
                    )
                _circuit_success(route.circuit, lease.circuit_trial_started)
                self._record_circuit(route.circuit, route.provider)
                self._record_loaded(route)
                REQUESTS.labels(model=model, status="success").inc()
                self._observe_estimate_ratio(model, payload, prompt or None)
                try:
                    await arecord_run(
                        {
                            "run_id": lease.request_id,
                            "request_id": lease.request_id,
                            "model": model,
                            "provider": route.provider,
                            "status": "succeeded",
                            "stream": True,
                            "prompt_tokens": prompt,
                            "completion_tokens": completion,
                            "cached_tokens": cached_tokens,
                            "reasoning_tokens": reasoning_tokens,
                            "total_tokens": stream_total
                            if stream_total is not None
                            else (prompt or 0) + (completion or 0),
                            "tenant": lease.tenant,
                            "actor": lease.actor,
                            "source": lease.source or "unknown",
                            "generation_seconds": generation or None,
                            "latency_ms": int(
                                (time.perf_counter() - (started or time.perf_counter())) * 1000
                            ),
                            "wall_seconds": round(
                                time.perf_counter() - (started or time.perf_counter()), 4
                            ),
                            "time_to_first_token_seconds": (
                                round(first_token - started, 4)
                                if first_token is not None and started is not None
                                else None
                            ),
                            "queue_seconds": lease.queue_seconds,
                        }
                    )
                except Exception:
                    logger.debug("record_run failed for stream", exc_info=True)
                PROVIDER_REQUESTS.labels(
                    provider=route.provider, model=model, status="success"
                ).inc()
                PROVIDER_LATENCY.labels(provider=route.provider, model=model).observe(
                    time.perf_counter() - started
                )
            except asyncio.CancelledError:
                CANCELLED_REQUESTS.labels(kind="stream").inc()
                if lease.circuit_trial_started:
                    _circuit_abandon(route.circuit, lease.circuit_trial_started)
                raise
            except InferenceError as exc:
                self._backend_failure(exc, route, owns_trial=lease.circuit_trial_started)
                REQUESTS.labels(model=model, status="error").inc()
                PROVIDER_REQUESTS.labels(provider=route.provider, model=model, status="error").inc()
                raise
            except TimeoutError as exc:
                error = InferenceError(
                    "MODEL_TIMEOUT",
                    f"No upstream streaming chunk received for {chunk_timeout:.1f}s",
                    True,
                    504,
                )
                self._backend_failure(error, route, owns_trial=lease.circuit_trial_started)
                REQUESTS.labels(model=model, status="error").inc()
                PROVIDER_REQUESTS.labels(provider=route.provider, model=model, status="error").inc()
                raise error from exc
            except Exception as exc:
                error = InferenceError("INFERENCE_ERROR", _safe_exc_text(exc), True, 503)
                self._backend_failure(error, route, owns_trial=lease.circuit_trial_started)
                REQUESTS.labels(model=model, status="error").inc()
                PROVIDER_REQUESTS.labels(provider=route.provider, model=model, status="error").inc()
                raise error from exc
            finally:
                await _aclose_quietly(upstream)
                if started is not None:
                    LATENCY.labels(model=model).observe(time.perf_counter() - started)
        finally:
            self.release_stream(lease)

    def providers_status(self) -> dict[str, Any]:
        if self._registry is None:
            return {}
        status = self._registry.status()
        for name, item in status.items():
            item["active_requests"] = self._provider_active.get(name, 0)
        return status

    def status(self) -> dict[str, Any]:
        active = []
        now = time.time()
        for item in self._active.values():
            elapsed = max(0.0, now - item["started_at"])
            chunks = int(item.get("streamed_chunks") or 0)
            active.append(
                {
                    "request_id": item["request_id"],
                    "model": item["model"],
                    "backend": item["backend"],
                    "provider": item.get("provider") or item["backend"],
                    "kind": item.get("kind") or "chat",
                    "tenant": item.get("tenant"),
                    "actor": item.get("actor"),
                    "source": item.get("source") or "unknown",
                    "started_at": datetime.fromtimestamp(item["started_at"], UTC).isoformat(),
                    "age_seconds": round(elapsed, 3),
                    "elapsed_seconds": round(elapsed, 3),
                    "streamed_chunks": chunks,
                    "streamed_chars": int(item.get("streamed_chars") or 0),
                    "est_completion_tokens": chunks,
                    "tokens_per_second_est": (
                        round(chunks / elapsed, 2) if chunks and elapsed > 0 else None
                    ),
                }
            )
        active.sort(key=lambda item: item["age_seconds"], reverse=True)
        body = {
            "queue_depth": self._queue.qsize(),
            "queue_limit": settings.max_queue_size,
            "concurrency": settings.max_concurrent_requests,
            "available_slots": getattr(self._semaphore, "_value", None),
            "queue_timeout_seconds": settings.queue_timeout_seconds,
            "backend": "multi-provider" if self._registry else self.backend.name,
            "runtime_maintenance": self._runtime_maintenance,
            "active_requests": active,
            "circuit": self.circuit.status(),
            **model_manager.status(),
        }
        if self._registry is not None:
            body["providers"] = self.providers_status()
        shared_store = get_shared_store()
        # Publish local circuit/health snapshots for cross-worker visibility.
        shared_circuits: dict[str, Any] = {}
        if shared_store is not None:
            try:
                local_circuits = {}
                if self._registry is not None:
                    for name, runtime in self._registry.providers.items():
                        local_circuits[name] = runtime.circuit.status()
                else:
                    local_circuits[self.backend.name] = self.circuit.status()
                for name, state in local_circuits.items():
                    shared_store.kv_set(
                        f"circuit:{name}", {**state, "updated_at": time.time(), "pid": os.getpid()}
                    )
                shared_circuits = shared_store.kv_list("circuit:")
            except Exception:
                logger.warning("failed to publish/read shared circuit state", exc_info=True)
        body["shared_circuits"] = shared_circuits
        body["shared_admission"] = {
            "configured": bool(shared_store_path()),
            "available": shared_store is not None,
            "global_units_in_use": (
                shared_store.admission_lease_count("inference-global")
                if shared_store is not None
                else None
            ),
            "provider_units_in_use": (
                {
                    name: shared_store.admission_lease_count(f"inference-provider:{name}")
                    for name, runtime in self._registry.providers.items()
                    if runtime.config.max_concurrency is not None
                }
                if shared_store is not None and self._registry is not None
                else {}
            ),
        }
        return body

    def begin_runtime_maintenance(self) -> bool:
        """Block new admissions and reserve lifecycle operations when idle."""
        if self._runtime_maintenance or self._active or not self._queue.empty():
            return False
        self._runtime_maintenance = True
        return True

    def end_runtime_maintenance(self) -> None:
        self._runtime_maintenance = False

    async def _registry_readiness(self) -> dict[str, Any]:
        """Gate readiness on usable required routes, not on every provider.

        Optional providers may be down or missing models without making the
        gateway unready. A required provider's route remains usable when a
        capability-compatible fallback is available, so a single remote
        failure does not take down a gateway that can still serve the route.
        """
        registry = self._registry
        assert registry is not None
        runtimes = list(registry.providers.values())
        health_results = await asyncio.gather(
            *(runtime.check_health() for runtime in runtimes),
            return_exceptions=True,
        )
        health_by_name: dict[str, bool] = {}
        unhealthy_required: list[str] = []
        optional_unhealthy: list[str] = []
        for runtime, result in zip(runtimes, health_results, strict=True):
            healthy = result is True
            health_by_name[runtime.name] = healthy
            PROVIDER_HEALTH.labels(provider=runtime.name).set(1 if healthy else 0)
            if not healthy:
                if runtime.required:
                    unhealthy_required.append(runtime.name)
                else:
                    optional_unhealthy.append(runtime.name)
            else:
                # A readiness probe doubles as the half-open trial verdict ONLY
                # when it actually consumed the trial: unconditional success()
                # would zero the consecutive-failure counter on every healthy
                # probe (closed state), so a flapping provider's circuit could
                # never open under frequent readiness checks.
                was_half_open = runtime.circuit.state is CircuitState.HALF_OPEN
                try:
                    runtime.circuit.allow()
                    if was_half_open:
                        runtime.circuit.success()
                    self._record_circuit(runtime.circuit, runtime.name)
                except CircuitOpenError:
                    # The trial is still in progress; keep treating the provider
                    # as open until the trial reports a verdict.
                    pass

        async def _refresh_provider(runtime: ProviderRuntime) -> tuple[str, bool]:
            try:
                ok = await model_manager.refresh(runtime.backend, cache_key=runtime.cache_key)
            except Exception:  # a broken catalog is unusable, not a crash
                ok = False
            return runtime.name, ok

        refresh_results = await asyncio.gather(
            *(_refresh_provider(runtime) for runtime in runtimes)
        )
        refreshed: dict[str, bool] = {}
        available_by_provider: dict[str, set[str]] = {}
        for runtime, (name, ok) in zip(runtimes, refresh_results, strict=True):
            refreshed[name] = ok
            available_by_provider[name] = (
                set(model_manager.available_models_for(runtime.cache_key)) if ok else set()
            )
        open_providers = {
            runtime.name for runtime in runtimes if runtime.circuit.status()["state"] == "open"
        }

        def primary_usable(provider: str) -> bool:
            return (
                health_by_name.get(provider, False)
                and refreshed.get(provider, False)
                and provider not in open_providers
            )

        def route_usable(route: ModelRoute, seen: frozenset[str]) -> bool:
            route_runtime = registry.provider(route.provider)
            if route_runtime is None:
                return False
            if (
                route.supports("image_generation")
                or route.supports("video_generation")
                or (
                    (route.supports("audio_speech") or route.supports("audio_transcription"))
                    and not (route.supports("chat") or route.supports("embeddings"))
                )
            ):
                # Passthrough services (sd-server, tts-server, whisper-server) do
                # not dispatch by model name: the gateway forwards the payload
                # as-is, so the backend's model catalog is a placeholder.
                # Provider health alone decides availability.
                return (
                    health_by_name.get(route.provider, False)
                    and route.provider not in open_providers
                )
            if primary_usable(route.provider) and (
                route.upstream_model in available_by_provider.get(route.provider, set())
            ):
                return True
            for candidate in route.fallback:
                if candidate in seen:
                    continue
                target = registry.route(candidate)
                if target is None or not target.supports_capabilities(route.capabilities):
                    continue
                if route_usable(target, seen | {candidate}):
                    return True
            return False

        unusable: list[dict[str, str]] = []
        for route in registry.routes.values():
            if route_usable(route, frozenset({route.id})):
                continue
            route_runtime = registry.provider(route.provider)
            if route_runtime is None or not route_runtime.required:
                continue
            if not health_by_name.get(route.provider, False):
                reason = "provider_unhealthy"
            elif not refreshed.get(route.provider, False):
                reason = "model_state_unavailable"
            elif route.provider in open_providers:
                reason = "circuit_open"
            else:
                reason = "models_missing"
            unusable.append({"provider": route.provider, "model": route.id, "reason": reason})
        # A required provider with no routes still has to be healthy itself.
        for runtime in runtimes:
            if not runtime.required or runtime.models:
                continue
            if not health_by_name.get(runtime.name, False):
                unusable.append({"provider": runtime.name, "reason": "provider_unhealthy"})
            elif runtime.name in open_providers:
                unusable.append({"provider": runtime.name, "reason": "circuit_open"})

        degraded = bool(unhealthy_required or optional_unhealthy)
        degraded_models = sorted(
            {
                route.id
                for route in registry.routes.values()
                if not route_usable(route, frozenset({route.id}))
            }
        )
        degraded = degraded or bool(degraded_models)
        common: dict[str, Any] = {
            "degraded": degraded,
            "unhealthy_providers": unhealthy_required,
            "optional_unhealthy_providers": optional_unhealthy,
            "unavailable_models": degraded_models,
            "providers": self.providers_status(),
        }
        if unusable:
            priority = (
                "provider_unhealthy",
                "model_state_unavailable",
                "circuit_open",
                "models_missing",
            )
            reason = next(
                item for item in priority if any(row["reason"] == item for row in unusable)
            )
            body: dict[str, Any] = {"ready": False, "reason": reason, **common}
            body["unhealthy_providers"] = sorted(
                {
                    row["provider"]
                    for row in unusable
                    if row["reason"] == reason and "provider" in row
                }
            )
            if reason == "models_missing":
                body["missing_models"] = [row["model"] for row in unusable if "model" in row]
            if reason == "model_state_unavailable":
                body["provider"] = next(
                    row["provider"]
                    for row in unusable
                    if row["reason"] == reason and "provider" in row
                )
            return body
        return {"ready": True, "missing_models": [], **common}

    async def readiness(self) -> dict[str, Any]:
        if self._registry is not None:
            return await self._registry_readiness()
        backend_ok = await self.backend.health()
        if not backend_ok:
            return {"ready": False, "reason": "backend_unhealthy"}
        refreshed = await model_manager.refresh(self.backend)
        if not refreshed:
            return {"ready": False, "reason": "model_state_unavailable"}
        state = model_manager.status()
        configured = set(settings.models)
        if self.backend.name == "ollama" or settings.llamacpp_embeddings:
            configured.add(settings.embedding_model)
        available_raw = state.get("available_models") or []
        available = {str(m) for m in available_raw} if isinstance(available_raw, list) else set()
        missing = sorted(configured - available)
        if missing:
            return {
                "ready": False,
                "reason": "models_missing",
                "missing_models": missing,
            }
        try:
            trial_consumed = self._check_circuit()
        except InferenceError:
            return {"ready": False, "reason": "circuit_open"}
        # A readiness probe doubles as the half-open trial verdict only when
        # it consumed the trial; in closed state success() would erase the
        # consecutive-failure counter on every probe.
        if trial_consumed:
            circuit = self.circuit
            circuit.success()
            self._record_circuit(circuit, self.backend.name)
        return {"ready": True, "missing_models": []}

    async def close(self) -> None:
        task = self._sweeper_task
        self._sweeper_task = None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        # Cancel abandoned/in-flight stream tasks and release their leases.
        for lease in list(self._leases.values()):
            lease.cancel()
            self.release_stream(lease)
        await self._ollama.close()
        await self._llama.close()
        if self._registry is not None:
            await self._registry.close()


scheduler = Scheduler()
