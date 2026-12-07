from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from inference.backends.llamacpp import LlamaCppBackend
from inference.backends.ollama import OllamaBackend
from inference.circuit import CircuitBreaker, CircuitOpenError
from inference.config import settings
from inference.errors import InferenceError
from inference.metrics import (
    ACTIVE_MODEL,
    ACTIVE_REQUEST_AGE,
    ACTIVE_REQUESTS,
    BACKEND_ERRORS,
    CANCELLED_REQUESTS,
    CIRCUIT_STATE,
    CONTEXT_USAGE,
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
    TOKENS,
    TOKENS_PER_SECOND,
    TTFT,
)
from inference.models import model_manager
from inference.provider_config import ModelRoute
from inference.provider_registry import ProviderRegistry, ProviderRuntime
from inference.resources import admit_request
from inference.runs import record_run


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

    def cancel(self) -> None:
        """Cancel the task driving this stream, if it is still running."""
        if self.task is not None and not self.task.done():
            self.task.cancel()


@dataclass
class ResolvedRoute:
    """A public model id resolved to one provider and upstream model."""

    model: str
    upstream_model: str
    provider: str
    backend: Any
    circuit: CircuitBreaker
    semaphore: asyncio.Semaphore | None = None
    cache_key: str | None = None
    protocol: str = "ollama"
    fallback: tuple[str, ...] = ()
    route: ModelRoute | None = None
    capabilities: tuple[str, ...] = ()

    def supports_capability(self, capability: str) -> bool:
        """Whether this resolved route advertises `capability`.

        Provider routes use the configured capability set; legacy
        single-provider routes are full-capability by construction.
        """
        if self.route is not None:
            return self.route.supports(capability)
        caps = self.capabilities
        return capability in caps


# Keys that do not belong to the rendered prompt. Kept in one place so the
# heuristic estimate and the exact tokenizer count agree on the payload.
_NON_PROMPT_KEYS = frozenset(
    {
        "max_tokens",
        "max_completion_tokens",
        "num_ctx",
        "stream",
        "stream_options",
        "temperature",
        "top_p",
        "top_k",
        "seed",
        "stop",
        "presence_penalty",
        "frequency_penalty",
        "logit_bias",
        "logprobs",
        "top_logprobs",
        "n",
        "num_keep",
        "parallel_tool_calls",
        "reasoning_effort",
        "enable_thinking",
        "think",
        "keep_alive",
        "response_format",
        "grammar",
        "tool_choice",
        "max_completion_tokens",
        "min_p",
        "repeat_penalty",
    }
)
# Below this fraction of the context window an exact tokenizer count cannot
# change admission, so the extra engine round-trip is skipped.
TOKENIZER_ADMISSION_RATIO = 0.8


def _safe_exc_text(exc: BaseException) -> str:
    """Never surface raw exception text to clients; redact secrets, keep short."""
    try:
        from jarvis_core import redact_text

        return redact_text(str(exc))[:500]
    except Exception:
        return exc.__class__.__name__


def _enforce_request_capabilities(route: ResolvedRoute, payload: dict[str, Any]) -> None:
    """Reject requests using capabilities the resolved route doesn't support."""
    if payload.get("tools"):
        _require_capability(route, "tools", "tools")
    rf = payload.get("response_format")
    if isinstance(rf, dict) and rf.get("type") in {"json_object", "json_schema"}:
        _require_capability(route, "structured_output", "response_format")
    if _has_image_content(payload.get("messages")):
        _require_capability(route, "vision", "image inputs")
    if any(
        payload.get(k) is not None
        for k in ("think", "enable_thinking", "reasoning_effort", "reasoning")
    ):
        _require_capability(route, "reasoning", "reasoning controls")


def _has_image_content(messages: Any) -> bool:
    if not isinstance(messages, list):
        return False
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and (
                    part.get("type") in {"image", "image_url", "input_image"} or "image_url" in part
                ):
                    return True
                if isinstance(part, dict) and str(part.get("type", "")).lower().startswith("image"):
                    return True
    return False


def _require_capability(route: ResolvedRoute, capability: str, what: str) -> None:
    if not route.supports_capability(capability):
        raise InferenceError(
            "CAPABILITY_UNSUPPORTED",
            f"Model '{route.model}' does not support {capability} ({what})",
            False,
            400,
        )


def _as_int_limit(value: Any, name: str) -> int:
    """Coerce a caller limit to a positive int, or raise a clean 400.

    Never leak a raw ValueError/TypeError; reject non-integer, non-finite and
    non-positive values instead of forwarding nonsense to admission.
    """
    if isinstance(value, bool) or value is None:
        raise InferenceError("CONTEXT_LIMIT_EXCEEDED", f"{name} must be an integer", False, 400)
    try:
        if isinstance(value, float):
            if value != int(value):
                raise ValueError
            number = int(value)
        elif isinstance(value, int):
            number = value
        else:
            number = int(str(value).strip())
    except (ValueError, TypeError, OverflowError) as exc:
        raise InferenceError(
            "CONTEXT_LIMIT_EXCEEDED", f"{name} must be an integer, got {value!r}", False, 400
        ) from exc
    return number


def _context_limits(payload: dict[str, Any]) -> tuple[int, int]:
    """Return the effective context window and the reserved output budget."""
    requested_context = payload.get("num_ctx")
    if requested_context is not None:
        num_ctx = _as_int_limit(requested_context, "num_ctx")
        if num_ctx < 1:
            raise InferenceError("CONTEXT_LIMIT_EXCEEDED", "num_ctx must be >= 1", False, 400)
        if num_ctx > settings.max_context_length:
            raise InferenceError(
                "CONTEXT_LIMIT_EXCEEDED",
                f"num_ctx cannot exceed the configured limit of {settings.max_context_length}",
                False,
                400,
            )
        effective = num_ctx
    else:
        effective = settings.max_context_length
    requested_output = payload.get("max_tokens")
    if requested_output is None:
        requested_output = payload.get("max_completion_tokens")
    if requested_output is None:
        output_budget = settings.max_output_tokens
    else:
        output_budget = _as_int_limit(requested_output, "max_tokens")
        if output_budget < 1:
            raise InferenceError("OUTPUT_LIMIT_EXCEEDED", "max_tokens must be >= 1", False, 400)
    if output_budget > settings.max_output_tokens:
        raise InferenceError(
            "OUTPUT_LIMIT_EXCEEDED",
            f"max_tokens cannot exceed the configured limit of {settings.max_output_tokens}",
            False,
            400,
        )
    return effective, output_budget


def _prompt_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if key not in _NON_PROMPT_KEYS}


def _compact_payload(
    payload: dict[str, Any], effective: int, output_budget: int
) -> dict[str, Any] | None:
    """Return a suffix-only candidate that fits the heuristic budget, if one exists.

    The newest (last) non-system message is ALWAYS preserved; compaction may
    only drop the oldest turns. If the newest message alone cannot fit (with
    system messages + output budget), no compaction is possible and ``None`` is
    returned so the caller can reject rather than silently drop the user's ask.
    """
    messages = payload.get("messages", [])
    if len(messages) <= 1:
        return None
    system = [msg for msg in messages if msg.get("role") == "system"]
    conversation = [msg for msg in messages if msg.get("role") != "system"]
    if not conversation:
        return None
    base = sum(estimate_prompt_tokens([msg]) for msg in system) + output_budget
    # Newest message must always survive; compact only the oldest turns.
    newest = conversation[-1]
    newest_tokens = estimate_prompt_tokens([newest])
    if base + newest_tokens > effective:
        return None
    running = newest_tokens
    kept_newest_first: list[dict[str, Any]] = [newest]
    for msg in reversed(conversation[:-1]):
        msg_tokens = estimate_prompt_tokens([msg])
        if base + running + msg_tokens > effective:
            break
        kept_newest_first.append(msg)
        running += msg_tokens
    compacted_messages = system + list(reversed(kept_newest_first))
    if len(compacted_messages) >= len(messages):
        return None
    compacted = dict(payload)
    compacted["messages"] = compacted_messages
    compacted_tokens = estimate_prompt_tokens(_prompt_payload(compacted) or compacted_messages)
    if compacted_tokens + output_budget > effective:
        return None
    return compacted


def _with_output_budget(payload: dict[str, Any], output_budget: int) -> dict[str, Any]:
    """Sync max_tokens for the engine; accept `max_completion_tokens` alias."""
    out = dict(payload)
    out["max_tokens"] = output_budget
    out.pop("max_completion_tokens", None)
    return out


def _check_context_window(
    payload: dict[str, Any],
    actual_prompt_tokens: int | None = None,
    *,
    estimated_prompt_tokens: int | None = None,
    allow_compaction: bool = True,
    metric_model: str | None = None,
) -> dict[str, Any]:
    """Return a payload that fits the effective context window (GW-6).

    Oversized multi-message chats are compacted by dropping the oldest
    non-system messages; the returned payload is the one callers must forward
    to the backend. A single oversized message cannot be compacted and is
    rejected. Set ``allow_compaction=False`` when an exact tokenizer already
    rejected the original prompt so a heuristic cannot re-admit it.
    """
    effective, output_budget = _context_limits(payload)
    estimated = (
        estimated_prompt_tokens
        if estimated_prompt_tokens is not None
        else estimate_prompt_tokens(_prompt_payload(payload) or payload.get("messages", []))
    )
    prompt_tokens = actual_prompt_tokens if actual_prompt_tokens is not None else estimated
    model_label = metric_model or str(payload.get("model") or settings.default_model)
    CONTEXT_USAGE.labels(model=model_label).observe((prompt_tokens + output_budget) / effective)
    if prompt_tokens + output_budget <= effective:
        return _with_output_budget(payload, output_budget)

    if allow_compaction:
        compacted = _compact_payload(payload, effective, output_budget)
        if compacted is not None:
            compacted_tokens = estimate_prompt_tokens(
                _prompt_payload(compacted) or compacted.get("messages", [])
            )
            CONTEXT_USAGE.labels(model=model_label).observe(
                (compacted_tokens + output_budget) / effective
            )
            return _with_output_budget(compacted, output_budget)

    count_label = (
        "tokenizer-counted prompt" if actual_prompt_tokens is not None else "estimated prompt"
    )
    raise InferenceError(
        "CONTEXT_LIMIT_EXCEEDED",
        f"{count_label} ({prompt_tokens} tokens) plus output budget ({output_budget} tokens) "
        f"exceeds the {effective} token context window; shorten the conversation or "
        "adjust MAX_CONTEXT_LENGTH/MAX_OUTPUT_TOKENS",
        False,
        400,
    )


def estimate_prompt_tokens(messages: Any) -> int:
    """Estimate serialized prompt/tool bytes; this is not tokenizer output."""
    escaped = json.dumps(messages, ensure_ascii=True)
    prompt = json.dumps(messages, ensure_ascii=False)
    byte_estimate = (len(escaped.encode("utf-8")) + 2) // 3
    # Count every punctuation run character separately to reduce undercounting
    # code, JSON schemas and operator-heavy prompts. This remains a heuristic.
    groups = 0
    in_word = False
    for char in prompt:
        if char.isalnum() or ord(char) > 127:
            if not in_word:
                groups += 1
            in_word = True
        elif char.isspace():
            in_word = False
        else:
            groups += 1
            in_word = False
    return max(byte_estimate, groups)


async def _admit_context_window(
    payload: dict[str, Any],
    backend: Any,
    *,
    model: str | None = None,
    metric_model: str | None = None,
) -> dict[str, Any]:
    model = model or str(payload.get("model") or settings.default_model)
    effective, output_budget = _context_limits(payload)
    estimated = estimate_prompt_tokens(_prompt_payload(payload) or payload.get("messages", []))
    if estimated + output_budget <= effective * TOKENIZER_ADMISSION_RATIO:
        # Comfortably inside the window: an exact count cannot change the
        # verdict, and the extra request would serialize on the engine's
        # tokenizer before every generation (a measurable TTFT cost for long
        # prompts). Keep the cheap heuristic for admission and metrics.
        return _check_context_window(
            payload,
            estimated_prompt_tokens=estimated,
            metric_model=metric_model,
        )
    tokenizer = getattr(backend, "count_chat_tokens", None)
    actual = await tokenizer(model, payload) if tokenizer else None
    if tokenizer and actual is not None and actual + output_budget > effective:
        candidate = _compact_payload(payload, effective, output_budget)
        if candidate is not None:
            verified = await tokenizer(model, candidate)
            if verified is not None and verified + output_budget <= effective:
                CONTEXT_USAGE.labels(model=metric_model or model).observe(
                    (verified + output_budget) / effective
                )
                return _with_output_budget(candidate, output_budget)
    # A heuristic must not re-admit a prompt the engine's tokenizer rejected;
    # when no exact count is available, the heuristic is still the best signal.
    return _check_context_window(
        payload,
        actual_prompt_tokens=actual,
        estimated_prompt_tokens=estimated,
        allow_compaction=actual is None,
        metric_model=metric_model,
    )


_LEGACY_CAPABILITIES = (
    "chat",
    "streaming",
    "structured_output",
    "tools",
    "reasoning",
    "vision",
    "embeddings",
)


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
        return ResolvedRoute(
            model=model,
            upstream_model=model,
            provider=provider,
            backend=backend,
            circuit=self._circuit_for(provider),
            protocol=getattr(backend, "protocol", "ollama"),
            capabilities=_LEGACY_CAPABILITIES,
        )

    def _resolve_model(self, model: str) -> ResolvedRoute:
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

    async def _acquire_slot(
        self,
        model: str,
        enqueued: float,
        request_id: str,
        route: ResolvedRoute | None = None,
    ) -> None:
        try:
            await asyncio.wait_for(
                self._semaphore.acquire(), timeout=settings.queue_timeout_seconds
            )
        except TimeoutError as exc:
            QUEUE_WAIT.labels(model=model).observe(time.perf_counter() - enqueued)
            QUEUE_TIMEOUTS.inc()
            raise InferenceError(
                "QUEUE_TIMEOUT",
                f"Inference queue wait exceeded {settings.queue_timeout_seconds:.1f}s",
                True,
                429,
            ) from exc
        provider_semaphore = route.semaphore if route is not None else None
        if provider_semaphore is not None:
            try:
                await asyncio.wait_for(
                    provider_semaphore.acquire(),
                    timeout=settings.queue_timeout_seconds,
                )
            except TimeoutError as exc:
                self._semaphore.release()
                QUEUE_WAIT.labels(model=model).observe(time.perf_counter() - enqueued)
                QUEUE_TIMEOUTS.inc()
                raise InferenceError(
                    "QUEUE_TIMEOUT",
                    f"Provider queue wait exceeded {settings.queue_timeout_seconds:.1f}s",
                    True,
                    429,
                ) from exc
            except asyncio.CancelledError:
                self._semaphore.release()
                raise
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
            "started_at": time.time(),
            "started_monotonic": time.perf_counter(),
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

    def _release_slot(self, request_id: str, model: str) -> None:
        entry = self._active.pop(request_id, None)
        if entry is None:
            # The slot key may be a disambiguated `request_id#n`; find one
            # still-active entry for this request (GW-15 sweep uses raw key).
            for key, value in list(self._active.items()):
                if value.get("request_id") == request_id:
                    entry = self._active.pop(key)
                    break
        if entry is None:
            # The slot was already reclaimed by the stale sweeper (GW-15);
            # releasing again would double-count the semaphore.
            return
        self._semaphore.release()
        self._release_provider_entry(entry)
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

    @property
    def stale_request_seconds(self) -> float:
        """Age after which an active slot must belong to an abandoned request.

        Chat, stream and embedding calls are all bounded by wait_for timeouts,
        so a slot held shortly beyond the longest of those timeouts can only be
        a leaked stream whose cleanup never ran. Reclaim quickly enough that a
        single abandoned stream cannot stall the only configured slot for
        minutes.
        """
        return 1.1 * max(settings.chat_timeout_seconds, settings.stream_timeout_seconds)

    def sweep_stale(self) -> list[str]:
        """Reclaim slots held by abandoned requests (GW-15).

        A streaming generator that is never consumed holds its semaphore slot
        and leaves ACTIVE_MODEL at 1 forever because its cleanup finally never
        runs. Any entry in ``_active`` older than ``stale_request_seconds``
        cannot be a legitimately running request, so it is force-released
        here. Returns the swept request ids.
        """
        limit = self.stale_request_seconds
        now = time.perf_counter()
        swept: list[str] = []
        for request_id, entry in list(self._active.items()):
            if now - entry["started_monotonic"] <= limit:
                continue
            model = entry["model"]
            self._active.pop(request_id, None)
            self._semaphore.release()
            self._release_provider_entry(entry)
            ACTIVE_REQUESTS.dec()
            STALE_REQUESTS.inc()
            swept.append(request_id)
            lease_key = request_id
            lease = self._leases.pop(lease_key, None)
            if lease is None:
                for key, value in list(self._leases.items()):
                    if value.request_id == request_id or key == request_id:
                        lease_key = key
                        lease = self._leases.pop(key)
                        break
            if lease is not None:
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
        return swept

    def start_sweeper(self) -> None:
        """Start the background loop that periodically sweeps stale slots."""
        if self._sweeper_task is not None and not self._sweeper_task.done():
            return
        self._sweeper_task = asyncio.create_task(self._sweep_loop(), name="scheduler-sweeper")

    async def _sweep_loop(self) -> None:
        while True:
            await asyncio.sleep(min(30.0, max(5.0, self.stale_request_seconds / 10.0)))
            self.sweep_stale()

    def _backend_failure(self, exc: InferenceError, route: ResolvedRoute | None = None) -> None:
        provider = route.provider if route is not None else self.backend.name
        circuit = route.circuit if route is not None else self.circuit
        if exc.code in {
            "BACKEND_ERROR",
            "BACKEND_UNAVAILABLE",
            "PROVIDER_UNAVAILABLE",
            "MODEL_TIMEOUT",
            "EMBEDDING_TIMEOUT",
            "INFERENCE_ERROR",
            # A truncated/incomplete stream is a backend health signal, not a
            # success: repeated incomplete streams must trip the circuit.
            "STREAM_INCOMPLETE",
        }:
            circuit.failure()
            BACKEND_ERRORS.labels(backend=provider, code=exc.code).inc()
            PROVIDER_ERRORS.labels(provider=provider, code=exc.code).inc()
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
    ) -> None:
        circuit = circuit or self.circuit
        provider = provider or self.backend.name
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

    @staticmethod
    def _record_inference_metrics(
        model: str,
        data: dict[str, Any],
        request_id: str | None = None,
        provider: str | None = None,
        tenant: str | None = None,
        actor: str | None = None,
        stream: bool = False,
        status: str = "succeeded",
        queue_seconds: float | None = None,
        time_to_first_token_seconds: float | None = None,
        wall_seconds: float | None = None,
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
        usage = data.get("usage") or {}
        prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        completion = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        total = int(usage.get("total_tokens") or (prompt + completion))
        cached = int(usage.get("cached_tokens") or usage.get("cached_input_tokens") or 0)
        reasoning = int(
            (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
            or usage.get("reasoning_tokens")
            or 0
        )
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
        record_run(
            {
                "run_id": request_id or data.get("id") or "",
                "request_id": request_id or data.get("id") or "",
                "model": model,
                "provider": provider or "",
                "status": status,
                "stream": stream,
                "tenant": tenant,
                "actor": actor,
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

    async def _prepare(self, model: str, *, chat: bool = True) -> bool:
        route = self._resolve_model(model) if chat else self._resolve_embedding(model)
        if chat:
            model_manager.validate_chat(model)
        else:
            model_manager.validate(model)
        self._check_circuit(route.circuit, route.provider)
        try:
            return await asyncio.wait_for(
                model_manager.ensure_available(
                    route.backend,
                    route.upstream_model,
                    public=model,
                    cache_key=route.cache_key,
                ),
                timeout=settings.chat_timeout_seconds
                if settings.chat_timeout_seconds < 30
                else 30.0,
            )
        except TimeoutError as exc:
            error = InferenceError("MODEL_TIMEOUT", "model preparation timed out", True, 504)
            self._backend_failure(error, route)
            route.circuit.abandon_trial()
            raise error from exc
        except InferenceError as exc:
            self._backend_failure(exc, route)
            # `_check_circuit` already started a half-open trial on this
            # circuit; a non-backend failure here produces no verdict, so
            # release the trial instead of leaving it armed (GW-15).
            route.circuit.abandon_trial()
            raise

    async def embeddings(
        self, model: str, inputs: list[str], request_id: str | None = None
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
            if model != settings.embedding_model:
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
        self._enqueue()
        enqueued = time.perf_counter()
        acquired = False
        queued = True
        started = time.perf_counter()
        try:
            try:
                await self._acquire_slot(model, enqueued, request_id, route)
                acquired = True
                self._dequeue()
                queued = False
                try:
                    warm = await self._prepare(model, chat=False)
                except InferenceError:
                    # `_prepare` records `_backend_failure` + releases the
                    # half-open trial; nothing more to record here (GW-15).
                    raise
                try:
                    admit_request()
                except InferenceError:
                    # `_prepare` started a half-open trial; rejecting admission
                    # produces no verdict, so release the trial (GW-15).
                    RESOURCE_REJECTIONS.inc()
                    route.circuit.abandon_trial()
                    raise
                model_manager.activate(model, warm)
                self._activate_model(model)
                try:
                    vectors = await asyncio.wait_for(
                        route.backend.embeddings(route.upstream_model, inputs),
                        timeout=settings.embedding_timeout_seconds,
                    )
                    try:
                        record_run(
                            {
                                "run_id": request_id,
                                "request_id": request_id,
                                "model": model,
                                "provider": route.provider,
                                "status": "succeeded",
                                "stream": False,
                                "total_tokens": 0,
                                "latency_ms": int((time.perf_counter() - started) * 1000),
                                "kind": "embeddings",
                            }
                        )
                    except Exception:
                        pass
                    route.circuit.success()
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
                    self._backend_failure(exc, route)
                    REQUESTS.labels(model=model, status="error").inc()
                    PROVIDER_REQUESTS.labels(
                        provider=route.provider, model=model, status="error"
                    ).inc()
                    try:
                        record_run(
                            {
                                "run_id": request_id,
                                "request_id": request_id,
                                "model": model,
                                "provider": route.provider,
                                "status": "failed",
                                "kind": "chat",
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
                    self._backend_failure(error, route)
                    REQUESTS.labels(model=model, status="error").inc()
                    PROVIDER_REQUESTS.labels(
                        provider=route.provider, model=model, status="error"
                    ).inc()
                    raise error from exc
                except asyncio.CancelledError:
                    CANCELLED_REQUESTS.labels(kind="embedding").inc()
                    route.circuit.abandon_trial()
                    raise
                except Exception as exc:
                    error = InferenceError("INFERENCE_ERROR", _safe_exc_text(exc), True, 503)
                    self._backend_failure(error, route)
                    REQUESTS.labels(model=model, status="error").inc()
                    PROVIDER_REQUESTS.labels(
                        provider=route.provider, model=model, status="error"
                    ).inc()
                    raise error from exc
                finally:
                    self._deactivate_model(model)
            except asyncio.CancelledError:
                if not acquired:
                    CANCELLED_REQUESTS.labels(kind="queued").inc()
                route.circuit.abandon_trial()
                raise
        finally:
            if acquired:
                self._release_slot(request_id, model)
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
    ) -> dict[str, Any]:
        model = str(payload.get("model") or settings.default_model)
        model_manager.validate_chat(model)
        route = self._resolve_model(model)
        _enforce_request_capabilities(route, payload)
        payload = await _admit_context_window(
            payload,
            route.backend,
            model=route.upstream_model,
            metric_model=model,
        )
        payload = dict(payload)
        payload.setdefault("max_tokens", settings.max_output_tokens)
        request_id = request_id or self._new_request_id()
        attempted = {route.model}
        while True:
            try:
                return await self._chat_once(route, payload, request_id, tenant=tenant, actor=actor)
            except InferenceError as exc:
                fallback = self._fallback_route(route, attempted, exc)
                if fallback is None:
                    raise
                FALLBACKS.labels(
                    model=route.model,
                    fallback=fallback.model,
                    reason=exc.code,
                ).inc()
                attempted.add(fallback.model)
                route = fallback
                # A fallback may target a different upstream model, so its
                # context window must be admitted independently.
                payload = await _admit_context_window(
                    payload,
                    route.backend,
                    model=route.upstream_model,
                    metric_model=route.model,
                )
                payload = dict(payload)
                payload.setdefault("max_tokens", settings.max_output_tokens)

    def _fallback_route(
        self,
        route: ResolvedRoute,
        attempted: set[str],
        exc: InferenceError,
    ) -> ResolvedRoute | None:
        # Only a failure that provably happened before generation started is
        # eligible. Timeouts, read failures and post-stream errors are
        # ambiguous and are never replayed.
        if not exc.safe_to_retry or not route.fallback:
            return None
        for candidate in route.fallback:
            if candidate in attempted:
                continue
            target = self._registry.route(candidate) if self._registry else None
            source = route.route
            if target is None or (
                source is not None and not target.supports_capabilities(source.capabilities)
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
    ) -> dict[str, Any]:
        model = route.model
        self._enqueue()
        enqueued = time.perf_counter()
        acquired = False
        queued = True
        started = time.perf_counter()
        try:
            try:
                await self._acquire_slot(model, enqueued, request_id, route)
                acquired = True
                self._dequeue()
                queued = False
                try:
                    warm = await self._prepare(model)
                except InferenceError:
                    # `_prepare` records `_backend_failure` + releases the
                    # half-open trial; nothing more to record here (GW-15).
                    raise
                try:
                    admit_request()
                except InferenceError:
                    # `_prepare` started a half-open trial; rejecting admission
                    # produces no verdict, so release the trial (GW-15).
                    RESOURCE_REJECTIONS.inc()
                    route.circuit.abandon_trial()
                    raise
                model_manager.activate(model, warm)
                self._activate_model(model)
                try:
                    result = await asyncio.wait_for(
                        route.backend.chat(route.upstream_model, payload),
                        timeout=settings.chat_timeout_seconds,
                    )
                    route.circuit.success()
                    self._record_circuit(route.circuit, route.provider)
                    self._record_loaded(route)
                    usage = result.get("usage", {}) if isinstance(result.get("usage"), dict) else {}
                    prompt_n = usage.get("prompt_tokens") or usage.get("input_tokens") or 0
                    completion_n = usage.get("completion_tokens") or usage.get("output_tokens") or 0
                    try:
                        TOKENS.labels(model=model, kind="prompt").inc(int(prompt_n) or 0)
                        TOKENS.labels(model=model, kind="completion").inc(int(completion_n) or 0)
                    except (TypeError, ValueError):
                        pass
                    self._record_inference_metrics(
                        model,
                        result,
                        request_id=request_id,
                        provider=route.provider,
                        tenant=tenant,
                        actor=actor,
                        wall_seconds=max(0.0, time.perf_counter() - started),
                    )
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
                    route.circuit.abandon_trial()
                    raise
                except InferenceError as exc:
                    self._backend_failure(exc, route)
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
                    self._backend_failure(error, route)
                    REQUESTS.labels(model=model, status="error").inc()
                    PROVIDER_REQUESTS.labels(
                        provider=route.provider, model=model, status="error"
                    ).inc()
                    raise error from exc
                except Exception as exc:
                    error = InferenceError("INFERENCE_ERROR", _safe_exc_text(exc), True, 503)
                    self._backend_failure(error, route)
                    REQUESTS.labels(model=model, status="error").inc()
                    PROVIDER_REQUESTS.labels(
                        provider=route.provider, model=model, status="error"
                    ).inc()
                    raise error from exc
                finally:
                    self._deactivate_model(model)
            except asyncio.CancelledError:
                if not acquired:
                    CANCELLED_REQUESTS.labels(kind="queued").inc()
                route.circuit.abandon_trial()
                raise
        finally:
            if acquired:
                self._release_slot(request_id, model)
            if queued:
                await self._release()

    async def prepare_stream(
        self, payload: dict[str, Any], request_id: str | None = None
    ) -> StreamLease:
        """Admit a stream before HTTP headers are committed by StreamingResponse."""
        model = str(payload.get("model") or settings.default_model)
        model_manager.validate_chat(model)
        route = self._resolve_model(model)
        _require_capability(route, "streaming", "stream=true")
        payload = await _admit_context_window(
            payload,
            route.backend,
            model=route.upstream_model,
            metric_model=model,
        )
        payload = dict(payload)
        payload.setdefault("max_tokens", settings.max_output_tokens)
        request_id = request_id or self._new_request_id()
        self._enqueue()
        enqueued = time.perf_counter()
        acquired = False
        queued = True
        lease_created = False
        try:
            await self._acquire_slot(model, enqueued, request_id, route)
            acquired = True
            self._dequeue()
            queued = False
            try:
                warm = await self._prepare(model)
            except InferenceError as exc:
                # `_prepare` records `_backend_failure` + releases the
                # half-open trial; nothing more to record here (GW-15).
                # Streaming fallback parity with non-streaming `chat`: replay a
                # provably-safe failure on a capability-compatible fallback.
                attempted = {route.model}
                fallback = self._fallback_route(route, attempted, exc)
                if fallback is None:
                    raise
                self._release_slot(request_id, model)
                await self._acquire_slot(model, enqueued, request_id, fallback)
                FALLBACKS.labels(model=route.model, fallback=fallback.model, reason=exc.code).inc()
                route = fallback
                warm = await self._prepare(fallback.model)
            try:
                admit_request()
            except InferenceError:
                # `_prepare` started a half-open trial; rejecting admission
                # produces no verdict, so release the trial (GW-15).
                RESOURCE_REJECTIONS.inc()
                route.circuit.abandon_trial()
                raise
            model_manager.activate(model, warm)
            self._activate_model(model)
            lease = StreamLease(
                model=model,
                request_id=request_id,
                payload=payload,
                provider=route.provider,
                backend=route.backend,
                upstream_model=route.upstream_model,
                protocol=route.protocol,
                circuit=route.circuit,
                cache_key=route.cache_key,
            )
            lease.lease_key = f"{request_id}#{uuid.uuid4().hex}"
            self._leases[lease.lease_key] = lease
            lease_created = True
            return lease
        except asyncio.CancelledError:
            if not acquired:
                CANCELLED_REQUESTS.labels(kind="queued").inc()
            route.circuit.abandon_trial()
            raise
        finally:
            # Preparation failures must not leak the semaphore or queue token.
            if acquired and not lease_created:
                self._release_slot(request_id, model)
            if queued:
                await self._release()

    def release_stream(self, lease: StreamLease) -> None:
        """Release a prepared stream slot idempotently (also used by response cleanup)."""
        if lease.released:
            return
        lease.released = True
        self._leases.pop(lease.lease_key or lease.request_id, None)
        self._deactivate_model(lease.model)
        self._release_slot(lease.request_id, lease.model)

    async def stream(
        self,
        payload: dict[str, Any],
        request_id: str | None = None,
        *,
        lease: StreamLease | None = None,
    ) -> AsyncIterator[str]:
        """Return a streaming iterator, admitting the request before the first body byte."""
        prepared = lease or await self.prepare_stream(payload, request_id)
        return self._stream_prepared(prepared.payload or payload, prepared)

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
        payload.setdefault("max_tokens", settings.max_output_tokens)
        started: float | None = None
        first_token: float | None = None
        # The stale sweeper cancels this task if the client abandons the
        # stream and normal cleanup never runs.
        lease.task = asyncio.current_task()
        prompt = 0
        completion = 0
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
                        async with asyncio.timeout(settings.stream_timeout_seconds):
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
                        prompt = int(openai_usage.get("prompt_tokens") or 0)
                        completion = int(openai_usage.get("completion_tokens") or 0)
                        if prompt:
                            TOKENS.labels(model=model, kind="prompt").inc(prompt)
                        if completion:
                            TOKENS.labels(model=model, kind="completion").inc(completion)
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
                route.circuit.success()
                self._record_circuit(route.circuit, route.provider)
                self._record_loaded(route)
                REQUESTS.labels(model=model, status="success").inc()
                try:
                    record_run(
                        {
                            "run_id": lease.request_id,
                            "request_id": lease.request_id,
                            "model": model,
                            "provider": route.provider,
                            "status": "succeeded",
                            "stream": True,
                            "prompt_tokens": prompt,
                            "completion_tokens": completion,
                            "total_tokens": (prompt or 0) + (completion or 0),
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
                            "queue_seconds": None,
                        }
                    )
                except Exception:
                    pass
                PROVIDER_REQUESTS.labels(
                    provider=route.provider, model=model, status="success"
                ).inc()
                PROVIDER_LATENCY.labels(provider=route.provider, model=model).observe(
                    time.perf_counter() - started
                )
            except asyncio.CancelledError:
                CANCELLED_REQUESTS.labels(kind="stream").inc()
                route.circuit.abandon_trial()
                raise
            except InferenceError as exc:
                self._backend_failure(exc, route)
                REQUESTS.labels(model=model, status="error").inc()
                PROVIDER_REQUESTS.labels(provider=route.provider, model=model, status="error").inc()
                raise
            except TimeoutError as exc:
                error = InferenceError(
                    "MODEL_TIMEOUT",
                    f"No upstream streaming chunk received for {settings.stream_timeout_seconds:.1f}s",
                    True,
                    504,
                )
                self._backend_failure(error, route)
                REQUESTS.labels(model=model, status="error").inc()
                PROVIDER_REQUESTS.labels(provider=route.provider, model=model, status="error").inc()
                raise error from exc
            except Exception as exc:
                error = InferenceError("INFERENCE_ERROR", _safe_exc_text(exc), True, 503)
                self._backend_failure(error, route)
                REQUESTS.labels(model=model, status="error").inc()
                PROVIDER_REQUESTS.labels(provider=route.provider, model=model, status="error").inc()
                raise error from exc
            finally:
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
            active.append(
                {
                    "request_id": item["request_id"],
                    "model": item["model"],
                    "backend": item["backend"],
                    "age_seconds": round(max(0.0, now - item["started_at"]), 3),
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
                # A readiness probe doubles as the half-open trial verdict: a
                # passing probe confirms the provider backend and must close the
                # trial instead of leaving it armed in half-open limbo.
                try:
                    runtime.circuit.allow()
                    runtime.circuit.success()
                    self._record_circuit(runtime.circuit, runtime.name)
                except CircuitOpenError:
                    # The trial is still in progress; keep treating the provider
                    # as open until the trial reports a verdict.
                    pass

        refreshed: dict[str, bool] = {}
        available_by_provider: dict[str, set[str]] = {}
        for runtime in runtimes:
            try:
                ok = await model_manager.refresh(runtime.backend, cache_key=runtime.cache_key)
            except Exception:  # a broken catalog is unusable, not a crash
                ok = False
            refreshed[runtime.name] = ok
            available_by_provider[runtime.name] = (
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
            self._check_circuit()
        except InferenceError:
            return {"ready": False, "reason": "circuit_open"}
        # A readiness probe doubles as the half-open trial verdict: once the
        # backend health check passes, the trial is confirmed and the circuit
        # must close. Without this success verdict a passing probe leaves the
        # breaker wedged in half-open limbo (every later probe would re-arm a
        # trial that never resolves) and the gateway stays unready forever.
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
        await self._ollama.close()
        await self._llama.close()
        if self._registry is not None:
            await self._registry.close()


scheduler = Scheduler()
