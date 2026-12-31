"""Unified asynchronous task execution and modality adapter registry."""

from __future__ import annotations

import asyncio
import base64
import inspect
import ipaddress
import json
import logging
import os
import socket
import ssl
import uuid
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from inference.admission import get_local_admission_controller
from inference.config import settings
from inference.errors import InferenceError
from inference.scheduler import scheduler
from inference.shared_store import get_shared_store, shared_store_path
from inference.task_contracts import TaskJob, TaskRequest

logger = logging.getLogger(__name__)
TaskAdapter = Callable[[TaskRequest, str, str | None], Awaitable[dict[str, Any]]]
_TERMINAL = {"succeeded", "failed", "cancelled"}
_MEMORY: dict[str, dict[str, Any]] = {}
_INPUTS: dict[str, dict[str, Any]] = {}
_ADAPTERS: dict[str, TaskAdapter] = {}
_MAX_MEMORY_TERMINAL_JOBS = 500
_TERMINAL_SAVE_COUNT = 0
_FINALIZING: set[str] = set()
_CAPABILITY = {
    "chat": "chat",
    "vision": "vision",
    "embedding": "embeddings",
    "image_generation": "image_generation",
    "image_editing": "image_editing",
    "video_generation": "video_generation",
    "image_to_video": "image_to_video",
    "text_to_video": "text_to_video",
    "audio_speech": "audio_speech",
    "audio_transcription": "audio_transcription",
    "ocr": "ocr",
    "reranking": "reranking",
}
_LOCAL_PROVIDER_TYPES = {
    "llamacpp",
    "ik_llamacpp",
    "ollama",
    "local",
    "sd",
    "tts",
    "whisper",
    "local_video",
}
_TASK_HTTP_CLIENT: httpx.AsyncClient | None = None


def _client() -> httpx.AsyncClient:
    global _TASK_HTTP_CLIENT
    if _TASK_HTTP_CLIENT is None or _TASK_HTTP_CLIENT.is_closed:
        _TASK_HTTP_CLIENT = httpx.AsyncClient(
            timeout=None,
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
            trust_env=False,
            follow_redirects=False,
        )
    return _TASK_HTTP_CLIENT


async def close_task_clients() -> None:
    global _TASK_HTTP_CLIENT
    if _TASK_HTTP_CLIENT is not None:
        await _TASK_HTTP_CLIENT.aclose()
        _TASK_HTTP_CLIENT = None


def _supported_kwargs(fn: Any, **kwargs: Any) -> dict[str, Any]:
    """Pass optional kwargs only if a (possibly test-monkeypatched) callable accepts them."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return {}
    if any(param.kind is inspect.Parameter.VAR_KEYWORD for param in params):
        return kwargs
    names = {param.name for param in params}
    return {key: value for key, value in kwargs.items() if key in names}


def register_task_adapter(kind: str, adapter: TaskAdapter) -> None:
    _ADAPTERS[kind] = adapter


def _store():
    from inference.shared_store import require_shared_store

    return require_shared_store()


def _prune_memory() -> None:
    now = datetime.now(UTC)
    for key, value in list(_MEMORY.items()):
        if not key.startswith("idempotency:") or not isinstance(value, dict):
            continue
        created_at = value.get("created_at")
        if not created_at:
            continue
        try:
            age = (now - datetime.fromisoformat(created_at)).total_seconds()
        except (TypeError, ValueError):
            continue
        if age > settings.idempotency_retention_seconds:
            _MEMORY.pop(key, None)
    terminal = [jid for jid, val in _MEMORY.items() if str(val.get("status")) in _TERMINAL]
    overflow = len(terminal) - _MAX_MEMORY_TERMINAL_JOBS
    if overflow <= 0:
        return
    # Jobs can finish in a different order from their insertion order.
    terminal.sort(
        key=lambda jid: (
            str(_MEMORY[jid].get("completed_at") or _MEMORY[jid].get("created_at") or ""),
            jid,
        )
    )
    for jid in terminal[:overflow]:
        _MEMORY.pop(jid, None)
        _INPUTS.pop(jid, None)
        for key, value in list(_MEMORY.items()):
            if key.startswith("idempotency:") and isinstance(value, dict):
                if value.get("id") == jid:
                    _MEMORY.pop(key, None)


def _save(job: TaskJob) -> None:
    global _TERMINAL_SAVE_COUNT
    value = job.model_dump(mode="json")
    _MEMORY[job.id] = value
    store = _store()
    if store is not None:
        store.kv_set(f"inference_task:{job.id}", value)
    if job.status in _TERMINAL:
        _prune_memory()
        _TERMINAL_SAVE_COUNT += 1
        if store is not None and _TERMINAL_SAVE_COUNT % 100 == 0:
            import time

            store.prune_task_records(
                now=time.time(),
                retention_seconds=settings.task_retention_seconds,
                idempotency_retention_seconds=settings.idempotency_retention_seconds,
                max_terminal_records=settings.task_max_terminal_records,
            )


def _load(job_id: str) -> TaskJob | None:
    store = _store()
    value = store.kv_get(f"inference_task:{job_id}") if store is not None else None
    if not isinstance(value, dict):
        value = _MEMORY.get(job_id)
    if isinstance(value, dict):
        _MEMORY[job_id] = value
        return TaskJob.model_validate(value)
    return None


def _delete_input(job_id: str) -> None:
    _INPUTS.pop(job_id, None)
    store = _store()
    if store is not None:
        store.kv_delete(f"inference_task_input:{job_id}")


def _validate_remote_media_url(value: str, *, field: str) -> str:
    parsed = urlsplit(value)
    if parsed.scheme not in {"https"} or not parsed.hostname or parsed.username or parsed.password:
        raise InferenceError("INVALID_TASK_INPUT", f"{field} must be an https URL", False, 400)
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or 443, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise InferenceError(
            "INVALID_TASK_INPUT", f"{field} host could not be resolved", False, 400
        ) from exc
    if not infos or any(not ipaddress.ip_address(item[4][0]).is_global for item in infos):
        raise InferenceError(
            "INVALID_TASK_INPUT", f"{field} must not target a private network", False, 400
        )
    return value


async def _validate_remote_media_url_async(value: str, *, field: str) -> str:
    """Async variant: DNS resolution runs off the event loop."""
    return await asyncio.to_thread(_validate_remote_media_url, value, field=field)


def _normalize_image_input(payload: dict[str, Any]) -> str | None:
    value = payload.get("start_image") or payload.get("image_url") or payload.get("image")
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise InferenceError(
            "INVALID_TASK_INPUT", "image input must be a non-empty string", False, 400
        )
    value = value.strip()
    if value.startswith("data:"):
        return value
    if value.startswith("http://") or value.startswith("https://"):
        return _validate_remote_media_url(value, field="image_url")
    # raw base64 (no scheme) is allowed for local/base64 providers
    try:
        base64.b64decode(value, validate=True)
    except Exception as exc:
        raise InferenceError(
            "INVALID_TASK_INPUT", "image input must be a data URL or base64 image", False, 400
        ) from exc
    return value


async def _normalize_image_input_async(payload: dict[str, Any]) -> str | None:
    """Async variant of `_normalize_image_input` (DNS off the loop)."""
    value = payload.get("start_image") or payload.get("image_url") or payload.get("image")
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise InferenceError(
            "INVALID_TASK_INPUT", "image input must be a non-empty string", False, 400
        )
    value = value.strip()
    if value.startswith("data:"):
        return value
    if value.startswith("http://") or value.startswith("https://"):
        return await _validate_remote_media_url_async(value, field="image_url")
    try:
        base64.b64decode(value, validate=True)
    except Exception as exc:
        raise InferenceError(
            "INVALID_TASK_INPUT", "image input must be a data URL or base64 image", False, 400
        ) from exc
    return value


def _route_task_model(request: TaskRequest) -> str:
    from inference.routing import resolve_model_for_request

    resolved_model, resolved_policy, _role, _workload = resolve_model_for_request(
        model=request.model,
        role=request.model_role,
        workload=request.workload,
        policy=request.constraints.policy,
    )
    # apply resolved policy back (workload default may have set it)
    if resolved_policy != request.constraints.policy:
        request.constraints.policy = resolved_policy  # type: ignore[assignment]
    request.model = resolved_model
    if request.kind == "batch":
        return resolved_model or ""
    registry = getattr(scheduler, "_registry", None)
    if registry is None:
        if request.constraints.policy in {
            "hosted_only",
            "prefer_hosted",
            "free_first",
            "lowest_cost",
            "quality_first",
            "premium_allowed",
            "automatic",
        }:
            raise InferenceError(
                "ROUTE_UNAVAILABLE",
                "Hosted/automatic routing requires a provider registry",
                False,
                400,
            )
        return request.model or (
            settings.embedding_model if request.kind == "embedding" else settings.default_model
        )
    capability = _CAPABILITY[request.kind]
    if request.kind == "video_generation":
        capability = (
            "image_to_video"
            if request.input.get("image_url") or request.input.get("contents")
            else "text_to_video"
        )
    required = {capability}
    if request.kind == "ocr":
        required.update({"chat", "vision"})
    elif request.kind == "reranking":
        required.add("chat")
    policy = (request.constraints.policy or "local_first").strip().lower()
    policy_alias = {
        "prefer_local": "local_first",
        "prefer_hosted": "hosted_only",
        "hybrid": "automatic",
    }
    policy = policy_alias.get(policy, policy)
    explicit_route = registry.route(request.model) if request.model else None
    if request.model and explicit_route is None:
        raise InferenceError("UNKNOWN_MODEL", f"Unknown model route '{request.model}'", False, 400)
    candidates = []
    for route in registry.routes.values():
        if not all(route.supports(item) for item in required):
            continue
        runtime = registry.provider(route.provider)
        if runtime is None:
            continue
        local = runtime.config.type in _LOCAL_PROVIDER_TYPES
        if policy == "local_only" and not local:
            continue
        if policy == "hosted_only" and local:
            continue
        # premium_allowed/local_first/automatic/free_first/lowest_cost/quality_first may include hosted
        if explicit_route is not None and route.id != explicit_route.id:
            continue
        candidates.append((route, local))
    if not candidates:
        raise InferenceError(
            "ROUTE_UNAVAILABLE", f"No {capability} route satisfies policy '{policy}'", False, 400
        )
    if request.model:
        return candidates[0][0].id
    # Historical latency, throughput and reliability form the benchmark score.
    from inference.model_selection import benchmark_summary

    stats = {row["model"]: row for row in benchmark_summary(limit=300)}

    def _known_zero_cost(route) -> bool:
        # Only local routes are known-zero by default. Never assume hosted is free.
        runtime = registry.provider(route.provider)
        if runtime is not None and runtime.config.type in _LOCAL_PROVIDER_TYPES:
            return True
        prices = [
            getattr(route, "input_cost_per_million_tokens", None),
            getattr(route, "output_cost_per_million_tokens", None),
            getattr(route, "image_cost_usd", None),
            getattr(route, "video_cost_per_second_usd", None),
            getattr(route, "audio_cost_per_second_usd", None),
        ]
        known = [p for p in prices if p is not None]
        return bool(known) and all(p == 0 for p in known)

    def _cost_hint(route) -> float:
        # Conservative cost hint for ordering only (unknown => +inf, never "free").
        vals = [
            v
            for v in [
                getattr(route, "input_cost_per_million_tokens", None),
                getattr(route, "output_cost_per_million_tokens", None),
                getattr(route, "image_cost_usd", None),
                getattr(route, "video_cost_per_second_usd", None),
                getattr(route, "audio_cost_per_second_usd", None),
            ]
            if v is not None
        ]
        if not vals:
            # Local zero-cost handled above; unknown hosted cost sorts last for cost policies.
            runtime = registry.provider(route.provider)
            if runtime is not None and runtime.config.type in _LOCAL_PROVIDER_TYPES:
                return 0.0
            return float("inf")
        return float(sum(vals))

    def score(item):
        route, local = item
        sample = stats.get(route.id, {})
        success = float(sample.get("success_rate") or 0) if sample.get("samples", 0) >= 3 else 0
        tps = float(sample.get("median_tokens_per_second") or 0)
        latency = float(sample.get("median_latency_ms") or 1e9)
        cost = _cost_hint(route)
        free = 0 if _known_zero_cost(route) else 1
        locality = 0 if local else 1
        # Policy-specific ordering; preserve local preference for existing/local-first defaults.
        if policy in {"local_only", "local_first"}:
            return (locality, -success, -tps, latency, route.id)
        if policy == "hosted_only":
            return (locality, -success, -tps, latency, route.id)  # hosted already filtered
        if policy == "free_first":
            return (free, locality, cost, -success, latency, route.id)
        if policy == "lowest_cost":
            return (cost, locality, -success, latency, route.id)
        if policy == "quality_first":
            return (-success, latency, locality, cost, route.id)
        if policy == "premium_allowed":
            return (-success, latency, cost, locality, route.id)
        # automatic: respect local-first for safety, then success/latency/cost
        return (locality, -success, latency, cost, -tps, route.id)

    # Budget/premium safety: if policy disallows paid premium by name, keep as-is;
    # hard spending limits are enforced by billing.reserve().
    if policy == "free_first":
        # Prefer known-zero/free routes; if none, fall back to local-only candidates
        # rather than silently selecting paid hosted providers.
        free_candidates = [(r, local) for (r, local) in candidates if _known_zero_cost(r)]
        if free_candidates:
            candidates = free_candidates
        else:
            local_candidates = [(r, bool(local)) for (r, local) in candidates if local]
            if local_candidates:
                candidates = local_candidates
            else:
                raise InferenceError(
                    "ROUTE_UNAVAILABLE",
                    "No free/local route available under free_first policy",
                    False,
                    400,
                )

    if policy == "lowest_cost":
        # Never pick an unknown-cost hosted route when a known-cost route exists.
        known = [(r, local) for (r, local) in candidates if _cost_hint(r) != float("inf")]
        if known:
            candidates = known

    return sorted(candidates, key=score)[0][0].id


def _require_local_service_provider(model: str, kind: str) -> None:
    """Prevent service passthrough adapters from violating a hosted-only route."""
    registry = getattr(scheduler, "_registry", None)
    if registry is None:
        return
    route = registry.route(model)
    runtime = registry.provider(route.provider) if route is not None else None
    if runtime is None or runtime.config.type not in _LOCAL_PROVIDER_TYPES:
        raise InferenceError(
            "CAPABILITY_UNSUPPORTED",
            f"No provider-specific {kind} adapter is registered for the selected route",
            False,
            400,
        )


async def _notify_callback(url: str | None, job: TaskJob) -> None:
    """Deliver callbacks over HTTPS to a pinned, globally routable address."""
    if not url:
        return
    if any(ord(character) < 0x20 or ord(character) == 0x7F for character in url):
        logger.warning("task callback URL contains control characters")
        return
    writer: asyncio.StreamWriter | None = None
    try:
        parsed = urlsplit(url)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.fragment
        ):
            return
        port = parsed.port or 443
        try:
            host_ip = ipaddress.ip_address(parsed.hostname)
        except ValueError:
            tls_hostname = parsed.hostname.encode("idna").decode("ascii")
            host_header = tls_hostname
        else:
            tls_hostname = host_ip.compressed
            host_header = f"[{host_ip.compressed}]" if host_ip.version == 6 else host_ip.compressed
        addresses = await asyncio.to_thread(
            socket.getaddrinfo,
            tls_hostname,
            port,
            type=socket.SOCK_STREAM,
        )
        resolved: list[str] = []
        for item in addresses:
            address = ipaddress.ip_address(item[4][0])
            if not address.is_global:
                logger.warning("task callback blocked for non-public address: %s", tls_hostname)
                return
            resolved.append(str(address))
        if not resolved:
            return
        pinned_ip = resolved[0]
        payload = {
            "id": job.id,
            "object": job.object,
            "kind": job.kind,
            "status": job.status,
            "progress": job.progress,
            "result": job.result,
            "error": job.error,
            "usage": job.usage.model_dump(mode="json"),
        }
        body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if port != 443:
            host_header = f"{host_header}:{port}"
        request_target = quote(parsed.path or "/", safe="/%:@!$&'()*+,;=-._~")
        if parsed.query:
            query_safe = "/?%:@!$&'()*+,;=-._~"
            query = quote(parsed.query, safe=query_safe)
            request_target = request_target + "?" + query
        request = (
            f"POST {request_target} HTTP/1.1\r\n"
            f"Host: {host_header}\r\n"
            "Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: close\r\n"
            "User-Agent: jarvis-inference-callback/1\r\n\r\n"
        ).encode("ascii") + body
        async with asyncio.timeout(5.0):
            reader, writer = await asyncio.open_connection(
                host=pinned_ip,
                port=port,
                ssl=ssl.create_default_context(),
                server_hostname=tls_hostname,
            )
            writer.write(request)
            await writer.drain()
            status_line = await reader.readline()
            try:
                status_code = int(status_line.split(b" ", 2)[1])
            except (IndexError, ValueError):
                raise OSError("invalid HTTP response from task callback")
            if status_code >= 400:
                logger.warning("task callback returned HTTP %s for %s", status_code, job.id)
    except Exception:
        logger.warning("task callback delivery failed for %s", job.id, exc_info=True)
    finally:
        if writer is not None:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass


class TaskManager:
    def __init__(self) -> None:
        self._queue: asyncio.Queue[str] = asyncio.Queue(maxsize=max(1, settings.max_queue_size))
        self._workers: list[asyncio.Task] = []
        self._running: dict[str, asyncio.Task] = {}
        self._closed = True
        self._worker_id = uuid.uuid4().hex
        self._execution_limit = asyncio.Semaphore(max(1, min(4, settings.max_concurrent_requests)))
        self._retention_task: asyncio.Task[None] | None = None
        self._last_shared_poll = 0.0
        self._last_stale_recovery = 0.0

    def start(self) -> None:
        if self._workers and all(not worker.done() for worker in self._workers):
            return
        previous_worker_id = self._worker_id
        self._worker_id = uuid.uuid4().hex
        self._closed = False
        self._queue = asyncio.Queue(maxsize=max(1, settings.max_queue_size))
        self._execution_limit = asyncio.Semaphore(max(1, min(4, settings.max_concurrent_requests)))
        store = _store()
        if store is not None:
            import time

            try:
                pruned = store.prune_task_records(
                    now=time.time(),
                    retention_seconds=settings.task_retention_seconds,
                    idempotency_retention_seconds=settings.idempotency_retention_seconds,
                    max_terminal_records=settings.task_max_terminal_records,
                )
                if any(pruned.values()):
                    logger.info("task retention cleanup: %s", pruned)
            except Exception:
                logger.warning("startup task retention cleanup failed", exc_info=True)
        persisted_jobs = (
            store.kv_list("inference_task:")
            if store is not None
            else {
                job_id: value
                for job_id, value in _MEMORY.items()
                if isinstance(value, dict) and value.get("object") == "inference.task"
            }
        )
        if persisted_jobs:
            for _key, value in persisted_jobs.items():
                if not isinstance(value, dict):
                    if store is not None:
                        store.delete_task_record(str(_key).removeprefix("inference_task:"))
                    continue
                try:
                    job = TaskJob.model_validate(value)
                except Exception:
                    logger.warning(
                        "discarding malformed persisted task record %s", _key, exc_info=True
                    )
                    if store is not None:
                        malformed_id = value.get("id")
                        task_id = (
                            malformed_id
                            if isinstance(malformed_id, str) and malformed_id
                            else str(_key).removeprefix("inference_task:")
                        )
                        store.delete_task_record(task_id)
                    continue
                _MEMORY[job.id] = value
                if job.status == "queued":
                    input_value = _INPUTS.get(job.id)
                    if input_value is None and store is not None:
                        input_value = store.kv_get(f"inference_task_input:{job.id}")
                    if isinstance(input_value, dict):
                        _INPUTS[job.id] = input_value
                        # Leave overflow jobs durable; idle workers discover them
                        # through next_queued_task_id after the local queue drains.
                        if not self._queue.full():
                            self._queue.put_nowait(job.id)
                    else:
                        job.status = "failed"
                        job.error = {
                            "code": "TASK_RECOVERY_INPUT_MISSING",
                            "message": "Recovered task input payload is missing",
                            "retryable": True,
                        }
                        job.completed_at = datetime.now(UTC)
                        _save(job)
                        _delete_input(job.id)
                elif job.status in {"routing", "running"}:
                    if store is not None:
                        # The shared stale-task sweeper owns recovery so it can
                        # settle budgets and deliver callbacks through one path.
                        # Never discard the callback payload during synchronous startup.
                        continue
                    if job.metadata.get("worker_id") != previous_worker_id:
                        continue
                    job.status = "failed"
                    job.error = {
                        "code": "WORKER_RESTARTED",
                        "message": "Worker stopped before task completion",
                        "retryable": True,
                    }
                    job.completed_at = datetime.now(UTC)
                    _save(job)
        self._workers = [
            asyncio.create_task(self._work(), name=f"inference-task-worker-{index}")
            for index in range(max(1, min(4, settings.max_concurrent_requests)))
        ]
        if store is not None and (self._retention_task is None or self._retention_task.done()):
            self._retention_task = asyncio.create_task(
                self._retention_loop(), name="inference-task-retention"
            )

    async def _retention_loop(self) -> None:
        """Enforce persistent age/count bounds even during quiet periods."""
        import time

        interval = min(300.0, max(1.0, settings.task_retention_seconds / 20.0))
        while True:
            await asyncio.sleep(interval)
            _prune_memory()
            store = _store()
            if store is None:
                continue
            try:
                result = await asyncio.to_thread(
                    store.prune_task_records,
                    now=time.time(),
                    retention_seconds=settings.task_retention_seconds,
                    idempotency_retention_seconds=settings.idempotency_retention_seconds,
                    max_terminal_records=settings.task_max_terminal_records,
                )
                if any(result.values()):
                    logger.info("periodic task retention cleanup: %s", result)
            except Exception:
                logger.warning("periodic task retention cleanup failed", exc_info=True)

    async def close(self) -> None:
        self._closed = True
        if self._retention_task is not None:
            self._retention_task.cancel()
            await asyncio.gather(self._retention_task, return_exceptions=True)
            self._retention_task = None
        for task in tuple(self._running.values()):
            task.cancel()
        for worker in self._workers:
            worker.cancel()
        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)
        if self._running:
            await asyncio.gather(*self._running.values(), return_exceptions=True)
        self._workers.clear()
        self._running.clear()

    @staticmethod
    def _idempotency_fingerprint(request: TaskRequest) -> str:
        import hashlib

        payload = request.model_dump(
            mode="json", exclude={"idempotency_key", "callback_url", "metadata"}
        )
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def submit(self, request: TaskRequest, tenant: str | None, source: str) -> TaskJob:
        if self._closed:
            raise InferenceError(
                "TASK_SERVICE_UNAVAILABLE", "Task worker is not running", True, 503
            )
        store = _store()
        if shared_store_path() and store is None:
            raise InferenceError(
                "SHARED_STORE_UNAVAILABLE",
                "Shared task storage is configured but unavailable",
                True,
                503,
            )
        fingerprint = self._idempotency_fingerprint(request) if request.idempotency_key else None
        idempotency_key = (
            f"idempotency:{tenant or 'shared'}:{request.idempotency_key}"
            if request.idempotency_key
            else None
        )
        if idempotency_key:
            previous = (
                store.get_idempotency_record(
                    idempotency_key, settings.idempotency_retention_seconds
                )
                if store is not None
                else _MEMORY.get(idempotency_key)
            )
            if store is None and isinstance(previous, dict) and previous.get("created_at"):
                try:
                    age = (
                        datetime.now(UTC) - datetime.fromisoformat(previous["created_at"])
                    ).total_seconds()
                except (TypeError, ValueError):
                    age = settings.idempotency_retention_seconds + 1
                if age > settings.idempotency_retention_seconds:
                    _MEMORY.pop(idempotency_key, None)
                    previous = None
            if isinstance(previous, dict) and previous.get("id"):
                prior = previous.get("fingerprint")
                if prior and fingerprint and prior != fingerprint:
                    raise InferenceError(
                        "IDEMPOTENCY_CONFLICT",
                        "idempotency_key was already used with a different payload",
                        False,
                        409,
                    )
                existing = self.get(previous["id"], tenant)
                if existing is not None:
                    return existing
                raise InferenceError(
                    "IDEMPOTENCY_STATE_INCONSISTENT",
                    "The idempotency record references a task that no longer exists",
                    True,
                    503,
                )
        if self._queue.full():
            raise InferenceError("TASK_QUEUE_FULL", "Task queue is full", True, 429)
        job = TaskJob(
            kind=request.kind,
            model=request.model,
            metadata={
                **request.metadata,
                "tenant": tenant or "",
                "source": source,
                "idempotency_key": request.idempotency_key or "",
            },
        )
        input_value = request.model_dump(mode="json")
        idempotency_value = (
            {
                "id": job.id,
                "fingerprint": fingerprint,
                "created_at": datetime.now(UTC).isoformat(),
            }
            if idempotency_key
            else None
        )
        if store is not None:
            previous = store.create_task_submission(
                job.id,
                job.model_dump(mode="json"),
                input_value,
                idempotency_key=idempotency_key,
                idempotency_value=idempotency_value,
                idempotency_retention_seconds=settings.idempotency_retention_seconds,
            )
            if previous is not None:
                prior = previous.get("fingerprint")
                if prior and fingerprint and prior != fingerprint:
                    raise InferenceError(
                        "IDEMPOTENCY_CONFLICT",
                        "idempotency_key was already used with a different payload",
                        False,
                        409,
                    )
                existing = self.get(previous["id"], tenant)
                if existing is not None:
                    return existing
                raise InferenceError(
                    "IDEMPOTENCY_STATE_INCONSISTENT",
                    "The idempotency record references a task that no longer exists",
                    True,
                    503,
                )
            _MEMORY[job.id] = job.model_dump(mode="json")
            _INPUTS[job.id] = input_value
            if idempotency_key and idempotency_value is not None:
                _MEMORY[idempotency_key] = idempotency_value
        else:
            _INPUTS[job.id] = input_value
            _save(job)
            if idempotency_key and idempotency_value is not None:
                _MEMORY[idempotency_key] = idempotency_value
        self._queue.put_nowait(job.id)
        return job

    def get(self, job_id: str, tenant: str | None) -> TaskJob | None:
        job = _load(job_id)
        if job is None:
            return None
        owner = job.metadata.get("tenant") or None
        return job if tenant is None or owner == tenant else None

    def _touch_heartbeat(self, job_id: str) -> None:
        job = _load(job_id)
        if job is None or job.status in _TERMINAL:
            return
        job.metadata = {
            **job.metadata,
            "heartbeat_at": datetime.now(UTC).isoformat(),
            "worker_pid": str(os.getpid()),
            "worker_id": self._worker_id,
        }
        _save(job)

    def update_progress(self, job_id: str, status: str, detail: dict[str, Any]) -> None:
        job = _load(job_id)
        if job is None or job.status in _TERMINAL:
            return
        requested = detail.get("progress")
        if isinstance(requested, (int, float)):
            job.progress = max(job.progress, min(0.99, max(0.0, float(requested))))
        else:
            job.progress = 0.5 if status.lower() == "processing" else max(job.progress, 0.1)
        meta = {
            **job.metadata,
            "heartbeat_at": datetime.now(UTC).isoformat(),
            "worker_pid": str(os.getpid()),
            "worker_id": self._worker_id,
        }
        provider_task_id = detail.get("provider_task_id") or detail.get("id")
        if provider_task_id and status.lower() in {"submitted", "processing", "queued", "running"}:
            meta["provider_task_id"] = str(provider_task_id)
        job.metadata = meta
        _save(job)

    async def _cancel_upstream(self, job: TaskJob) -> None:
        provider_task_id = str(job.metadata.get("provider_task_id") or "")
        if not provider_task_id or not job.model:
            return
        runtime = self._runtime_for(job.model)
        backend = getattr(runtime, "backend", None) if runtime is not None else None
        cancel = getattr(backend, "cancel", None)
        if cancel is None:
            return
        try:
            await cancel(provider_task_id)
        except Exception:
            logger.warning("upstream cancel failed for %s", job.id, exc_info=True)

    def cancel(self, job_id: str, tenant: str | None) -> TaskJob | None:
        job = self.get(job_id, tenant)
        if job is None:
            return None
        if job.status in _TERMINAL:
            return job
        was_active = job.status in {"routing", "running"}
        owner = job.metadata.get("worker_id")
        task = self._running.get(job_id)
        remote_owner = (
            task is None and was_active and owner is not None and owner != self._worker_id
        )
        job.status = "cancelled"
        job.completed_at = datetime.now(UTC)
        _save(job)
        if task is not None:
            task.cancel()
        asyncio.create_task(self._cancel_upstream(job))
        if task is None and not remote_owner:
            request_data = _INPUTS.get(job_id)
            store = _store()
            if request_data is None and store is not None:
                request_data = store.kv_get(f"inference_task_input:{job_id}")
            callback_url = None
            if isinstance(request_data, dict):
                try:
                    callback_url = TaskRequest.model_validate(request_data).callback_url
                except Exception:
                    logger.warning("invalid callback payload for cancelled task %s", job_id)
            asyncio.create_task(
                self._finalize_terminal_task(job_id, job, callback_url, settle_budget=True)
            )
        # A different worker owns active work. Leave its input intact so that
        # its heartbeat observes cancellation and performs final cleanup once.
        return _load(job_id)

    async def _work(self) -> None:
        while True:
            from_local_queue = True
            try:
                job_id: str | None = await asyncio.wait_for(self._queue.get(), timeout=1.0)
            except TimeoutError:
                from_local_queue = False
                store = _store()
                if store is None:
                    if shared_store_path():
                        await asyncio.sleep(0.1)
                        continue
                    job_id = next(
                        (
                            str(value.get("id") or key)
                            for key, value in _MEMORY.items()
                            if isinstance(value, dict)
                            and value.get("object") == "inference.task"
                            and value.get("status") == "queued"
                            and str(value.get("id") or key) not in self._running
                        ),
                        None,
                    )
                    if job_id is None:
                        await asyncio.sleep(0.1)
                        continue
                else:
                    now = asyncio.get_running_loop().time()
                    if now - self._last_stale_recovery >= 15.0:
                        self._last_stale_recovery = now
                        try:
                            stale_after = max(60.0, settings.queue_timeout_seconds + 30.0)
                            recovered = await asyncio.to_thread(
                                store.recover_stale_tasks, stale_after
                            )
                            for recovered_id in recovered:
                                running = self._running.get(recovered_id)
                                if running is not None:
                                    running.cancel()
                                    await asyncio.gather(running, return_exceptions=True)
                                else:
                                    recovered_job = self.get(recovered_id, None)
                                    if recovered_job is not None:
                                        await self._finalize_terminal_before_execution(
                                            recovered_id, recovered_job
                                        )
                        except Exception:
                            logger.warning("stale task recovery scan failed", exc_info=True)
                    if now - self._last_shared_poll < 1.0:
                        await asyncio.sleep(0.1)
                        continue
                    self._last_shared_poll = now
                    try:
                        pending_finalization = await asyncio.to_thread(
                            store.next_terminal_task_to_finalize
                        )
                    except Exception:
                        logger.warning("terminal task finalization poll failed", exc_info=True)
                        await asyncio.sleep(0.1)
                        continue
                    if pending_finalization is not None:
                        try:
                            pending_job = TaskJob.model_validate(pending_finalization)
                        except Exception:
                            logger.warning(
                                "malformed terminal task during finalization poll",
                                exc_info=True,
                            )
                            malformed_id = pending_finalization.get("id")
                            if isinstance(malformed_id, str) and malformed_id:
                                await asyncio.to_thread(store.delete_task_record, malformed_id)
                                _MEMORY.pop(malformed_id, None)
                                _INPUTS.pop(malformed_id, None)
                            continue
                        _MEMORY[pending_job.id] = pending_finalization
                        await self._finalize_terminal_before_execution(pending_job.id, pending_job)
                        continue
                    try:
                        job_id = await asyncio.to_thread(store.next_queued_task_id)
                    except Exception:
                        logger.warning("durable task queue poll failed", exc_info=True)
                        await asyncio.sleep(0.1)
                        continue
                    if job_id is None:
                        await asyncio.sleep(0.1)
                        continue
            assert job_id is not None
            try:
                task = asyncio.create_task(self._execute(job_id), name=f"task-{job_id}")
                self._running[job_id] = task
                try:
                    await task
                except asyncio.CancelledError:
                    current = asyncio.current_task()
                    if current is not None and current.cancelling():
                        raise
                except Exception as exc:
                    logger.exception("task worker escaped execution guard: %s", job_id)
                    stranded = _load(job_id)
                    if stranded is not None and stranded.status not in _TERMINAL:
                        stranded.status = "failed"
                        stranded.error = {
                            "code": getattr(exc, "code", "TASK_WORKER_FAILED"),
                            "message": getattr(exc, "message", type(exc).__name__),
                            "retryable": True,
                        }
                        stranded.completed_at = datetime.now(UTC)
                        _save(stranded)
                        request_data = _INPUTS.get(job_id)
                        store = _store()
                        if request_data is None and store is not None:
                            request_data = store.kv_get(f"inference_task_input:{job_id}")
                        callback_url = None
                        if isinstance(request_data, dict):
                            try:
                                callback_url = TaskRequest.model_validate(request_data).callback_url
                            except Exception:
                                logger.warning(
                                    "invalid callback payload for failed task %s", job_id
                                )
                        await self._finalize_terminal_task(
                            job_id, stranded, callback_url, settle_budget=True
                        )
                finally:
                    self._running.pop(job_id, None)
            finally:
                if from_local_queue:
                    self._queue.task_done()

    @asynccontextmanager
    async def _shared_admission(self, job_id: str, request: TaskRequest | None = None):
        """Share weighted process-local and optional cross-worker modality capacity."""
        queued_job = _load(job_id)
        task_kind = (
            request.kind
            if request is not None
            else (queued_job.kind if queued_job is not None else "chat")
        )
        model_id = (
            request.model
            if request is not None
            else (queued_job.model if queued_job is not None else None)
        )
        # Scheduler-backed text/understanding adapters acquire through Scheduler.
        if task_kind not in {
            "image_generation",
            "image_editing",
            "video_generation",
            "text_to_video",
            "image_to_video",
            "audio_speech",
            "audio_transcription",
        }:
            yield
            return
        store = get_shared_store()
        if store is None and shared_store_path():
            raise InferenceError(
                "SHARED_STORE_UNAVAILABLE",
                "Shared admission storage is configured but unavailable",
                True,
                503,
            )
        weight = (
            3
            if task_kind in {"video_generation", "text_to_video", "image_to_video"}
            else 2
            if task_kind in {"image_generation", "image_editing"}
            else 1
        )
        registry = getattr(scheduler, "registry", None)
        route = registry.route(model_id) if registry is not None and model_id else None
        runtime = (
            registry.provider(route.provider)
            if registry is not None and route is not None
            else None
        )
        provider_limit = runtime.config.max_concurrency if runtime is not None else None
        provider_semaphore = route.semaphore if route is not None else None
        deadline = asyncio.get_running_loop().time() + settings.queue_timeout_seconds

        ttl = (
            max(
                settings.chat_timeout_seconds,
                settings.stream_timeout_seconds,
                settings.embedding_timeout_seconds,
                settings.backend_http_timeout_seconds,
                settings.ocr_timeout_seconds,
            )
            + 300.0
        )
        owner = f"task:{job_id}:{os.getpid()}:{uuid.uuid4().hex}"
        scope_limits: list[tuple[str, int, int]] = []
        if store is not None:
            scope_limits.append(
                (
                    "inference-global",
                    settings.max_concurrent_requests,
                    min(weight, settings.max_concurrent_requests),
                )
            )
            if provider_limit is not None and route is not None:
                scope_limits.insert(0, (f"inference-provider:{route.provider}", provider_limit, 1))

        acquired_scopes: list[str] = []
        # Acquire shared lease first so local capacity is not held while waiting on
        # cross-worker coordination.
        if store is not None:
            while True:
                for scope, limit, lease_weight in scope_limits:
                    if store.acquire_admission_lease(scope, owner, limit, ttl, weight=lease_weight):
                        acquired_scopes.append(scope)
                    else:
                        break
                if len(acquired_scopes) == len(scope_limits):
                    break
                for acquired_scope in acquired_scopes:
                    store.release_admission_lease(acquired_scope, owner)
                acquired_scopes.clear()
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    raise InferenceError(
                        "QUEUE_TIMEOUT",
                        "Shared inference capacity wait exceeded the queue timeout",
                        True,
                        429,
                    )
                await asyncio.sleep(min(0.1, remaining))

        local_weight = None
        controller = None
        try:
            if provider_semaphore is not None:
                try:
                    await asyncio.wait_for(
                        provider_semaphore.acquire(),
                        timeout=max(0.0, deadline - asyncio.get_running_loop().time()),
                    )
                except TimeoutError as exc:
                    raise InferenceError(
                        "QUEUE_TIMEOUT",
                        "Provider queue wait exceeded the queue timeout",
                        True,
                        429,
                    ) from exc
            try:
                controller = get_local_admission_controller(settings.max_concurrent_requests)
            except BaseException:
                if provider_semaphore is not None:
                    provider_semaphore.release()
                raise
            try:
                local_weight = await controller.acquire(
                    weight,
                    timeout=max(0.0, deadline - asyncio.get_running_loop().time()),
                )
            except TimeoutError as exc:
                if provider_semaphore is not None:
                    provider_semaphore.release()
                raise InferenceError(
                    "QUEUE_TIMEOUT",
                    "Local weighted inference capacity wait exceeded the queue timeout",
                    True,
                    429,
                ) from exc
            except BaseException:
                if provider_semaphore is not None:
                    provider_semaphore.release()
                raise

            try:
                if store is not None:
                    request_task = asyncio.current_task()

                    def fail_task_if_lease_lost() -> None:
                        current = _load(job_id)
                        if current is not None and current.status not in _TERMINAL:
                            current.status = "failed"
                            current.error = {
                                "code": "SHARED_ADMISSION_LEASE_LOST",
                                "message": "Shared admission lease could not be renewed",
                                "retryable": True,
                            }
                            current.completed_at = datetime.now(UTC)
                            _save(current)

                    async def renew() -> None:
                        while True:
                            await asyncio.sleep(max(5.0, ttl / 3.0))
                            try:
                                for scope in acquired_scopes:
                                    if not store.renew_admission_lease(scope, owner, ttl):
                                        logger.error(
                                            "task admission lease expired before renewal: %s",
                                            scope,
                                        )
                                        fail_task_if_lease_lost()
                                        if request_task is not None and not request_task.done():
                                            request_task.cancel()
                                        return
                            except Exception:
                                logger.exception("failed to renew task admission lease: %s", job_id)
                                fail_task_if_lease_lost()
                                if request_task is not None and not request_task.done():
                                    request_task.cancel()
                                return

                    heartbeat = asyncio.create_task(renew(), name=f"task-admission-{job_id}")
                    try:
                        yield
                    finally:
                        heartbeat.cancel()
                        try:
                            await heartbeat
                        except asyncio.CancelledError:
                            pass
                else:
                    yield
            finally:
                if store is not None:
                    for acquired_scope in acquired_scopes:
                        try:
                            store.release_admission_lease(acquired_scope, owner)
                        except Exception:
                            logger.warning(
                                "failed to release task admission lease %s for %s",
                                acquired_scope,
                                job_id,
                                exc_info=True,
                            )
        finally:
            try:
                if controller is not None and local_weight is not None:
                    controller.release(local_weight)
            finally:
                if provider_semaphore is not None:
                    provider_semaphore.release()

    async def _execute(self, job_id: str) -> None:
        store = _store()
        if store is None and shared_store_path():
            # Never downgrade a configured multi-worker deployment to
            # process-local task state when its durable store is unavailable.
            return
        # Acquire shared admission before local execution limit so local slots are
        # not held while waiting on cross-worker coordination.
        execution_started = False
        heartbeat_task: asyncio.Task[None] | None = None
        try:
            async with self._shared_admission(job_id):
                async with self._execution_limit:
                    if store is not None:
                        claimed = store.claim_task(job_id, os.getpid(), self._worker_id)
                        if claimed is None:
                            return
                        job = TaskJob.model_validate(claimed)
                        _MEMORY[job_id] = claimed
                    else:
                        loaded_job = _load(job_id)
                        if loaded_job is None or loaded_job.status != "queued":
                            return
                        job = loaded_job
                        job.status = "routing"
                        job.started_at = datetime.now(UTC)
                        job.metadata = {
                            **job.metadata,
                            "heartbeat_at": datetime.now(UTC).isoformat(),
                            "worker_pid": str(os.getpid()),
                            "worker_id": self._worker_id,
                        }
                        _save(job)

                    request_task = asyncio.current_task()

                    async def admission_heartbeat() -> None:
                        while True:
                            await asyncio.sleep(5)
                            latest = _load(job_id)
                            if latest is None:
                                if request_task is not None and not request_task.done():
                                    request_task.cancel()
                                return
                            if latest.status in {"cancelled", "failed"}:
                                if latest.metadata.get("worker_id") != self._worker_id:
                                    if request_task is not None and not request_task.done():
                                        request_task.cancel()
                                return
                            if latest.status == "succeeded":
                                return
                            self._touch_heartbeat(job_id)

                    heartbeat_task = asyncio.create_task(
                        admission_heartbeat(), name=f"task-admission-heartbeat-{job_id}"
                    )
                    try:
                        heartbeat_task.cancel()
                        await asyncio.gather(heartbeat_task, return_exceptions=True)
                        heartbeat_task = None
                        latest = _load(job_id)
                        if latest is None:
                            return
                        if latest.status in _TERMINAL:
                            await self._finalize_terminal_before_execution(job_id, latest)
                            return
                        execution_started = True
                        await self._execute_claimed(job_id, job, store)
                    except asyncio.CancelledError:
                        latest = _load(job_id)
                        if (
                            not execution_started
                            and latest is not None
                            and latest.status in _TERMINAL
                        ):
                            await self._finalize_terminal_before_execution(job_id, latest)
                            return
                        raise
                    finally:
                        if heartbeat_task is not None:
                            heartbeat_task.cancel()
                            await asyncio.gather(heartbeat_task, return_exceptions=True)
        except asyncio.CancelledError:
            latest = _load(job_id)
            if not execution_started and latest is not None and latest.status in _TERMINAL:
                await self._finalize_terminal_before_execution(job_id, latest)
                return
            raise

    async def _finalize_terminal_task(
        self,
        job_id: str,
        job: TaskJob,
        callback_url: str | None,
        *,
        settle_budget: bool = False,
    ) -> None:
        """Run terminal cleanup under one durable finalizer lease per task."""
        store = _store()
        if store is None and shared_store_path():
            logger.error(
                "cannot finalize task %s because configured shared storage is unavailable",
                job_id,
            )
            return
        owner = f"{self._worker_id}:{os.getpid()}:{uuid.uuid4().hex}"
        if store is not None:
            try:
                claimed = await asyncio.to_thread(
                    store.claim_task_finalization, job_id, owner, lease_seconds=60.0
                )
            except Exception:
                logger.warning(
                    "unable to claim terminal task finalization for %s", job_id, exc_info=True
                )
                return
            if not claimed:
                return
        else:
            latest = _load(job_id)
            if job_id in _FINALIZING or (
                latest is not None and latest.metadata.get("finalized_at")
            ):
                return
            _FINALIZING.add(job_id)
        try:
            if settle_budget and store is not None:
                try:
                    store.settle_budget(job_id, 0)
                except Exception:
                    logger.warning(
                        "budget settle failed for terminal task %s", job_id, exc_info=True
                    )
            await self._record_run(job)
            await _notify_callback(callback_url, job)
            # Keep the input (including callback URL) until delivery and the
            # durable completion marker both succeed, so recovery can retry safely.
            if store is not None:
                try:
                    completed = await asyncio.to_thread(
                        store.complete_task_finalization, job_id, owner
                    )
                except Exception:
                    logger.warning(
                        "unable to complete terminal task finalization for %s",
                        job_id,
                        exc_info=True,
                    )
                    return
                if not completed:
                    logger.warning("task finalization lease was lost for %s", job_id)
                    return
            else:
                job.metadata["finalized_at"] = datetime.now(UTC).isoformat()
                _save(job)
            _delete_input(job_id)
        except Exception:
            logger.warning("terminal task finalization failed for %s", job_id, exc_info=True)
        finally:
            _FINALIZING.discard(job_id)

    async def _finalize_terminal_before_execution(self, job_id: str, job: TaskJob) -> None:
        request_data = _INPUTS.get(job_id)
        store = _store()
        if request_data is None and store is not None:
            request_data = store.kv_get(f"inference_task_input:{job_id}")
        callback_url = None
        if isinstance(request_data, dict):
            try:
                callback_url = TaskRequest.model_validate(request_data).callback_url
            except Exception:
                logger.warning("invalid callback payload for terminal task %s", job_id)
        await self._finalize_terminal_task(job_id, job, callback_url, settle_budget=True)

    async def _execute_claimed(self, job_id: str, job: TaskJob, store: Any | None) -> None:
        request_data = _INPUTS.get(job_id)
        if request_data is None and store is not None:
            request_data = store.kv_get(f"inference_task_input:{job_id}")
        tenant = job.metadata.get("tenant") or None
        callback_url = None
        from inference import billing

        request_task = asyncio.current_task()

        async def _heartbeat_loop() -> None:
            while True:
                await asyncio.sleep(5)
                latest = _load(job_id)
                if latest is None:
                    if request_task is not None and not request_task.done():
                        request_task.cancel()
                    return
                if latest.status in {"cancelled", "failed"}:
                    owner = latest.metadata.get("worker_id")
                    if owner != self._worker_id:
                        if request_task is not None and not request_task.done():
                            request_task.cancel()
                    return
                if latest.status in {"succeeded"}:
                    return
                self._touch_heartbeat(job_id)

        heartbeat_task = asyncio.create_task(_heartbeat_loop(), name=f"heartbeat-{job_id}")
        try:
            request = TaskRequest.model_validate(request_data or {})
            callback_url = request.callback_url
            request = request.model_copy(update={"model": _route_task_model(request)})
            job.model = request.model
            job.provider = self._provider_for(request.model)
            job.metadata = {
                **job.metadata,
                "heartbeat_at": datetime.now(UTC).isoformat(),
                "worker_pid": str(os.getpid()),
                "worker_id": self._worker_id,
            }
            _save(job)
            if request.kind != "batch":
                await self._admit_resources(request, job.provider)
            estimate = billing.reserve(tenant, job_id, request, request.model)
            job.usage.estimated_cost_usd = estimate
            _save(job)
            adapter = _ADAPTERS.get(request.kind)
            if adapter is None:
                raise InferenceError(
                    "CAPABILITY_UNSUPPORTED", f"No adapter for {request.kind}", False, 400
                )
            job.status = "running"
            _save(job)
            if request.constraints.max_latency_seconds is not None:
                try:
                    result = await asyncio.wait_for(
                        adapter(request, job.id, tenant),
                        timeout=request.constraints.max_latency_seconds,
                    )
                except TimeoutError as exc:
                    raise InferenceError(
                        "TASK_TIMEOUT", "Task exceeded max_latency_seconds", True, 504
                    ) from exc
            else:
                result = await adapter(request, job.id, tenant)
            latest = _load(job.id)
            if latest is not None and latest.status == "cancelled":
                billing.settle(tenant, job_id, 0)
                return
            actual = billing.estimate_cost(request, request.model, result)
            if actual is None:
                actual = estimate
            job.usage.billed_cost_usd = actual
            usage = result.get("usage") if isinstance(result, dict) else None
            if isinstance(usage, dict):
                job.usage.input_tokens = int(
                    usage.get("prompt_tokens") or usage.get("input_tokens") or 0
                )
                job.usage.output_tokens = int(
                    usage.get("completion_tokens") or usage.get("output_tokens") or 0
                )
                job.usage.audio_seconds = float(usage.get("audio_seconds") or 0)
                job.usage.video_seconds = float(usage.get("video_seconds") or 0)
            if request.kind in {"image_generation", "image_editing"} and isinstance(result, dict):
                job.usage.output_images = len(result.get("images") or [])
            if request.kind in {"video_generation", "text_to_video", "image_to_video"}:
                job.usage.video_seconds = float(
                    (request.input.get("settings") or {}).get("duration")
                    or request.input.get("duration")
                    or 0
                )
            billing.settle(tenant, job_id, actual)
            if (
                request.constraints.max_cost_usd is not None
                and actual is not None
                and actual > request.constraints.max_cost_usd
            ):
                job.status = "failed"
                job.error = {
                    "code": "COST_LIMIT_EXCEEDED",
                    "message": "Actual task cost exceeded max_cost_usd",
                    "retryable": False,
                }
                job.completed_at = datetime.now(UTC)
                _save(job)
                return
            job.result = result
            job.progress = 1
            job.status = "succeeded"
            job.completed_at = datetime.now(UTC)
            _save(job)
        except asyncio.CancelledError:
            billing.settle(tenant, job_id, 0)
            current = _load(job_id)
            if current is not None:
                if current.status not in _TERMINAL:
                    current.status = "cancelled"
                    current.completed_at = datetime.now(UTC)
                    _save(current)
                # cancel() and cross-worker recovery may have persisted a terminal
                # state before cancelling this coroutine; the finalizer in the
                # finally block owns run accounting and callback delivery.
            raise
        except InferenceError as exc:
            billing.settle(tenant, job_id, 0)
            job.status = "failed"
            job.error = {"code": exc.code, "message": exc.message, "retryable": exc.retryable}
            job.completed_at = datetime.now(UTC)
            _save(job)
        except Exception as exc:
            billing.settle(tenant, job_id, 0)
            logger.exception("task execution failed: %s", job_id)
            job.status = "failed"
            job.error = {"code": "TASK_EXECUTION_FAILED", "message": type(exc).__name__}
            job.completed_at = datetime.now(UTC)
            _save(job)
        finally:
            heartbeat_task.cancel()
            try:
                await heartbeat_task
            except asyncio.CancelledError:
                pass
            terminal_job = _load(job_id) or job
            await self._finalize_terminal_task(job_id, terminal_job, callback_url)

    async def _record_run(self, job: TaskJob) -> None:
        try:
            from inference.runs import arecord_run

            usage = job.usage
            wall = 0.0
            if job.started_at is not None and job.completed_at is not None:
                wall = max(0.0, (job.completed_at - job.started_at).total_seconds())
            await arecord_run(
                {
                    "run_id": job.id,
                    "request_id": job.id,
                    "model": job.model or "batch",
                    "provider": job.provider or "multi",
                    "kind": job.kind,
                    "status": job.status,
                    "tenant": job.metadata.get("tenant") or None,
                    "source": job.metadata.get("source") or "unified-task",
                    "prompt_tokens": usage.input_tokens,
                    "completion_tokens": usage.output_tokens,
                    "total_tokens": usage.input_tokens + usage.output_tokens,
                    "output_images": usage.output_images,
                    "audio_seconds": usage.audio_seconds,
                    "video_seconds": usage.video_seconds,
                    "latency_ms": int(wall * 1000),
                    "wall_seconds": round(wall, 4),
                    "estimated_cost_usd": usage.estimated_cost_usd,
                    "billed_cost_usd": usage.billed_cost_usd,
                    "usage": usage.model_dump(mode="json"),
                }
            )
        except Exception:
            logger.debug("task run accounting failed for %s", job.id, exc_info=True)

    def _provider_for(self, model: str | None) -> str | None:
        registry = getattr(scheduler, "_registry", None)
        route = registry.route(model) if registry is not None and model else None
        return route.provider if route else None

    def _runtime_for(self, model: str | None):
        registry = getattr(scheduler, "_registry", None)
        route = registry.route(model) if registry is not None and model else None
        return registry.provider(route.provider) if registry is not None and route else None

    async def _admit_resources(self, request: TaskRequest, provider: str | None) -> None:
        registry = getattr(scheduler, "_registry", None)
        runtime = registry.provider(provider) if registry is not None and provider else None
        local = runtime is None or runtime.config.type in _LOCAL_PROVIDER_TYPES
        if not local:
            return
        from inference import resources

        deadline = asyncio.get_running_loop().time() + min(
            60.0, request.constraints.max_latency_seconds or 60.0
        )
        while True:
            pressure = False
            try:
                resources.admit_request()
            except InferenceError as exc:
                if exc.code != "RESOURCE_PRESSURE":
                    raise
                pressure = True
            available = resources.memory_available_gb()
            required = request.constraints.max_memory_gib or settings.memory_headroom_gb
            if available >= required:
                import psutil

                cpu = await asyncio.to_thread(psutil.cpu_percent, 0.2)
                limit = request.constraints.max_cpu_percent or 90.0
                if not pressure and cpu <= limit:
                    return
            if asyncio.get_running_loop().time() >= deadline:
                raise InferenceError(
                    "RESOURCE_PRESSURE", "Local resource limits prevented task admission", True, 503
                )
            await asyncio.sleep(2)


async def _chat_adapter(request: TaskRequest, job_id: str, tenant: str | None) -> dict[str, Any]:
    payload = dict(request.input)
    payload["model"] = request.model or settings.default_model
    payload.setdefault("stream", False)
    return await scheduler.chat(
        payload,
        request_id=job_id,
        tenant=tenant,
        source="unified-task",
        allow_fallback=request.constraints.allow_fallback
        and request.constraints.policy not in {"local_only", "hosted_only"},
        **_supported_kwargs(scheduler.chat, record=False),
    )


async def _embedding_adapter(
    request: TaskRequest, job_id: str, tenant: str | None
) -> dict[str, Any]:
    texts = request.input.get("input")
    if isinstance(texts, str):
        texts = [texts]
    if not isinstance(texts, list) or not all(isinstance(item, str) for item in texts):
        raise InferenceError(
            "INVALID_TASK_INPUT", "embedding input must be a string or list of strings", False, 400
        )
    model = request.model or settings.embedding_model
    vectors = await scheduler.embeddings(
        model,
        texts,
        request_id=job_id,
        source="unified-task",
        **_supported_kwargs(scheduler.embeddings, record=False),
    )
    return {
        "object": "list",
        "data": [
            {"object": "embedding", "index": i, "embedding": vector}
            for i, vector in enumerate(vectors)
        ],
        "model": model,
    }


async def _http_adapter(request: TaskRequest, job_id: str, tenant: str | None) -> dict[str, Any]:
    kind = request.kind
    if kind in {"image_generation", "image_editing"}:
        base, path, api_key = (
            settings.sd_server_url,
            ("/sdapi/v1/img2img" if kind == "image_editing" else "/sdapi/v1/txt2img"),
            settings.sd_server_api_key,
        )
        timeout = settings.sd_timeout_seconds
        capability = kind
    elif kind == "audio_speech":
        base, path, api_key = (
            settings.tts_server_url,
            "/v1/audio/speech",
            settings.tts_server_api_key,
        )
        timeout, capability = settings.tts_timeout_seconds, kind  # type: ignore[assignment]
    else:
        raise InferenceError(
            "CAPABILITY_UNSUPPORTED", f"No configured service adapter for {kind}", False, 400
        )
    model = request.model or ("image" if kind.startswith("image") else "speech")
    scheduler.validate_service_capability(model, capability)
    _require_local_service_provider(model, kind)
    async with scheduler.admit_service_task(
        model=model, request_id=job_id, kind=kind, tenant=tenant, source="unified-task"
    ):
        response = await _client().post(
            f"{base}{path}",
            json=request.input,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
            timeout=timeout,
        )
    if response.status_code >= 400:
        raise InferenceError(
            "UPSTREAM_ERROR", f"{kind} provider returned HTTP {response.status_code}", True, 502
        )
    if "json" in response.headers.get("content-type", ""):
        return response.json()
    return {
        "content_type": response.headers.get("content-type", "application/octet-stream"),
        "data_base64": base64.b64encode(response.content).decode("ascii"),
    }


async def _transcription_adapter(
    request: TaskRequest, job_id: str, tenant: str | None
) -> dict[str, Any]:
    encoded = request.input.get("audio_base64")
    if not isinstance(encoded, str):
        raise InferenceError("INVALID_TASK_INPUT", "audio_base64 is required", False, 400)
    try:
        audio = base64.b64decode(encoded, validate=True)
    except ValueError as exc:
        raise InferenceError("INVALID_TASK_INPUT", "audio_base64 is invalid", False, 400) from exc
    model = request.model or "transcription"
    scheduler.validate_service_capability(model, "audio_transcription")
    _require_local_service_provider(model, "audio_transcription")
    async with scheduler.admit_service_task(
        model=model,
        request_id=job_id,
        kind="audio_transcription",
        tenant=tenant,
        source="unified-task",
    ):
        response = await _client().post(
            f"{settings.whisper_server_url}/v1/audio/transcriptions",
            files={"file": ("audio.bin", audio, "application/octet-stream")},
            data={"model": model},
            headers={"Authorization": f"Bearer {settings.whisper_server_api_key}"}
            if settings.whisper_server_api_key
            else {},
            timeout=settings.whisper_timeout_seconds,
        )
    if response.status_code >= 400:
        raise InferenceError(
            "UPSTREAM_ERROR", "transcription provider returned an error", True, 502
        )
    return response.json()


async def _kling_adapter(request: TaskRequest, job_id: str, tenant: str | None) -> dict[str, Any]:
    registry = getattr(scheduler, "_registry", None)
    route = registry.route(request.model or "") if registry is not None else None
    runtime = (
        registry.provider(route.provider) if registry is not None and route is not None else None
    )
    if runtime is None or not hasattr(runtime.backend, "generate"):
        raise InferenceError(
            "PROVIDER_UNAVAILABLE", "Configured video provider has no task adapter", False, 503
        )
    kind, payload = request.kind, dict(request.input)
    if kind == "video_generation":
        kind = (
            "image_to_video"
            if payload.get("contents") or payload.get("image_url")
            else "text_to_video"
        )
    if kind == "text_to_video" and not payload.get("prompt"):
        raise InferenceError("INVALID_TASK_INPUT", "prompt is required", False, 400)
    if (
        kind == "image_to_video"
        and payload.get("contents")
        and getattr(runtime.backend, "name", "") == "kling"
    ):
        # Validate any URLs supplied inside Kling contents to prevent SSRF.
        for item in payload.get("contents") or []:
            if isinstance(item, dict):
                url = item.get("url")
                if isinstance(url, str) and url.startswith(("http://", "https://")):
                    await _validate_remote_media_url_async(url, field="contents.url")

    if kind == "image_to_video" and not payload.get("contents"):
        image_url = await _normalize_image_input_async(payload)
        if not image_url:
            raise InferenceError(
                "INVALID_TASK_INPUT", "image_url, start_image, or contents is required", False, 400
            )
        if getattr(runtime.backend, "name", "") == "kling":
            # Kling expects a URL in contents; raw base64 is wrapped as a data URL.
            if not image_url.startswith(("http://", "https://", "data:")):
                image_url = "data:image/png;base64," + image_url
            payload["contents"] = [{"type": "first_frame", "url": image_url}]
            payload.pop("image_url", None)
            payload.pop("start_image", None)
            payload.pop("image", None)
            if payload.get("prompt"):
                payload["contents"].insert(0, {"type": "prompt", "text": payload.pop("prompt")})
        else:
            # local_video / other backends consume start_image (base64/data URL).
            if image_url.startswith(("http://", "https://")):
                raise InferenceError(
                    "INVALID_TASK_INPUT",
                    "local image_to_video requires base64/data image input (remote URLs are not fetched)",
                    False,
                    400,
                )
            payload["start_image"] = image_url

    def progress(status: str, detail: dict[str, Any]) -> None:
        task_manager.update_progress(job_id, status, detail)

    async def generate():
        return await runtime.backend.generate(
            kind=kind,
            model=route.upstream_model,
            payload=payload,
            timeout_seconds=request.constraints.max_latency_seconds or 1200,
            progress=progress,
        )

    if runtime.semaphore is None:
        return await generate()

    async with runtime.semaphore:
        return await generate()


async def _ocr_adapter(request: TaskRequest, job_id: str, tenant: str | None) -> dict[str, Any]:
    payload = request.input
    image = payload.get("image_url") or payload.get("image") or payload.get("image_base64")
    if not image:
        raise InferenceError(
            "INVALID_TASK_INPUT", "image_url or image_base64 is required", False, 400
        )
    image_url = (
        image if str(image).startswith(("http", "data:")) else f"data:image/png;base64,{image}"
    )
    instruction = str(
        payload.get("instruction") or "Extract all visible text exactly and preserve reading order."
    )
    return await _chat_adapter(
        request.model_copy(
            update={
                "kind": "vision",
                "input": {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": instruction},
                                {"type": "image_url", "image_url": {"url": image_url}},
                            ],
                        }
                    ]
                },
            }
        ),
        job_id,
        tenant,
    )


async def _rerank_adapter(request: TaskRequest, job_id: str, tenant: str | None) -> dict[str, Any]:
    query, documents = request.input.get("query"), request.input.get("documents")
    if (
        not isinstance(query, str)
        or not isinstance(documents, list)
        or not documents
        or len(documents) > 100
    ):
        raise InferenceError(
            "INVALID_TASK_INPUT", "query and 1-100 documents are required", False, 400
        )
    prompt = (
        "Rank documents by relevance. Return JSON with results [{index,score}] sorted descending. Scores are 0..1.\n"
        + json.dumps({"query": query, "documents": documents}, ensure_ascii=False)
    )
    return await _chat_adapter(
        request.model_copy(
            update={
                "kind": "chat",
                "input": {
                    "messages": [{"role": "user", "content": prompt}],
                    "response_format": {"type": "json_object"},
                },
            }
        ),
        job_id,
        tenant,
    )


def _resolve_refs(value: Any, results: dict[str, Any]) -> Any:
    if isinstance(value, dict):
        if set(value) == {"$ref"}:
            ref = str(value["$ref"])
            if ref not in results:
                raise InferenceError(
                    "BATCH_REFERENCE_INVALID", f"Unknown batch reference '{ref}'", False, 400
                )
            return results[ref]
        return {key: _resolve_refs(item, results) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve_refs(item, results) for item in value]
    return value


def _adaptive_batch_parallelism() -> int:
    """Reduce batch fan-out under high CPU or low memory headroom."""
    base = max(1, min(4, settings.max_concurrent_requests))
    try:
        from inference import resources

        status = resources.status()
        cpu_percent = float(str(status.get("cpu_percent", 0.0)))
        available_gb = float(str(status.get("admission_memory_available_gb", float("inf"))))
    except (TypeError, ValueError, OSError):
        return base
    if cpu_percent >= 85.0 or available_gb < settings.memory_headroom_gb * 1.5:
        return 1
    if cpu_percent >= 70.0 or available_gb < settings.memory_headroom_gb * 2.0:
        return max(1, base // 2)
    return base


async def _batch_adapter(request: TaskRequest, job_id: str, tenant: str | None) -> dict[str, Any]:
    steps = request.input.get("steps")
    if not isinstance(steps, list) or not 1 <= len(steps) <= 32:
        raise InferenceError("INVALID_TASK_INPUT", "batch requires 1-32 steps", False, 400)
    by_id = {}
    for step in steps:
        if (
            not isinstance(step, dict)
            or not isinstance(step.get("id"), str)
            or not isinstance(step.get("kind"), str)
        ):
            raise InferenceError("INVALID_TASK_INPUT", "each step requires id and kind", False, 400)
        if step["id"] in by_id or step["kind"] not in _ADAPTERS or step["kind"] == "batch":
            raise InferenceError(
                "INVALID_TASK_INPUT",
                f"duplicate id or unsupported kind in step {step['id']}",
                False,
                400,
            )
        by_id[step["id"]] = step
    results: dict[str, Any] = {}
    total_cost = 0.0
    cost_unknown = False
    pending = set(by_id)
    errors: dict[str, Any] = {}

    def _blocked(step_key: str) -> str | None:
        for dep in by_id[step_key].get("depends_on") or []:
            if dep in errors or dep in blocked:
                return dep
        return None

    blocked: dict[str, str] = {}
    while pending:
        ready = [
            key for key in pending if set(by_id[key].get("depends_on") or []).issubset(results)
        ]
        # fail steps whose dependencies failed/blocked
        for key in list(pending):
            dep = _blocked(key)
            if dep is not None:
                blocked[key] = dep
                errors[key] = {
                    "code": "BATCH_DEPENDENCY_FAILED",
                    "message": f"Dependency '{dep}' did not succeed",
                    "retryable": False,
                }
                pending.remove(key)
        ready = [
            key for key in pending if set(by_id[key].get("depends_on") or []).issubset(results)
        ]
        if not pending:
            break
        if not ready:
            raise InferenceError(
                "BATCH_DEPENDENCY_CYCLE",
                "batch has a dependency cycle or unknown dependency",
                False,
                400,
            )

        async def _run_step(key: str):
            step = by_id[key]
            try:
                child = request.model_copy(
                    update={
                        "kind": step["kind"],
                        "model": step.get("model") or None,
                        "input": _resolve_refs(step.get("input") or {}, results),
                    }
                )
                child = child.model_copy(update={"model": _route_task_model(child)})
                await task_manager._admit_resources(child, task_manager._provider_for(child.model))
                if child.kind in {
                    "image_generation",
                    "image_editing",
                    "video_generation",
                    "text_to_video",
                    "image_to_video",
                    "audio_speech",
                    "audio_transcription",
                }:
                    async with task_manager._shared_admission(f"{job_id}_{key}", request=child):
                        result = await _ADAPTERS[step["kind"]](child, f"{job_id}_{key}", tenant)
                else:
                    result = await _ADAPTERS[step["kind"]](child, f"{job_id}_{key}", tenant)
                from inference.billing import estimate_cost

                cost = estimate_cost(child, child.model, result)
                return key, result, cost, None
            except InferenceError as exc:
                return (
                    key,
                    None,
                    None,
                    {"code": exc.code, "message": exc.message, "retryable": exc.retryable},
                )
            except Exception as exc:
                logger.exception("batch step failed: %s/%s", job_id, key)
                return (
                    key,
                    None,
                    None,
                    {
                        "code": "TASK_EXECUTION_FAILED",
                        "message": type(exc).__name__,
                        "retryable": False,
                    },
                )

        step_limit = _adaptive_batch_parallelism()
        step_semaphore = asyncio.Semaphore(step_limit)

        async def run_step(key: str):
            async with step_semaphore:
                return await _run_step(key)

        completed = await asyncio.gather(*(run_step(key) for key in ready))
        for key, result, cost, err in completed:
            pending.discard(key)
            if err is not None:
                errors[key] = err
                continue
            results[key] = result
            if cost is not None:
                total_cost += cost
            else:
                cost_unknown = True
        done = len(results) + len(errors)
        task_manager.update_progress(job_id, "processing", {"progress": done / len(by_id)})

    payload_out = {
        "steps": results,
        "step_count": len(results),
        "errors": errors,
        "failed_steps": len(errors),
        "usage": {"billed_cost_usd": None if cost_unknown else total_cost},
    }
    if errors and not results:
        raise InferenceError("BATCH_FAILED", "All batch steps failed", False, 502)
    return payload_out


task_manager = TaskManager()
register_task_adapter("chat", _chat_adapter)
register_task_adapter("vision", _chat_adapter)
register_task_adapter("embedding", _embedding_adapter)
register_task_adapter("image_generation", _http_adapter)
register_task_adapter("image_editing", _http_adapter)
register_task_adapter("audio_speech", _http_adapter)
register_task_adapter("audio_transcription", _transcription_adapter)
register_task_adapter("video_generation", _kling_adapter)
register_task_adapter("text_to_video", _kling_adapter)
register_task_adapter("image_to_video", _kling_adapter)
register_task_adapter("ocr", _ocr_adapter)
register_task_adapter("reranking", _rerank_adapter)
register_task_adapter("batch", _batch_adapter)
