from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import struct
import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC
from pathlib import Path

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from jarvis_core import (
    bearer_token,
    keys_equal,
    retry_after_seconds,
    safe_request_id,
)
from jarvis_core import protocol as core_protocol
from jarvis_core.error_envelope import ErrorEnvelope
from starlette.background import BackgroundTask

from inference import frontier
from inference.config import settings
from inference.errors import InferenceError
from inference.llamacpp_runtime import runtime
from inference.metrics import ATTRIBUTED_REQUESTS, render
from inference.model_registry import model_details, registry_status
from inference.models import model_manager
from inference.resources import status as resource_status
from inference.runs import get_run, list_runs
from inference.runs import stats as run_stats
from inference.scheduler import StreamLease, scheduler
from inference.schemas import ChatCompletionRequest, EmbeddingRequest

# Protocol v1 is required by the pinned Core release; these aliases keep the
# historical module-level constant names used across the gateway and tests.
CORRELATION_ID_HEADER = core_protocol.CORRELATION_ID_HEADER
INFERENCE_PROTOCOL_HEADER = core_protocol.INFERENCE_PROTOCOL_HEADER
INFERENCE_PROTOCOL_VERSION = core_protocol.INFERENCE_PROTOCOL_VERSION
REQUEST_ID_HEADER = core_protocol.REQUEST_ID_HEADER
TENANT_ID_HEADER = core_protocol.TENANT_ID_HEADER
ACTOR_ID_HEADER = "X-Jarvis-Actor-ID"
TRACE_PARENT_HEADER = "traceparent"
parse_protocol_header = core_protocol.parse_protocol_header

router = APIRouter()

logger = logging.getLogger("jarvis.api")

# Parameters tolerated by the request schema (extra="allow") but not
# implemented by this gateway. They are rejected with an explicit
# OpenAI-compatible 400 instead of being silently dropped (GW-11).
UNSUPPORTED_CHAT_PARAMS = frozenset(
    {
        "extra",
    }
)  # extra forbidden; frontier params are implemented + forwarded

# Qwen3's bundled chat template emits `<think>\n\n</think>` when reasoning is
# explicitly disabled. That empty wrapper is a template artifact, not model
# output: strip it so clients do not have to parse provider-specific markup.
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


def _ends_with_partial(text: str, token: str) -> bool:
    return any(text.endswith(token[:size]) for size in range(1, len(token)))


class _EmptyThinkFilter:
    """Remove only empty think wrappers, even when split across SSE chunks."""

    def __init__(self) -> None:
        self._buffer = ""
        self._in_think = False

    def feed(self, text: str) -> str:
        if not isinstance(text, str):
            return text
        self._buffer += text
        emitted: list[str] = []
        while self._buffer:
            if not self._in_think:
                index = self._buffer.find(_THINK_OPEN)
                if index < 0:
                    # Keep a possible partial opening tag for the next chunk.
                    safe = len(self._buffer) - (len(_THINK_OPEN) - 1)
                    if safe > 0:
                        emitted.append(self._buffer[:safe])
                        self._buffer = self._buffer[safe:]
                    break
                if index:
                    emitted.append(self._buffer[:index])
                    self._buffer = self._buffer[index:]
                self._in_think = True
            close = self._buffer.find(_THINK_CLOSE, len(_THINK_OPEN))
            if close >= 0:
                inner = self._buffer[len(_THINK_OPEN) : close]
                if not inner.strip():
                    self._buffer = self._buffer[close + len(_THINK_CLOSE) :].lstrip()
                    self._in_think = False
                    continue
                # Non-empty reasoning is real output; preserve it verbatim.
                emitted.append(self._buffer)
                self._buffer = ""
                self._in_think = False
                break
            inner = self._buffer[len(_THINK_OPEN) :]
            if inner.strip() and not _ends_with_partial(inner, _THINK_CLOSE):
                emitted.append(self._buffer)
                self._buffer = ""
                self._in_think = False
                break
            break
        return "".join(emitted)

    def flush(self) -> str:
        value = self._buffer
        self._buffer = ""
        self._in_think = False
        return value


def _strip_empty_think(text: str) -> str:
    filter_ = _EmptyThinkFilter()
    return filter_.feed(text) + filter_.flush()


def _stream_content_chunk(request_id: str, model: str, content: str) -> dict:
    return {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
    }


def _safe_exc_text(exc: BaseException) -> str:
    try:
        from jarvis_core import redact_text

        return redact_text(str(exc))[:500]
    except Exception:
        return exc.__class__.__name__


def _safe_attribution(value: str | None, *, limit: int = 128) -> str | None:
    """Sanitize an attribution header for safe echo and logging.

    Values are caller-controlled, so strip control characters and cap length
    before reflecting them into response headers or log records.
    """
    if not value:
        return None
    # Printable ASCII only: never emit raw latin-1/non-ASCII into response
    # headers or logs; drop control characters; strip; cap length.
    cleaned = "".join(c for c in value if c.isascii() and c.isprintable()).strip()[:limit]
    return cleaned or None


def _attribution(request: Request | None) -> tuple[str | None, str | None]:
    if request is None:
        return None, None
    return (
        _safe_attribution(request.headers.get(TENANT_ID_HEADER)),
        _safe_attribution(request.headers.get(ACTOR_ID_HEADER)),
    )


def _attribution_headers(request: Request | None) -> dict[str, str]:
    """Echo sanitized consumer attribution back to the caller."""
    headers: dict[str, str] = {}
    tenant, actor = _attribution(request)
    if tenant:
        headers[TENANT_ID_HEADER] = tenant
    if actor:
        headers[ACTOR_ID_HEADER] = actor
    return headers


def _record_attribution(request: Request, model: str) -> None:
    """Emit a bounded attribution metric and a redacted access log line."""
    tenant, actor = _attribution(request)
    # Verified per-tenant authentication (if any) takes precedence over a
    # caller-asserted X-Jarvis-Tenant-ID header.
    verified_tenant = _safe_attribution(getattr(request.state, "tenant", None))
    if verified_tenant:
        tenant = verified_tenant
    scope = "tenant" if tenant else "user" if actor else "none"
    # Bounded label: caller-controlled model strings must not create unbounded
    # Prometheus series or inject newlines into logs.
    safe_model = _safe_attribution(str(model)) or "unknown"
    ATTRIBUTED_REQUESTS.labels(model=safe_model, scope=scope).inc()
    logger.info(
        "inference.attribution request_id=%s model=%s scope=%s",
        _request_id(request),
        safe_model,
        scope,
    )


def safe_traceparent(value: str | None) -> str | None:
    """Validate a W3C ``traceparent`` before reflecting it to the caller.

    Caller-controlled headers must not be echoed verbatim. Only the canonical
    55-character form with non-zero ids is accepted; anything else is dropped.
    """
    if not value or len(value) != 55:
        return None
    parts = value.split("-")
    if len(parts) != 4:
        return None
    version, trace_id, span_id, flags = parts
    if version == "ff" or not re.fullmatch(r"[0-9a-fA-F]{2}", version):
        return None
    if not re.fullmatch(r"[0-9a-fA-F]{32}", trace_id) or not int(trace_id, 16):
        return None
    if not re.fullmatch(r"[0-9a-fA-F]{16}", span_id) or not int(span_id, 16):
        return None
    if not re.fullmatch(r"[0-9a-fA-F]{2}", flags):
        return None
    return f"{version.lower()}-{trace_id.lower()}-{span_id.lower()}-{flags.lower()}"


def _traceparent(request: Request | None) -> str | None:
    if request is None:
        return None
    return safe_traceparent(request.headers.get(TRACE_PARENT_HEADER))


def _trace_headers(
    request_id: str,
    correlation_id: str | None = None,
    request: Request | None = None,
) -> dict[str, str]:
    """Response headers that carry trace context back to the caller."""
    headers = {REQUEST_ID_HEADER: request_id}
    if correlation_id:
        headers[CORRELATION_ID_HEADER] = correlation_id
    traceparent = _traceparent(request)
    if traceparent:
        headers[TRACE_PARENT_HEADER] = traceparent
    # Security headers (GW-15): X-Content-Type-Options / X-Frame-Options /
    # Referrer-Policy are added by `SecurityHeadersMiddleware` in main.py;
    # here we add `Cache-Control: no-store`. CSP / HSTS are set at the
    # server/load-balancer level when behind a proxy.
    headers["Cache-Control"] = "no-store"
    return headers


def hash_api_key(key: str) -> str:
    """Return a truncated SHA-256 hash of an API key for logging/storage."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


def _setup_log_file_permissions() -> None:
    """Ensure gateway log files have 0600 permissions (owner-only read/write)."""
    # The gateway's primary log is jarvis_api.log; set permissions if it exists.
    for candidate in ("/tmp/jarvis_api.log", "jarvis_api.log", "/var/log/jarvis/api.log"):
        if os.path.exists(candidate):
            try:
                os.chmod(candidate, 0o600)
            except OSError:
                pass
            break


def _error_headers(
    request_id: str,
    exc: InferenceError | None = None,
    correlation_id: str | None = None,
    request: Request | None = None,
) -> dict[str, str]:
    headers = _trace_headers(request_id, correlation_id, request)
    if exc is not None:
        retry_after = retry_after_seconds(exc.code)
        if retry_after is not None:
            headers["Retry-After"] = str(retry_after)
    return headers


def _error_response(
    exc: InferenceError,
    request_id: str,
    correlation_id: str | None = None,
    request: Request | None = None,
) -> JSONResponse:
    """OpenAI-compatible `{"error": {...}}` envelope (GW-7)."""
    envelope = ErrorEnvelope(
        code=exc.code,
        message=exc.message,
        retryable=exc.retryable,
        request_id=request_id,
    )
    payload = envelope.to_dict()
    if correlation_id:
        payload["error"]["correlation_id"] = correlation_id
    return JSONResponse(
        status_code=exc.status_code,
        content=payload,
        headers={
            **_error_headers(request_id, exc, correlation_id, request),
            **_attribution_headers(request),
        },
    )


def _encode_embedding(vector: list[float], encoding_format: str) -> list[float] | str:
    if encoding_format == "float":
        return vector
    packed = struct.pack(f"<{len(vector)}f", *vector)
    return base64.b64encode(packed).decode("ascii")


def _auth(value: str | None, request: Request | None = None) -> str | None:
    """Authenticate the caller; return the authenticated tenant id, if any.

    Accepts the shared global `INFERENCE_API_KEY` or a per-tenant key from
    `INFERENCE_TENANT_API_KEYS`. Per-tenant authentication makes tenant
    attribution *verified*, not caller-asserted. Returns `None` for the shared
    key / insecure mode (no tenant binding).
    """
    tenant_keys = _tenant_keys()
    if request is not None:
        request.state.tenant = None
        _check_protocol_header(request)
    if not settings.api_key and not tenant_keys:
        if settings.allow_insecure_no_auth:
            return None
        raise HTTPException(503, "Inference API authentication is not configured")
    # Reject non-ASCII tokens before constant-time compare: hmac.compare_digest
    # raises TypeError on non-ASCII strings, which would surface as HTTP 500.
    if value is not None and not value.isascii():
        raise HTTPException(
            401, "Invalid inference API key", headers={"WWW-Authenticate": "Bearer"}
        )
    try:
        shared = bool(settings.api_key) and keys_equal(value, settings.api_key)
    except TypeError:
        shared = False
    if shared:
        if request is not None:
            request.state.tenant = None
        return None
    # per-tenant key match (constant-time over the map)
    for key, tenant in tenant_keys.items():
        try:
            if keys_equal(value, key):
                if request is not None:
                    request.state.tenant = tenant
                _enforce_tenant_quota(request)
                return tenant
        except TypeError:
            continue
    raise HTTPException(401, "Invalid inference API key", headers={"WWW-Authenticate": "Bearer"})


_TENANT_REQUEST_COUNTS: dict[str, int] = {}
_TENANT_REQUEST_WINDOWS: dict[str, list[float]] = {}


def _tenant_quota_period_seconds() -> float:
    try:
        return max(0.0, float(getattr(settings, "tenant_quota_period_seconds", 0.0) or 0.0))
    except (TypeError, ValueError):
        return 0.0


def _retry_after_header(seconds: float) -> str:
    import math

    return str(max(1, int(math.ceil(max(0.0, seconds)))))


def _run_created_at_epoch(run: dict) -> float:
    """Best-effort UTC epoch seconds for a run's `created_at`. 0.0 when unknown."""
    from datetime import datetime

    raw = (
        run.get("created_at")
        or run.get("timestamp")
        or run.get("started_at")
        or run.get("discovered_at")
    )
    if raw is None:
        return 0.0
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        try:
            s = raw.strip()
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            dt = datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            return dt.timestamp()
        except ValueError:
            return 0.0
    return 0.0


def _tenant_token_usage(
    tenant: str, period_seconds: float = 0.0, *, _now: float | None = None
) -> list[tuple[float, int]]:
    """`(created_at_epoch, total_tokens)` for runs in-window, oldest first."""
    import time

    now = time.time() if _now is None else _now
    cutoff = now - period_seconds if period_seconds > 0 else None
    usage: list[tuple[float, int]] = []
    for run in list_runs(limit=1_000_000, tenant=tenant):
        created = _run_created_at_epoch(run)
        if cutoff is not None:
            if created <= 0 or created < cutoff:
                continue
        try:
            total = int(run.get("total_tokens") or 0)
        except (TypeError, ValueError):
            total = 0
        if total <= 0:
            continue
        usage.append((created if created > 0 else now, total))
    usage.sort(key=lambda item: item[0])
    return usage


def _token_quota_retry_after(
    tenant: str, quota: int, period_seconds: float, *, _now: float | None = None
) -> float:
    """Earliest accurate reset moment for a rolling-window token quota rejection."""
    import math
    import time

    if quota <= 0:
        return float(max(1, int(math.ceil(period_seconds or 1))))
    now = time.time() if _now is None else _now
    usage = _tenant_token_usage(tenant, period_seconds, _now=now)
    total = sum(tokens for _created, tokens in usage)
    if total < quota:
        return 1.0
    need_to_expire = total - quota + 1
    expired = 0
    for created, tokens in usage:
        expired += tokens
        if expired >= need_to_expire:
            return max(1.0, float(math.ceil(created + period_seconds - now)))
    if usage:
        return max(1.0, float(math.ceil(usage[0][0] + period_seconds - now)))
    return float(max(1, int(math.ceil(period_seconds or 1))))


def _tenant_request_quota(tenant: str | None) -> int | None:
    if not tenant:
        return None
    from inference.config import _parse_tenant_quotas

    quota = _parse_tenant_quotas(settings.tenant_request_quotas_raw).get(tenant)
    return quota


def _tenant_token_quota(tenant: str | None) -> int | None:
    if not tenant:
        return None
    from inference.config import _parse_tenant_quotas

    return _parse_tenant_quotas(settings.tenant_token_quotas_raw).get(tenant)


def _enforce_tenant_quota_rolling(tenant: str, period_seconds: float) -> None:
    """Rolling per-tenant request + token quota with accurate `Retry-After`."""
    import time

    req_quota = _tenant_request_quota(tenant)
    tok_quota = _tenant_token_quota(tenant)
    shared = _shared_store() if req_quota is not None or tok_quota is not None else None
    now = time.time()

    # Check token capacity BEFORE consuming a request slot; rejected checks
    # don't inflate any counter. Rolling token reset computed from expiries.
    if tok_quota is not None:
        used_tokens = _tenant_used_tokens(tenant, period_seconds)
        if used_tokens >= tok_quota:
            retry_after = _token_quota_retry_after(tenant, tok_quota, period_seconds, _now=now)
            raise HTTPException(
                429,
                f"per-tenant token quota exceeded ({tok_quota})",
                headers={"Retry-After": _retry_after_header(retry_after)},
            )

    if req_quota is not None:
        key = f"tenant_requests_window:{tenant}"
        if shared is not None:
            try:
                allowed, retry_after, _count = shared.check_and_hit(
                    key, now, period_seconds, req_quota
                )
            except Exception:
                # Shared-store failure falls back to in-memory per process; no
                # rejected-request inflation.
                allowed, retry_after = _memory_rolling_request(
                    tenant, period_seconds, req_quota, now
                )
        else:
            allowed, retry_after = _memory_rolling_request(tenant, period_seconds, req_quota, now)
        if not allowed:
            raise HTTPException(
                429,
                f"per-tenant request quota exceeded ({req_quota})",
                headers={"Retry-After": _retry_after_header(retry_after)},
            )


def _memory_rolling_request(
    tenant: str, period_seconds: float, req_quota: int, now: float
) -> tuple[bool, float]:
    """In-process check-then-record; rejected requests are not appended."""
    import math

    cutoff = now - period_seconds
    arr = [t for t in _TENANT_REQUEST_WINDOWS.get(tenant, []) if t >= cutoff]
    if req_quota <= 0:
        _TENANT_REQUEST_WINDOWS[tenant] = arr
        return False, float(max(1, int(math.ceil(period_seconds or 1))))
    if len(arr) >= req_quota:
        retry_after = max(0.0, arr[0] + period_seconds - now)
        _TENANT_REQUEST_WINDOWS[tenant] = arr
        return False, float(math.ceil(retry_after))
    arr.append(now)
    _TENANT_REQUEST_WINDOWS[tenant] = arr
    return True, 0.0


def _enforce_tenant_quota(request: Request | None) -> None:
    """Per-tenant request + total-token quota; 429 when exceeded (GW quota).

    Quota semantic (`tenant_quota_period_seconds`):
    - `0` (default): **lifetime** per-tenant quotas (backward compatible);
    - `>0`: **rolling window** per-tenant request + token quotas, accurate
      `Retry-After`, rejected requests don't inflate. `Retry-After` rounded up
      to integer seconds. Period reset = oldest in-window entries aging out;
      no calendar reset. Env `INFERENCE_TENANT_QUOTA_PERIOD_SECONDS`.
    """
    if request is None:
        return
    tenant = _safe_attribution(getattr(request.state, "tenant", None))
    if not tenant:
        return
    period_seconds = _tenant_quota_period_seconds()
    if period_seconds > 0:
        _enforce_tenant_quota_rolling(tenant, period_seconds)
        return
    shared = (
        _shared_store()
        if _tenant_request_quota(tenant) is not None or _tenant_token_quota(tenant) is not None
        else None
    )
    request_counted = False

    def _request_key() -> str:
        return f"tenant_requests:{tenant}"

    def _revert_request_count() -> None:
        """Rejected requests must not inflate any request quota."""
        if not request_counted:
            return
        if shared is not None:
            try:
                shared.incr(_request_key(), -1)
            except Exception:
                pass
        else:
            current = _TENANT_REQUEST_COUNTS.get(tenant, 0)
            _TENANT_REQUEST_COUNTS[tenant] = max(0, current - 1)

    req_quota = _tenant_request_quota(tenant)
    if req_quota is not None:
        if shared is not None:
            # Cross-process shared counter (multi-worker). `incr` is atomic;
            # revert our contribution when quota checks reject.
            used = shared.incr(_request_key(), 1) - 1
        else:
            used = _TENANT_REQUEST_COUNTS.get(tenant, 0)
        if used >= req_quota:
            if shared is not None:
                try:
                    shared.incr(_request_key(), -1)
                except Exception:
                    pass
            raise HTTPException(
                429,
                f"per-tenant request quota exceeded ({req_quota})",
                headers={"Retry-After": "1"},
            )
        if shared is None:
            _TENANT_REQUEST_COUNTS[tenant] = used + 1
        request_counted = True
    tok_quota = _tenant_token_quota(tenant)
    if tok_quota is not None:
        used_tokens = _tenant_used_tokens(tenant)
        if used_tokens >= tok_quota:
            _revert_request_count()
            raise HTTPException(
                429, f"per-tenant token quota exceeded ({tok_quota})", headers={"Retry-After": "1"}
            )


def _shared_store():
    try:
        from inference.shared_store import get_shared_store

        return get_shared_store()
    except Exception:
        return None


def _tenant_used_tokens(tenant: str, period_seconds: float = 0.0) -> int:
    """Tokens consumed. `period_seconds=0` = lifetime; `>0` = rolling window."""
    if period_seconds and period_seconds > 0:
        return sum(tokens for _created, tokens in _tenant_token_usage(tenant, period_seconds))
    total = 0
    for run in list_runs(limit=1_000_000, tenant=tenant):
        try:
            total += int(run.get("total_tokens") or 0)
        except (TypeError, ValueError):
            continue
    return total


def _require_admin(request: Request | None) -> None:
    """Require the admin credential for privileged routes (RBAC).

    Admin access = shared global `INFERENCE_API_KEY`, a separate
    `INFERENCE_ADMIN_API_KEY`, or insecure mode. Non-admin tenant keys are
    rejected. The admin capability is separate from inference capability.
    """
    if not settings.admin_api_key and not settings.api_key and settings.allow_insecure_no_auth:
        return  # fully insecure mode has no key separation
    # Determine which key authenticated (caller re-presents it).
    # `_auth` has already validated it; check admin match explicitly.
    authorization = None
    if request is not None:
        authorization = request.headers.get("authorization")
    token = _bearer(authorization)
    try:
        if settings.api_key and keys_equal(token, settings.api_key):
            return
    except TypeError:
        pass
    if settings.admin_api_key:
        try:
            if keys_equal(token, settings.admin_api_key):
                return
        except TypeError:
            pass
    raise HTTPException(403, "admin privileges required", headers={"WWW-Authenticate": "Bearer"})


def _tenant_keys() -> dict[str, str]:
    from inference.config import _parse_tenant_keys

    return _parse_tenant_keys(settings.tenant_api_keys_raw)


def _bearer(value: str | None) -> str | None:
    return bearer_token(value)


def _request_id(request: Request) -> str:
    """Echo a client-supplied X-Request-ID only when it is safe (GW-13)."""
    candidate = safe_request_id(
        request.headers.get(REQUEST_ID_HEADER), fallback=f"chatcmpl-{uuid.uuid4().hex}"
    )
    return candidate or f"chatcmpl-{uuid.uuid4().hex}"


def _correlation_id(request: Request) -> str | None:
    return safe_request_id(request.headers.get(CORRELATION_ID_HEADER))


def _check_protocol_header(request: Request) -> None:
    raw = request.headers.get(INFERENCE_PROTOCOL_HEADER)
    if not raw or parse_protocol_header is None:
        return
    try:
        requested = parse_protocol_header(raw, header=INFERENCE_PROTOCOL_HEADER)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if requested is not None and requested != INFERENCE_PROTOCOL_VERSION:
        raise HTTPException(
            status_code=426,
            detail=f"Incompatible inference protocol {requested}; server supports {INFERENCE_PROTOCOL_VERSION}",
        )


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "jarvis-inference"}


@router.get("/ready")
async def ready() -> JSONResponse:
    readiness = await scheduler.readiness()
    if isinstance(readiness, bool):
        readiness = {"ready": readiness}
    providers = scheduler.providers_status()
    if not providers:
        # Legacy single-backend mode (no provider registry): synthesize one
        # honest provider health entry. `health` is a real backend check.
        provider_name = scheduler.backend.name
        try:
            provider_health = bool(await scheduler.backend.health())
        except Exception:
            provider_health = False
        providers = {
            provider_name: {
                "provider": provider_name,
                "health": provider_health,
                "required": True,
                "circuit": scheduler.circuit.status(),
            }
        }
    body = {
        "status": "ready" if readiness["ready"] else "not_ready",
        "backend": "multi-provider" if scheduler.registry is not None else scheduler.backend.name,
        "models": list(settings.models),
        **readiness,
        "providers": providers,
    }
    return JSONResponse(content=body, status_code=200 if readiness["ready"] else 503)


@router.post("/v1/embeddings")
async def embeddings(
    payload: EmbeddingRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> JSONResponse:
    _auth(_bearer(authorization), request)
    request_id = _request_id(request)
    correlation_id = _correlation_id(request)
    model = payload.model or settings.default_embedding_model
    inputs = [payload.input] if isinstance(payload.input, str) else payload.input
    try:
        vectors = await scheduler.embeddings(model, inputs, request_id=request_id)
    except InferenceError as exc:
        return _error_response(exc, request_id, correlation_id, request)
    estimated_tokens = max(1, (sum(len(str(item)) for item in inputs) + 2 * len(inputs)) // 3)
    headers = {
        **_trace_headers(request_id, correlation_id, request),
        **_attribution_headers(request),
    }
    return JSONResponse(
        content={
            "object": "list",
            "data": [
                {
                    "object": "embedding",
                    "embedding": _encode_embedding(vector, payload.encoding_format or "float"),
                    "index": index,
                }
                for index, vector in enumerate(vectors)
            ],
            "model": model,
            "usage": {
                "prompt_tokens": estimated_tokens,
                "total_tokens": estimated_tokens,
                "prompt_tokens_estimated": True,
            },
        },
        headers=headers,
    )


@router.get("/v1/models", response_model=dict)
async def models(
    request: Request, authorization: str | None = Header(default=None)
) -> JSONResponse:
    _auth(_bearer(authorization), request)
    request_id = _request_id(request)
    correlation_id = _correlation_id(request)
    routes = settings.model_routes
    data: list[dict[str, object]] = []
    if routes:
        for model_id, route in routes.items():
            data.append(
                {
                    "id": model_id,
                    "object": "model",
                    "owned_by": "jarvis-inference",
                    "capabilities": list(route.capabilities),
                    "provider": route.provider,
                }
            )
    else:
        for model in settings.models:
            data.append(
                {
                    "id": model,
                    "object": "model",
                    "owned_by": "jarvis-inference",
                    "capabilities": [
                        "chat",
                        "streaming",
                        "structured_output",
                        "tools",
                        "reasoning",
                    ],
                }
            )
    headers = {
        **_trace_headers(request_id, correlation_id, request),
        **_attribution_headers(request),
    }
    return JSONResponse(content={"object": "list", "data": data}, headers=headers)


@router.get("/v1/capabilities", response_model=dict)
async def capabilities(
    request: Request,
    authorization: str | None = Header(default=None),
) -> JSONResponse:
    """Advertise the inference protocol and model capabilities."""
    _auth(_bearer(authorization), request)
    request_id = _request_id(request)
    correlation_id = _correlation_id(request)
    routes = settings.model_routes
    models: list[dict[str, object]] = []
    if routes:
        for model_id, route in routes.items():
            models.append(
                {
                    "id": model_id,
                    "capabilities": list(route.capabilities),
                    "provider": route.provider,
                }
            )
        embeddings_enabled = bool(settings.embedding_models)
    else:
        for model in settings.models:
            models.append(
                {
                    "id": model,
                    "capabilities": [
                        "chat",
                        "streaming",
                        "structured_output",
                        "tools",
                        "reasoning",
                    ],
                }
            )
        embeddings_enabled = scheduler.backend.name == "ollama" or (
            settings.llamacpp_embeddings
            and (not settings.llamacpp_managed or runtime.capabilities()["embeddings"] is True)
        )
        if embeddings_enabled:
            models.append(
                {
                    "id": settings.default_embedding_model,
                    "capabilities": ["embeddings"],
                }
            )
    features = [
        "chat",
        "streaming",
        "model_catalog",
        "request_ids",
        "structured_output",
        "tools",
        "reasoning",
        "tool_choice",
        "json_schema",
        "grammar",
    ]
    if embeddings_enabled:
        features.append("embeddings")
    if routes:
        features.append("provider_routing")
    payload = {
        "protocol": {
            "kind": "inference",
            "current": INFERENCE_PROTOCOL_VERSION,
            "min_client": 1,
            "max_client": 1,
        },
        "service": "jarvis-inference",
        "features": features + ["correlation_id", "protocol_header"],
        "limitations": [
            "frontier params (n/logprobs/logit_bias/presence/frequency) are implemented "
            "and forwarded; honoring depends on the backend build",
            "structured output validation + one self-repair retry is applied "
            "for non-streaming response_format json_object/json_schema",
        ],
        "models": models,
        "providers": sorted(scheduler.providers_status()),
        "limits": {
            "max_concurrent_requests": settings.max_concurrent_requests,
            "max_queue_size": settings.max_queue_size,
            "queue_timeout_seconds": settings.queue_timeout_seconds,
            "chat_timeout_seconds": settings.chat_timeout_seconds,
            "stream_timeout_seconds": settings.stream_timeout_seconds,
            "embedding_timeout_seconds": settings.embedding_timeout_seconds,
        },
    }
    headers = {
        **_trace_headers(request_id, correlation_id, request),
        **_attribution_headers(request),
    }
    return JSONResponse(content=payload, headers=headers)


@router.get("/v1/providers")
async def providers(
    authorization: str | None = Header(default=None),
) -> dict[str, object]:
    """Authenticated provider health, circuit and routing status."""
    _auth(_bearer(authorization))
    return {
        "providers": scheduler.providers_status(),
        "models": {
            model_id: {
                "provider": route.provider,
                "upstream_model": route.upstream_model,
                "capabilities": list(route.capabilities),
                "fallback": list(route.fallback),
            }
            for model_id, route in settings.model_routes.items()
        },
    }


@router.get("/v1/inference/status")
async def inference_status(
    authorization: str | None = Header(default=None),
) -> dict[str, object]:
    _auth(_bearer(authorization))
    return {
        "runtime": scheduler.status(),
        "engine_runtime": runtime.status(),
        "model_registry": registry_status(),
        "resources": resource_status(),
        "providers": scheduler.providers_status(),
    }


@router.get("/v1/runtime/status")
async def runtime_status(authorization: str | None = Header(default=None)) -> dict[str, object]:
    _auth(_bearer(authorization))
    return {
        "runtime": runtime.status(),
        "scheduler": scheduler.status(),
        "providers": scheduler.providers_status(),
    }


@router.get("/v1/runtime/capabilities")
async def runtime_capabilities(
    authorization: str | None = Header(default=None),
) -> dict[str, object]:
    _auth(_bearer(authorization))
    return runtime.capabilities()


@router.get("/v1/model-registry")
async def model_registry_status(
    authorization: str | None = Header(default=None),
) -> dict[str, object]:
    _auth(_bearer(authorization))
    return registry_status()


@router.get("/v1/models/{model_id}")
async def model_metadata(model_id: str, authorization: str | None = Header(default=None)) -> object:
    _auth(_bearer(authorization))
    details = model_details(model_id)
    if details is None:
        return JSONResponse(
            status_code=404,
            content={"error": {"code": "UNKNOWN_MODEL", "message": f"Unknown model '{model_id}'"}},
        )
    return details


@router.get("/v1/models/{model_id}/status")
async def model_runtime_status(
    model_id: str, authorization: str | None = Header(default=None)
) -> object:
    _auth(_bearer(authorization))
    details = model_details(model_id)
    if details is None:
        return JSONResponse(status_code=404, content={"error": {"code": "UNKNOWN_MODEL"}})
    return {
        key: details[key]
        for key in ("id", "registered", "available", "loaded", "accepting_requests", "enabled")
    }


async def _model_lifecycle(model_id: str, load: bool, request: Request | None = None) -> object:
    _require_admin(request)  # model lifecycle is an admin operation
    details = model_details(model_id)
    if details is None or not details["registered"]:
        return JSONResponse(
            status_code=404,
            content={
                "error": {
                    "code": "UNKNOWN_MODEL",
                    "message": f"Model '{model_id}' is not registered",
                }
            },
        )
    if not settings.llamacpp_managed:
        return JSONResponse(
            status_code=409,
            content={
                "error": {
                    "code": "LIFECYCLE_UNSUPPORTED",
                    "message": "Model lifecycle control requires managed llama.cpp mode",
                }
            },
        )
    configured_ids = set(settings.llamacpp_model_map)
    default_id = settings.llamacpp_alias or Path(settings.llamacpp_model).expanduser().stem
    default_id = re.sub(r"-\d{5}-of-\d{5}$", "", default_id)
    if model_id != default_id and model_id not in configured_ids:
        return JSONResponse(
            status_code=409,
            content={
                "error": {
                    "code": "MODEL_PROFILE_UNAVAILABLE",
                    "message": "This model has no configured managed runtime profile",
                }
            },
        )
    if not scheduler.begin_runtime_maintenance():
        return JSONResponse(
            status_code=409,
            content={
                "error": {
                    "code": "MODEL_BUSY",
                    "message": "Wait for active and queued requests to finish before changing runtime state",
                }
            },
        )
    if load:
        # Pre-flight the target profile before unloading the working model: a
        # missing or unreadable GGUF must not cause avoidable downtime.
        target = settings.llamacpp_model_map.get(model_id)
        if target is None and model_id == default_id:
            target = settings.llamacpp_model
        target_path = Path(target).expanduser() if target else None
        if target_path is None or not target_path.is_file():
            scheduler.end_runtime_maintenance()
            return JSONResponse(
                status_code=409,
                content={
                    "error": {
                        "code": "MODEL_FILE_MISSING",
                        "message": (
                            f"The configured GGUF for '{model_id}' is missing or not a file; "
                            "the current model was left loaded"
                        ),
                    }
                },
            )
    try:
        if load:
            current_id = runtime.active_model_id
            if runtime.process and runtime.process.returncode is None and current_id != model_id:
                await runtime.stop()
                if current_id:
                    model_manager.record_unloaded(current_id)
            await runtime.start(model_id)
            await model_manager.refresh(scheduler.backend, force=True)
            return {"id": model_id, "loaded": True, "runtime": runtime.status()}
        if runtime.active_model_id != model_id:
            return JSONResponse(
                status_code=409,
                content={
                    "error": {
                        "code": "MODEL_NOT_LOADED",
                        "message": "The requested model is not the active runtime model",
                    }
                },
            )
        await runtime.stop()
        model_manager.record_unloaded(model_id)
        return {"id": model_id, "loaded": False, "runtime": runtime.status()}
    except (RuntimeError, OSError) as exc:
        return JSONResponse(
            status_code=503,
            content={"error": {"code": "RUNTIME_LIFECYCLE_FAILED", "message": _safe_exc_text(exc)}},
        )
    finally:
        scheduler.end_runtime_maintenance()


@router.post("/v1/models/{model_id}/load")
async def load_model(
    model_id: str, request: Request, authorization: str | None = Header(default=None)
) -> object:
    _auth(_bearer(authorization))
    return await _model_lifecycle(model_id, load=True, request=request)


@router.post("/v1/models/{model_id}/unload")
async def unload_model(
    model_id: str, request: Request, authorization: str | None = Header(default=None)
) -> object:
    _auth(_bearer(authorization))
    return await _model_lifecycle(model_id, load=False, request=request)


@router.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics(
    authorization: str | None = Header(default=None),
) -> PlainTextResponse:
    _auth(_bearer(authorization))
    return PlainTextResponse(render().decode())


@router.get("/runs")
async def runs(
    limit: int = 100,
    model: str | None = None,
    tenant: str | None = None,
    authorization: str | None = Header(default=None),
) -> object:
    _auth(_bearer(authorization))
    return {"items": list_runs(limit=limit, model=model, tenant=tenant)}


@router.get("/runs/{run_id}")
async def run_detail(run_id: str, authorization: str | None = Header(default=None)) -> object:
    _auth(_bearer(authorization))
    run = get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    return run


@router.get("/stats")
async def stats(authorization: str | None = Header(default=None)) -> object:
    _auth(_bearer(authorization))
    return run_stats()


_THINK_BLOCK_RE = re.compile(r"(?is)<think\b[^>]*>.*?</think\s*>")
_FENCE_OPEN_RE = re.compile(r"^```(?:json)?\s*")
_FENCE_CLOSE_RE = re.compile(r"\s*```\s*$")


def _strip_think_blocks(text: str) -> str:
    return _THINK_BLOCK_RE.sub("", text).strip()


def _unfence_json(text: str) -> str:
    if text.startswith("```"):
        text = _FENCE_OPEN_RE.sub("", text)
        text = _FENCE_CLOSE_RE.sub("", text)
    return text.strip()


def _sanitize_structured_output(body: dict[str, object], result: dict[str, object]) -> None:
    """Remove reasoning markup / markdown fences from structured-output content."""
    if not _has_structured_output(body):
        return
    choices_obj = result.get("choices") or []
    choices = choices_obj if isinstance(choices_obj, list) else []
    for choice in choices:
        message = choice.get("message") if isinstance(choice, dict) else None
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            content_raw = message.get("content")
            content = _strip_think_blocks(content_raw if isinstance(content_raw, str) else "")
            message["content"] = _unfence_json(content)


def _apply_think_strip(result: dict[str, object]) -> None:
    choices_obj = result.get("choices") or []
    choices = choices_obj if isinstance(choices_obj, list) else []
    for choice in choices:
        message = choice.get("message") if isinstance(choice, dict) else None
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            content = message.get("content")
            message["content"] = _strip_empty_think(content if isinstance(content, str) else "")


def _accepts_kwarg(fn: object, name: str) -> bool:
    """True when `fn` can accept keyword arg `name` (incl. **kwargs); never raises."""
    try:
        import inspect

        params = inspect.signature(fn).parameters  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    if name in params:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


async def _chat_frontier(
    body: dict[str, object], *, request_id: str, tenant: str | None = None, actor: str | None = None
) -> dict[str, object]:
    """Scheduler chat + frontier structured-output/tool-call validation + one repair retry."""
    chat_fn = scheduler.chat
    kwargs: dict[str, object] = {"request_id": request_id}
    if _accepts_kwarg(chat_fn, "tenant"):
        kwargs["tenant"] = tenant
    if _accepts_kwarg(chat_fn, "actor"):
        kwargs["actor"] = actor
    # Never `except TypeError` + replay: a TypeError raised *inside* inference
    # must not trigger a second full generation. Signature-compatible
    # schedulers/stubs get tenant/actor only when they accept them.
    result = await chat_fn(body, **kwargs)  # type: ignore[arg-type]
    _apply_think_strip(result)
    _sanitize_structured_output(body, result)
    problems = _frontier_output_problems(body, result)
    if not problems:
        return result
    # Single self-repair retry for structured output (non-streaming only).
    repair_body = dict(body)
    msgs_obj = repair_body.get("messages") or []
    msgs = list(msgs_obj) if isinstance(msgs_obj, (list, tuple)) else []
    instruction = None
    if _has_structured_output(body):
        instruction = frontier.structured_output_repair_instruction(body, problems)  # type: ignore[arg-type]
    elif any(p.startswith("tool_calls") or p.startswith("tool_choice") for p in problems):
        instruction = (
            "Your previous response did not satisfy the tool-calling requirements. "
            + "; ".join(problems[:8])
            + ". If calling a tool, emit valid tool_calls with JSON arguments matching "
            "the function schema; honor tool_choice."
        )
    if instruction:
        msgs.append({"role": "user", "content": instruction})
        repair_body["messages"] = msgs
        repair_body["request_id"] = request_id
        try:
            retried = await scheduler.chat(repair_body, request_id=f"{request_id}-repair")  # type: ignore[arg-type]
            _apply_think_strip(retried)
            _sanitize_structured_output(body, retried)
            # Re-validate the self-repair; only return it if it's actually clean.
            retried_problems = _frontier_output_problems(body, retried)
            return (
                retried if not retried_problems or len(retried_problems) < len(problems) else result
            )
        except InferenceError:
            return result
    return result


def _has_structured_output(body: dict[str, object]) -> bool:
    rf = body.get("response_format")
    return isinstance(rf, dict) and rf.get("type") in {"json_object", "json_schema"}


def _frontier_output_problems(body: dict[str, object], result: dict[str, object]) -> list[str]:
    problems: list[str] = []
    choices = result.get("choices") or []
    if not isinstance(choices, list):
        return problems
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message") or {}
        if not isinstance(message, dict):
            continue
        if _has_structured_output(body):
            content = message.get("content")
            if isinstance(content, str):
                content = _unfence_json(_strip_think_blocks(content))
            try:
                problems += frontier.validate_structured_output(body, content)  # type: ignore[arg-type]
            except (ValueError, TypeError, InferenceError) as exc:
                problems.append(f"structured output invalid: {exc}")
        tool_choice = body.get("tool_choice")
        forced_function = (
            isinstance(tool_choice, dict) and (tool_choice.get("type") or "").lower() == "function"
        )
        # `tool_choice=none` forbids any tool call being emitted.
        if tool_choice == "none" and message.get("tool_calls"):
            problems.append("tool_choice=none but a tool call was emitted")
        if message.get("tool_calls") or tool_choice == "required" or forced_function:
            try:
                problems += frontier.validate_tool_calls(message, body.get("tools"))
            except (ValueError, TypeError, InferenceError) as exc:
                problems.append(f"tool calls invalid: {exc}")
        if frontier.tool_choice_required_unmet(body, message):  # type: ignore[arg-type]
            problems.append("tool_choice requires a tool call but none was emitted")
    return problems


@router.post("/v1/chat/completions")
async def chat(
    payload: ChatCompletionRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> object:
    _auth(_bearer(authorization), request)
    request_id = _request_id(request)
    correlation_id = _correlation_id(request)
    trace_headers = {
        **_trace_headers(request_id, correlation_id, request),
        **_attribution_headers(request),
    }
    body = payload.model_dump(exclude_none=True)
    body["model"] = body.get("model") or settings.default_model
    # `developer` is an OpenAI alias for `system`; normalize to `system` so
    # backends whose chat template only knows `system` accept it.
    for _msg in body.get("messages") or []:
        if isinstance(_msg, dict) and _msg.get("role") == "developer":
            _msg["role"] = "system"
    # num_ctx is configured at process launch; silently clamp out-of-range values
    # rather than forwarding them to the backend (which would reject mid-generation).
    if body.get("num_ctx") is not None and body["num_ctx"] <= 0:
        body.pop("num_ctx", None)
    # n is capped at 16 per OpenAI compatibility; clamp larger values.
    if body.get("n") is not None:
        requested_n = body["n"]
        if isinstance(requested_n, bool):
            body.pop("n", None)
        elif isinstance(requested_n, int) and requested_n > 16:
            body["n"] = 16
    # logit_bias must be a dict of token_id -> bias; clamp out-of-range values.
    if body.get("logit_bias") is not None:
        if not isinstance(body["logit_bias"], dict):
            body.pop("logit_bias", None)
        else:
            clamped = {}
            for k, v in body["logit_bias"].items():
                try:
                    v = max(-100, min(100, float(v)))
                    clamped[k] = v
                except (ValueError, TypeError):
                    pass
            if clamped:
                body["logit_bias"] = clamped
            else:
                body.pop("logit_bias", None)
    try:
        model_manager.validate_chat(str(body["model"]))
    except InferenceError as exc:
        return _error_response(exc, request_id, correlation_id, request)
    # Record attribution only after the request is known-valid, and with a
    # bounded/sanitized model label (no unbounded Prometheus cardinality).
    _record_attribution(request, str(body["model"]))
    # Honest rejection for tolerated-but-unimplemented parameters (GW-11):
    # silently dropping them makes clients believe their settings took effect.
    unsupported = sorted(set(body).intersection(UNSUPPORTED_CHAT_PARAMS))
    if unsupported:
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "code": "UNSUPPORTED_PARAMETER",
                    "message": (
                        "parameters not supported by this gateway: " + ", ".join(unsupported)
                    ),
                    "retryable": False,
                    "request_id": request_id,
                }
            },
            headers={
                **_error_headers(request_id, correlation_id=correlation_id, request=request),
                **_attribution_headers(request),
            },
        )
    # Frontier structured outputs: normalize + validate response_format.
    try:
        normalized_rf = frontier.normalize_response_format(body.get("response_format"))
    except InferenceError as exc:
        return _error_response(exc, request_id, correlation_id, request)
    if normalized_rf is not None:
        body["response_format"] = normalized_rf
    else:
        body.pop("response_format", None)
    # `grammar` (GBNF) passthrough for llama.cpp; cannot combine with json_schema.
    if body.get("grammar") and normalized_rf and normalized_rf.get("type") == "json_schema":
        return _error_response(
            InferenceError(
                "UNSUPPORTED_PARAMETER",
                "grammar cannot be combined with response_format json_schema",
                False,
                400,
            ),
            request_id,
            correlation_id,
            request,
        )
    # Frontier tool_choice: none/auto/required/forced-function + narrowing.
    try:
        eff_tools, eff_choice, _forced = frontier.normalize_tool_choice(
            body.get("tool_choice"), body.get("tools")
        )
    except InferenceError as exc:
        return _error_response(exc, request_id, correlation_id, request)
    if eff_tools:
        body["tools"] = eff_tools
    else:
        body.pop("tools", None)
    if eff_choice is not None and eff_tools:
        body["tool_choice"] = eff_choice
    else:
        body.pop("tool_choice", None)
    # Reasoning controls.
    try:
        body = frontier.normalize_reasoning(body)
    except InferenceError as exc:
        return _error_response(exc, request_id, correlation_id, request)
    if payload.stream:
        try:
            lease = await scheduler.prepare_stream(body, request_id=request_id)
        except InferenceError as exc:
            return _error_response(exc, request_id, correlation_id, request)
        return StreamingResponse(
            _stream(body, request_id, lease),
            media_type="text/event-stream",
            headers={
                **trace_headers,
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
            background=BackgroundTask(scheduler.release_stream, lease),
        )
    try:
        result = await _chat_frontier(
            body,
            request_id=request_id,
            tenant=_safe_attribution(getattr(request.state, "tenant", None))
            or _attribution(request)[0],
            actor=_attribution(request)[1],
        )
    except InferenceError as exc:
        return _error_response(exc, request_id, correlation_id, request)
    result.pop("_inference", None)
    choices_obj = result.get("choices") or []
    choices = choices_obj if isinstance(choices_obj, list) else []
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            content = message.get("content")
            message["content"] = _strip_empty_think(content if isinstance(content, str) else "")
    result.setdefault("id", request_id)
    result.setdefault("created", int(time.time()))
    result.setdefault("object", "chat.completion")
    result.setdefault("choices", [])
    result.setdefault("usage", {})
    return JSONResponse(content=result, headers=trace_headers)


async def _stream_structured_buffered(
    body: dict[str, object], request_id: str, lease: StreamLease
) -> AsyncIterator[str]:
    """Buffered streaming for structured output.

    Inherent limitation of SSE streaming: once invalid partial chunks are
    emitted they cannot be retracted. For structured-output requests we buffer
    content, validate + one self-repair at the end, and only then emit a single
    validated content chunk + [DONE]. Non-content streaming is preserved for
    non-structured requests (`_stream`). This sacrifices token-by-token
    streaming for structured output in exchange for never sending invalid
    structured output to the client.
    """
    model = str(body["model"])
    backend = lease.backend or scheduler.backend
    protocol = lease.protocol or ("ollama" if backend.name == "ollama" else "openai")
    think_filter = _EmptyThinkFilter()
    stream_options = body.get("stream_options")
    include_usage = bool(isinstance(stream_options, dict) and stream_options.get("include_usage"))
    content_parts: list[str] = []
    tool_calls: list[object] = []
    finish_reason: str | None = None
    usage: dict[str, object] | None = None
    try:
        stream = await scheduler.stream(body, request_id=request_id, lease=lease)
        async for line in stream:
            if protocol == "ollama":
                data = getattr(line, "event", None)
                if not isinstance(data, dict):
                    try:
                        sse_decoder = getattr(backend, "sse_data", None)
                        if not callable(sse_decoder):
                            continue
                        data = sse_decoder(line)
                    except (json.JSONDecodeError, TypeError, ValueError):
                        continue
                message = data.get("message") or {}
                if isinstance(message, dict):
                    c = message.get("content")
                    if isinstance(c, str):
                        filtered = think_filter.feed(c)
                        if filtered:
                            content_parts.append(filtered)
                    if message.get("tool_calls"):
                        tool_calls = message["tool_calls"]
                if data.get("done"):
                    finish_reason = "tool_calls" if tool_calls else data.get("done_reason", "stop")
                    if data.get("eval_count") is not None:
                        usage = {
                            "prompt_tokens": int(data.get("prompt_eval_count") or 0),
                            "completion_tokens": int(data.get("eval_count") or 0),
                            "total_tokens": int(data.get("prompt_eval_count") or 0)
                            + int(data.get("eval_count") or 0),
                        }
            else:
                stripped = line.strip()
                if stripped == "[DONE]":
                    # `continue` (not break) so the scheduler `_stream_prepared`
                    # generator finishes and records `route.circuit.success()`.
                    continue
                event = getattr(line, "event", None)
                if not isinstance(event, dict):
                    try:
                        event = json.loads(stripped)
                    except (TypeError, ValueError):
                        event = None
                if isinstance(event, dict):
                    for choice in event.get("choices") or []:
                        if not isinstance(choice, dict):
                            continue
                        delta = choice.get("delta")
                        if isinstance(delta, dict):
                            c = delta.get("content")
                            if isinstance(c, str):
                                filtered = think_filter.feed(c)
                                if filtered:
                                    content_parts.append(filtered)
                            if delta.get("tool_calls"):
                                tool_calls = delta["tool_calls"]
                        fr = choice.get("finish_reason")
                        if fr:
                            finish_reason = fr
                    eu = event.get("usage")
                    if isinstance(eu, dict) and eu:
                        usage = eu
    except InferenceError as exc:
        error_event = {
            "error": {
                "code": exc.code,
                "message": exc.message,
                "retryable": exc.retryable,
                "request_id": request_id,
            }
        }
        yield f"data: {json.dumps(error_event)}\n\n"
        yield "data: [DONE]\n\n"
        return
    # flush think filter tail
    tail = think_filter.flush()
    if tail:
        content_parts.append(tail)
    full_content = "".join(content_parts)
    # Build a synthetic non-streaming result for validation/repair.
    result_message: dict[str, object] = {"role": "assistant", "content": full_content}
    if tool_calls:
        result_message["tool_calls"] = tool_calls
    result: dict[str, object] = {
        "id": request_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {"index": 0, "message": result_message, "finish_reason": finish_reason or "stop"}
        ],
    }
    if usage is not None:
        result["usage"] = usage
    _apply_think_strip(result)  # type: ignore[arg-type]
    _sanitize_structured_output(body, result)  # type: ignore[arg-type]
    problems = _frontier_output_problems(body, result)  # type: ignore[arg-type]
    out_content = full_content
    out_tool_calls = tool_calls
    out_finish = finish_reason or "stop"
    if problems and not include_usage:
        # Single self-retry for structured output (buffered streaming).
        repair_body = dict(body)
        msgs_obj = repair_body.get("messages") or []
        msgs = list(msgs_obj) if isinstance(msgs_obj, (list, tuple)) else []
        instruction = frontier.structured_output_repair_instruction(body, problems)  # type: ignore[arg-type]
        if instruction:
            msgs.append({"role": "user", "content": instruction})
            repair_body["messages"] = msgs
            repair_body["request_id"] = request_id
            try:
                retried = await scheduler.chat(repair_body, request_id=f"{request_id}-repair")  # type: ignore[arg-type]
                _apply_think_strip(retried)
                _sanitize_structured_output(body, retried)
                retried_problems = _frontier_output_problems(body, retried)  # type: ignore[arg-type]
                if not retried_problems or len(retried_problems) < len(problems):
                    rchoices = retried.get("choices") or []  # type: ignore[union-attr]
                    if rchoices and isinstance(rchoices[0], dict):
                        rmsg = rchoices[0].get("message") or {}
                        if isinstance(rmsg, dict):
                            rc = rmsg.get("content")
                            if isinstance(rc, str):
                                out_content = rc
                            if rmsg.get("tool_calls"):
                                out_tool_calls = rmsg["tool_calls"]
                        if rchoices[0].get("finish_reason"):
                            out_finish = rchoices[0]["finish_reason"]
                    ru = retried.get("usage")
                    if isinstance(ru, dict) and ru:
                        usage = ru
            except InferenceError:
                pass
    # Emit: role chunk, content chunk(s), finish chunk, optional usage, [DONE].
    yield f"data: {json.dumps({'id': request_id, 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': model, 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]})}\n\n"
    if out_content:
        yield f"data: {json.dumps(_stream_content_chunk(request_id, model, out_content))}\n\n"
    if out_tool_calls:
        yield f"data: {json.dumps({'id': request_id, 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': model, 'choices': [{'index': 0, 'delta': {'tool_calls': out_tool_calls}, 'finish_reason': None}]})}\n\n"
    yield f"data: {json.dumps({'id': request_id, 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': out_finish}]})}\n\n"
    if usage is not None and include_usage:
        yield f"data: {json.dumps({'id': request_id, 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': model, 'choices': [], 'usage': usage})}\n\n"
    elif usage is not None and not include_usage:
        pass
    yield "data: [DONE]\n\n"


async def _stream(
    body: dict[str, object], request_id: str, lease: StreamLease
) -> AsyncIterator[str]:
    # Structured output: use buffered streaming so invalid chunks are never
    # sent; validate + one self-repair before emitting. See `_stream_structured_buffered`.
    if _has_structured_output(body):
        async for _s in _stream_structured_buffered(body, request_id, lease):
            yield _s
        return
    model = str(body["model"])
    backend = lease.backend or scheduler.backend
    protocol = lease.protocol or ("ollama" if backend.name == "ollama" else "openai")
    think_filter = _EmptyThinkFilter()
    # OpenAI streaming semantics (GW-4a): when the client asks for usage via
    # stream_options.include_usage, the usage object ships in a final
    # usage-only chunk with empty choices — not inside the content chunk.
    stream_options = body.get("stream_options")
    include_usage = bool(isinstance(stream_options, dict) and stream_options.get("include_usage"))
    # Structured output tracking for streaming repair
    structured_requested = _has_structured_output(body)
    accumulated_content: list[str] = []
    repair_initiated = False
    _done_seen = False
    # _EmptyThinkFilter holds back a possible partial `<think>` tag; its
    # trailing buffered text must be emitted BEFORE the terminal
    # finish_reason chunk (OpenAI ordering), not after it. Track that we
    # flushed so `[DONE]` does not re-emit it.
    _flushed_before_finish = False
    try:
        stream = await scheduler.stream(body, request_id=request_id, lease=lease)
        async for line in stream:
            if protocol == "ollama":
                # The scheduler already decoded this line for metering. Reuse
                # that event instead of parsing every token twice.
                data = getattr(line, "event", None)
                if not isinstance(data, dict):
                    try:
                        sse_decoder = getattr(backend, "sse_data", None)
                        if not callable(sse_decoder):
                            continue
                        data = sse_decoder(line)
                    except (json.JSONDecodeError, TypeError, ValueError) as exc:
                        # A malformed backend line must not abort an otherwise
                        # healthy stream; skip it and keep reading (GW-4a).
                        logger.warning(
                            "skipping malformed backend SSE line (request %s): %s",
                            request_id,
                            exc,
                        )
                        continue
                message = data.get("message") or {}
                delta: dict[str, object] = {"content": message.get("content", "")}
                if message.get("role"):
                    delta["role"] = message["role"]
                if message.get("thinking"):
                    delta["reasoning_content"] = message["thinking"]
                _acc_content = delta.get("content")
                accumulated_content.append(_acc_content if isinstance(_acc_content, str) else "")
                if message.get("tool_calls"):
                    # Ollama streams complete tool_calls objects; OpenAI-SDK
                    # stream parsers expect indexed deltas (GW-8).
                    delta["tool_calls"] = [
                        {
                            "index": position,
                            "id": f"{request_id}-call-{position}",
                            "type": "function",
                            "function": {
                                "name": str((call.get("function") or {}).get("name") or ""),
                                "arguments": (
                                    json.dumps(
                                        (call.get("function") or {}).get("arguments", {}),
                                        ensure_ascii=False,
                                    )
                                    if not isinstance(
                                        (call.get("function") or {}).get("arguments"),
                                        str,
                                    )
                                    else (call["function"]["arguments"] or "")
                                ),
                            },
                        }
                        for position, call in enumerate(message["tool_calls"])
                        if isinstance(call, dict)
                    ]
                finish_reason: str | None = None
                usage = None
                if data.get("done"):
                    # Map Ollama's done_reason exactly like the non-streaming
                    # response path, so tool calls finish as tool_calls.
                    finish_reason = (
                        "tool_calls"
                        if message.get("tool_calls")
                        else data.get("done_reason", "stop")
                    )
                    if data.get("eval_count") is not None:
                        usage = {
                            "prompt_tokens": int(data.get("prompt_eval_count") or 0),
                            "completion_tokens": int(data.get("eval_count") or 0),
                            "total_tokens": int(data.get("prompt_eval_count") or 0)
                            + int(data.get("eval_count") or 0),
                        }
                chunk = {
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta,
                            "finish_reason": finish_reason,
                        }
                    ],
                }
                if usage is not None and not include_usage:
                    chunk["usage"] = usage
                yield f"data: {json.dumps(chunk)}\n\n"
                if usage is not None and include_usage:
                    usage_chunk = {
                        "id": request_id,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": model,
                        "choices": [],
                        "usage": usage,
                    }
                    yield f"data: {json.dumps(usage_chunk)}\n\n"
            else:
                # OpenAI-format providers stream chunks, including their own
                # terminal `data: [DONE]` sentinel; only append the gateway
                # sentinel when the backend did not send one (GW-21).
                stripped = line.strip()
                if stripped == "[DONE]":
                    _done_seen = True
                    # Safety net: if no finish_reason chunk preceded [DONE],
                    # flush any buffered tail BEFORE the terminal sentinel so
                    # content is never emitted after the stream closes.
                    if not _flushed_before_finish:
                        tail = think_filter.flush()
                        if tail:
                            chunk = _stream_content_chunk(request_id, model, tail)
                            yield f"data: {json.dumps(chunk)}\n\n"
                        _flushed_before_finish = True
                    yield f"data: {line}\n\n"
                    continue
                event_raw = getattr(line, "event", None)
                if not isinstance(event_raw, dict):
                    try:
                        event_raw = json.loads(stripped)
                    except (TypeError, ValueError):
                        event_raw = None
                if isinstance(event_raw, dict):
                    event = dict(event_raw)
                    changed = False
                    choices_obj = event.get("choices") or []
                    choices = choices_obj if isinstance(choices_obj, list) else []
                    for choice in choices:
                        if not isinstance(choice, dict):
                            continue
                        delta_value = choice.get("delta")
                        if isinstance(delta_value, dict):
                            original_content = delta_value.get("content")
                            if isinstance(original_content, str):
                                filtered = think_filter.feed(original_content)
                                if filtered != original_content:
                                    delta_out = dict(delta_value)
                                    delta_out["content"] = filtered
                                    choice["delta"] = delta_out
                                    changed = True
                    # Accumulate content for structured output validation
                    if structured_requested:
                        for choice in choices:
                            if isinstance(choice, dict):
                                delta_value = choice.get("delta")
                                if isinstance(delta_value, dict):
                                    original_content = delta_value.get("content")
                                    if isinstance(original_content, str):
                                        accumulated_content.append(original_content)
                    if event.get("model") not in {None, model}:
                        # Never leak an upstream provider alias back to clients.
                        event["model"] = model
                        changed = True
                    # Normalize chunk id to the gateway request id so every
                    # chunk in a stream shares one id (never leak upstream ids).
                    if event.get("id") != request_id:
                        event["id"] = request_id
                        changed = True
                    if changed:
                        line = json.dumps(event)
                        stripped = line
                has_finish = isinstance(event, dict) and any(
                    isinstance(choice, dict) and choice.get("finish_reason") is not None
                    for choice in (event.get("choices") or [])
                )
                if not include_usage and '"usage"' in stripped:
                    # The backend is always asked for a usage chunk so the
                    # gateway can meter tokens. Clients that did not set
                    # stream_options.include_usage must not receive the
                    # usage-only chunk (OpenAI contract).
                    if isinstance(event, dict) and event.get("usage") and not event.get("choices"):
                        continue
                if has_finish and not _flushed_before_finish:
                    # Emit any buffered filter tail BEFORE finish_reason so
                    # content is never ordered after the terminal chunk.
                    tail = think_filter.flush()
                    if tail:
                        chunk = _stream_content_chunk(request_id, model, tail)
                        yield f"data: {json.dumps(chunk)}\n\n"
                    _flushed_before_finish = True
                yield f"data: {line}\n\n"
    except InferenceError as exc:
        # Once SSE headers are committed, communicate backend failures as an
        # OpenAI-compatible error event rather than abruptly truncating the stream.
        error_event = {
            "error": {
                "code": exc.code,
                "message": exc.message,
                "retryable": exc.retryable,
                "request_id": request_id,
            }
        }
        yield f"data: {json.dumps(error_event)}\n\n"
        yield "data: [DONE]\n\n"
        return
    # --- Structured output repair on SSE (streaming) ---
    if structured_requested and not repair_initiated:
        # Only attempt repair when structured output was requested.
        problems = _frontier_output_problems(
            body,
            {"choices": [{"message": {"content": "".join(accumulated_content)}}]},
        )
        if problems and not include_usage:
            # Single self-retry for structured output (streaming).
            repair_body = dict(body)
            msgs_obj = repair_body.get("messages") or []
            msgs = list(msgs_obj) if isinstance(msgs_obj, (list, tuple)) else []
            instruction = frontier.structured_output_repair_instruction(body, problems)  # type: ignore[arg-type]
            if instruction:
                msgs.append({"role": "user", "content": instruction})
                repair_body["messages"] = msgs
                repair_body["request_id"] = request_id
                try:
                    retried = await scheduler.chat(repair_body, request_id=f"{request_id}-repair")  # type: ignore[arg-type]
                    _apply_think_strip(retried)
                    _sanitize_structured_output(body, retried)
                    retried_problems = _frontier_output_problems(body, retried)
                    if not retried_problems or len(retried_problems) < len(problems):
                        # Stream the repaired response
                        retried_stream = await scheduler.stream(
                            repair_body, request_id=f"{request_id}-repair"
                        )
                        async for rline in retried_stream:
                            yield rline
                    else:
                        yield "data: [DONE]\n\n"
                except InferenceError:
                    yield "data: [DONE]\n\n"
            else:
                yield "data: [DONE]\n\n"
        else:
            yield "data: [DONE]\n\n"
    elif not structured_requested and not _done_seen:
        yield "data: [DONE]\n\n"
