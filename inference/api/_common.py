from __future__ import annotations

import asyncio
import base64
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
    format_sse_frame,
    keys_equal,
    retry_after_seconds,
    safe_request_id,
    safe_traceparent,
)
from jarvis_core import protocol as core_protocol
from jarvis_core.error_envelope import ErrorEnvelope
from starlette.background import BackgroundTask

from inference import frontier
from inference.config import settings
from inference.errors import InferenceError
from inference.errors import safe_exc_text as _safe_exc_text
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

__all__ = [
    "APIRouter",
    "ATTRIBUTED_REQUESTS",
    "AsyncIterator",
    "BackgroundTask",
    "ChatCompletionRequest",
    "EmbeddingRequest",
    "ErrorEnvelope",
    "HTTPException",
    "Header",
    "InferenceError",
    "JSONResponse",
    "Path",
    "PlainTextResponse",
    "Request",
    "StreamLease",
    "StreamingResponse",
    "UTC",
    "_safe_exc_text",
    "annotations",
    "base64",
    "bearer_token",
    "core_protocol",
    "format_sse_frame",
    "frontier",
    "get_run",
    "json",
    "keys_equal",
    "list_runs",
    "logging",
    "model_details",
    "model_manager",
    "os",
    "re",
    "registry_status",
    "render",
    "resource_status",
    "retry_after_seconds",
    "run_stats",
    "runtime",
    "safe_request_id",
    "safe_traceparent",
    "scheduler",
    "settings",
    "struct",
    "time",
    "uuid",
]


router = APIRouter()

logger = logging.getLogger("jarvis.api")


class _ClientDisconnected(Exception):
    """Client went away while a non-streaming request was in flight."""


async def _await_until_disconnect(request, awaitable, *, poll_interval: float = 0.25):
    """Await ``awaitable`` but cancel it promptly if the client disconnects.

    Non-streaming handlers otherwise keep holding gateway slots (and keep
    the backend generating) until the full backend timeout even after the
    client has timed out and gone away, because nothing polls the ASGI
    disconnect signal while awaiting the scheduler. Cancelling the inner
    task propagates into the scheduler/backend, whose cancellation paths
    release slots/semaphores and abandon circuit trials. Raises
    ``_ClientDisconnected`` after cleanup completes.
    """
    task = asyncio.create_task(awaitable)
    try:
        while True:
            done, _pending = await asyncio.wait({task}, timeout=max(0.01, poll_interval))
            if task in done:
                return await task
            try:
                disconnected = await request.is_disconnected()
            except Exception:
                disconnected = False
            if disconnected:
                task.cancel()
                await asyncio.gather(asyncio.shield(task), return_exceptions=True)
                raise _ClientDisconnected
    except _ClientDisconnected:
        raise
    except asyncio.CancelledError:
        task.cancel()
        raise
    finally:
        if not task.done():
            task.cancel()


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


_KNOWN_SOURCES = frozenset(
    {"opencode", "ai-stack", "forge", "newsroom", "jarvis-cli", "jarvis-agent-core", "lumora"}
)
_SOURCE_ALIASES = {
    "jarvis-agent-cli": "jarvis-cli",
    "ai-stack-server": "ai-stack",
}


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


def _source_from_user_agent(value: str | None) -> str:
    """Classify the calling client from its User-Agent product token.

    Clients rarely send tenant/actor attribution headers, but every
    first-party consumer sets an identifying agent (newsroom, forge,
    ai-stack-server, jarvis-agent-cli, opencode...). The record-level value
    keeps the sanitized product token; unknown shapes collapse to "other".
    """
    if not value:
        return "unknown"
    product = value.strip().split()[0].split("/")[0].lower() if value.strip() else ""
    product = _SOURCE_ALIASES.get(product, product)
    if product in _KNOWN_SOURCES:
        return product
    if re.fullmatch(r"[a-z0-9][a-z0-9._-]{1,31}", product or ""):
        return product
    return "other"


def _source_metric_label(source: str) -> str:
    """Bounded Prometheus label for a record-level source string."""
    return source if source in _KNOWN_SOURCES else "other"


def _request_source(request: Request | None) -> str:
    if request is None:
        return "unknown"
    return _source_from_user_agent(request.headers.get("user-agent"))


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
    source = _request_source(request)
    ATTRIBUTED_REQUESTS.labels(
        model=safe_model, scope=scope, source=_source_metric_label(source)
    ).inc()
    logger.info(
        "inference.attribution request_id=%s model=%s scope=%s source=%s",
        _request_id(request),
        safe_model,
        scope,
        source,
    )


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


def _request_id(request: Request) -> str:
    """Echo a client-supplied X-Request-ID only when it is safe (GW-13)."""
    candidate = safe_request_id(
        request.headers.get(REQUEST_ID_HEADER), fallback=f"chatcmpl-{uuid.uuid4().hex}"
    )
    return candidate or f"chatcmpl-{uuid.uuid4().hex}"


def _correlation_id(request: Request) -> str | None:
    return safe_request_id(request.headers.get(CORRELATION_ID_HEADER))
