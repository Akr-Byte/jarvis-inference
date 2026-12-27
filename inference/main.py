from __future__ import annotations

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from jarvis_core import (
    RedactingFilter,
    SecurityHeadersMiddleware,
    SlidingWindowRateLimiter,
    error_payload,
    safe_request_id,
)
from starlette.datastructures import Headers

from inference.api import _setup_log_file_permissions, router
from inference.api.audio import close_audio_clients
from inference.api.images import close_sd_clients
from inference.api.ocr import close_ocr_clients
from inference.config import (
    _validate_limits,
    settings,
    validate_provider_config,
    validate_security_config,
)
from inference.errors import InferenceError
from inference.llamacpp_runtime import runtime, validate_runtime_tuning
from inference.scheduler import scheduler
from inference.task_jobs import close_task_clients, task_manager


def _ids_from_header_getter(get):
    """Validated (request_id, correlation_id) from a header getter.

    Request ids fall back to a freshly minted ``req-<uuid>`` so error
    envelopes always carry the id the response headers advertise.
    """
    request_id = (
        safe_request_id(get("x-request-id"))
        or safe_request_id(get("X-Request-ID"))
        or f"req-{uuid.uuid4().hex}"
    )
    correlation_id = safe_request_id(get("x-correlation-id")) or safe_request_id(
        get("X-Correlation-ID")
    )
    return request_id, correlation_id


def _handler_ids(request: Request) -> tuple[str, str | None]:
    request_id = (
        safe_request_id(request.headers.get("X-Request-ID"))
        or safe_request_id(getattr(request.state, "request_id", None))
        or f"req-{uuid.uuid4().hex}"
    )
    correlation_id = safe_request_id(request.headers.get("X-Correlation-ID"))
    return request_id, correlation_id


def _with_id_headers(
    headers: dict[str, str] | None, request_id: str, correlation_id: str | None
) -> dict[str, str]:
    merged = dict(headers or {})
    merged["X-Request-ID"] = request_id
    if correlation_id:
        merged.setdefault("X-Correlation-ID", correlation_id)
    return merged


def _inject_correlation(content: dict, correlation_id: str | None) -> dict:
    if correlation_id and isinstance(content.get("error"), dict):
        content["error"].setdefault("correlation_id", correlation_id)
    return content


def _is_gateway_post_path(path: str) -> bool:
    """True for gateway-owned POST surfaces.

    Covers the OpenAI-compatible ``/v1/*`` API plus the gateway-proxied
    image-generation surface (``/sdapi/v1/*``) so those endpoints are subject
    to the same request-body cap and rate limiting as the chat/embeddings
    surface. (Previously the image-gen proxy path was silently outside both.)
    """
    return path.startswith("/v1/") or path.startswith("/sdapi/v1")


class BodyLimitMiddleware:
    """Reject oversized POST bodies before pydantic validation (GW-5).

    Implemented as pure ASGI rather than BaseHTTPMiddleware: the streaming
    endpoint must stay a single pass-through response, and the base class adds
    a task per request and interferes with client-disconnect propagation.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if (
            scope.get("type") != "http"
            or scope.get("method") != "POST"
            or not _is_gateway_post_path(str(scope.get("path") or ""))
        ):
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        # Chunked requests would bypass the size cap (GW-5); reject any chunked
        # body, and reject `Transfer-Encoding` combined with `Content-Length`
        # (request-smuggling / cap-bypass), regardless of ordering.
        transfer_encoding = (headers.get("transfer-encoding") or "").lower()
        if "chunked" in transfer_encoding or (transfer_encoding and headers.get("content-length")):
            _req_id, _corr_id = _ids_from_header_getter(headers.get)
            await JSONResponse(
                status_code=411,
                content=_inject_correlation(
                    error_payload(
                        "LENGTH_REQUIRED",
                        "chunked requests are not accepted; send "
                        "content-length so the request size can be enforced",
                        request_id=_req_id,
                    ),
                    _corr_id,
                ),
                headers=_with_id_headers(None, _req_id, _corr_id),
            )(scope, receive, send)
            return
        try:
            length = int(headers.get("content-length") or 0)
            if length < 0:
                length = -1
        except ValueError:
            length = -1
        limit = int(settings.max_request_body_mib * 1024 * 1024)
        too_long = length < 0 or length > limit
        if too_long:
            _req_id, _corr_id = _ids_from_header_getter(headers.get)
            await JSONResponse(
                status_code=413,
                content=_inject_correlation(
                    error_payload(
                        "REQUEST_TOO_LARGE",
                        f"request body exceeds the {settings.max_request_body_mib:g} MiB limit",
                        request_id=_req_id,
                    ),
                    _corr_id,
                ),
                headers=_with_id_headers(None, _req_id, _corr_id),
            )(scope, receive, send)
            return
        await self.app(scope, receive, send)


@asynccontextmanager
async def lifespan(_: FastAPI):
    validate_security_config()
    _validate_limits()
    validate_provider_config()
    validate_runtime_tuning()
    _setup_log_file_permissions()
    if settings.llamacpp_managed:
        await runtime.start()
    scheduler.start_sweeper()
    task_manager.start()
    yield
    try:
        await asyncio.wait_for(task_manager.close(), timeout=settings.shutdown_timeout_seconds)
    except TimeoutError:
        pass
    try:
        await asyncio.wait_for(scheduler.close(), timeout=settings.shutdown_timeout_seconds)
    except TimeoutError:
        pass
    await runtime.stop()
    try:
        await close_sd_clients()
    except Exception:
        pass
    try:
        await close_audio_clients()
    except Exception:
        pass
    try:
        await close_ocr_clients()
    except Exception:
        pass
    try:
        await close_task_clients()
    except Exception:
        pass


def _shared_rate_store():
    try:
        from inference.shared_store import get_shared_store

        return get_shared_store()
    except Exception:
        return None


def _http_code(status: int) -> str:
    return {
        400: "BAD_REQUEST",
        401: "UNAUTHORIZED",
        403: "FORBIDDEN",
        404: "NOT_FOUND",
        409: "CONFLICT",
        411: "LENGTH_REQUIRED",
        413: "REQUEST_TOO_LARGE",
        422: "VALIDATION_ERROR",
        426: "INCOMPATIBLE_PROTOCOL",
        429: "RATE_LIMITED",
        503: "UNAVAILABLE",
        504: "MODEL_TIMEOUT",
    }.get(status, "ERROR")


def _app_version() -> str:
    """Track the installed package version instead of a hardcoded drift (GW-9)."""
    try:
        return package_version("jarvis-inference")
    except PackageNotFoundError:
        return "0.0.0.dev0"


class RateLimitMiddleware:
    """In-memory sliding-window per-key rate limiting (per-process; GW rate cap).

    Keyed by caller key + client IP. Runs before auth so unauthenticated
    attempts are also throttled. Returns 429 + X-RateLimit-* + Retry-After.
    Disabled when `rate_limit_requests <= 0`. NOTE: in-memory, per-process;
    a shared store is required for multi-worker deployments.
    """

    def __init__(self, app) -> None:
        self.app = app
        # In-memory fallback algorithm is Core's sliding-window limiter;
        # the shared-store path above it remains gateway-owned.
        self._limiter = SlidingWindowRateLimiter()

    async def __call__(self, scope, receive, send) -> None:
        if (
            scope.get("type") != "http"
            or not _is_gateway_post_path(str(scope.get("path") or ""))
            or settings.rate_limit_requests <= 0
        ):
            await self.app(scope, receive, send)
            return
        import time as _time

        headers = Headers(scope=scope)
        client = scope.get("client") or ("", 0)
        # Key by client address, not by the caller-supplied Authorization value:
        # otherwise rotating random bearer tokens both bypasses the limit and
        # grows the limiter's key map without bound.
        key = str(client[0] or "unknown")
        now = _time.monotonic()
        window = settings.rate_limit_window_seconds
        shared = _shared_rate_store()
        if shared is not None:
            # The shared store is SQLite: a lock wait must not freeze the loop.
            blocked = not await asyncio.to_thread(
                shared.hit, key, _time.time(), window, settings.rate_limit_requests
            )
            retry_after = max(1, int(window) + 1)
        else:
            decision = self._limiter.check_and_hit(
                key,
                limit=settings.rate_limit_requests,
                window_seconds=window,
                now=now,
            )
            blocked = not decision.allowed
            retry_after = max(1, int(decision.retry_after_seconds))
        if blocked:
            _req_id, _corr_id = _ids_from_header_getter(headers.get)
            await JSONResponse(
                status_code=429,
                content=_inject_correlation(
                    error_payload(
                        "RATE_LIMITED",
                        "rate limit exceeded",
                        retryable=True,
                        request_id=_req_id,
                    ),
                    _corr_id,
                ),
                headers=_with_id_headers(
                    {
                        "X-RateLimit-Limit": str(settings.rate_limit_requests),
                        "X-RateLimit-Remaining": "0",
                        "Retry-After": str(retry_after),
                    },
                    _req_id,
                    _corr_id,
                ),
            )(scope, receive, send)
            return
        await self.app(scope, receive, send)


app = FastAPI(title="Jarvis Inference", version=_app_version(), lifespan=lifespan)
# Scrub credential shapes from gateway log records at emit time (Core
# filter). Attached to the gateway loggers explicitly: uvicorn/root handler
# filters alone would not cover exc_info-heavy module loggers reliably.
for _logger_name in ("jarvis.api", "inference.llamacpp_runtime"):
    logging.getLogger(_logger_name).addFilter(RedactingFilter())

app.add_middleware(BodyLimitMiddleware)
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(RateLimitMiddleware)
_cors = [o.strip() for o in settings.cors_allow_origins_raw.split(",") if o.strip()]
if _cors:
    # Opt-in browser CORS; `*` still requires no-credentials. Disabled by default.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-Request-ID",
            "X-Correlation-ID",
            "X-Jarvis-Tenant-ID",
            "X-Jarvis-Actor-ID",
            "X-Jarvis-Inference-Protocol-Version",
            "traceparent",
        ],
        expose_headers=[
            "X-Request-ID",
            "X-Correlation-ID",
            "X-Jarvis-Tenant-ID",
            "X-Jarvis-Actor-ID",
            "Retry-After",
            "traceparent",
        ],
        allow_credentials=False,
    )
app.include_router(router)


@app.exception_handler(HTTPException)
async def _http_exception_handler(request: Request, exc: HTTPException):
    """Uniform OpenAI-compatible error envelope for auth/protocol/404 errors."""
    request_id, correlation_id = _handler_ids(request)
    headers = getattr(exc, "headers", None)
    content = error_payload(
        _http_code(exc.status_code),
        str(exc.detail),
        retryable=exc.status_code in (429, 503, 504),
        request_id=request_id,
    )
    _inject_correlation(content, correlation_id)
    # Preserve FastAPI-style `detail` for backward compatibility.
    content["detail"] = exc.detail
    return JSONResponse(
        status_code=exc.status_code,
        content=content,
        headers=_with_id_headers(dict(headers) if headers else None, request_id, correlation_id),
    )


@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(request: Request, exc: RequestValidationError):
    """Uniform `UNSUPPORTED_PARAMETER`/`VALIDATION_ERROR` envelope instead of `{"detail"}`."""
    request_id, correlation_id = _handler_ids(request)
    return JSONResponse(
        status_code=422,
        content=_inject_correlation(
            error_payload(
                "VALIDATION_ERROR",
                "request validation failed",
                request_id=request_id,
                details=exc.errors() if exc else [],
            ),
            correlation_id,
        ),
        headers=_with_id_headers(None, request_id, correlation_id),
    )


@app.exception_handler(InferenceError)
async def _inference_error_handler(request: Request, exc: InferenceError):
    """Catch-all: turn any `InferenceError` into the OpenAI-compatible envelope.

    Individual routes still map errors explicitly; this guarantees nothing
    leaks a 500 when an `InferenceError` is raised outside a route's own
    try/except (e.g. a `frontier` validation error or `_context_limits`).
    """
    request_id, correlation_id = _handler_ids(request)
    return JSONResponse(
        status_code=exc.status_code,
        content=_inject_correlation(
            error_payload(
                exc.code,
                exc.message,
                retryable=exc.retryable,
                request_id=request_id,
            ),
            correlation_id,
        ),
        headers=_with_id_headers(None, request_id, correlation_id),
    )


_UI_HTML: str | None = None


def _ui_html() -> str:
    global _UI_HTML
    if _UI_HTML is None:
        from pathlib import Path

        html_path = Path(__file__).parent / "static" / "ui.html"
        _UI_HTML = html_path.read_text(encoding="utf-8")
    return _UI_HTML


@app.get("/", response_class=HTMLResponse)
@app.get("/ui", response_class=HTMLResponse)
async def ui() -> HTMLResponse:
    return HTMLResponse(_ui_html())
