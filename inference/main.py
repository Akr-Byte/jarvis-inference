from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.datastructures import Headers

from inference.api import _setup_log_file_permissions, router
from inference.config import (
    _validate_limits,
    settings,
    validate_provider_config,
    validate_security_config,
)
from inference.errors import InferenceError
from inference.llamacpp_runtime import runtime, validate_runtime_tuning
from inference.scheduler import scheduler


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
            or not str(scope.get("path", "")).startswith("/v1/")
        ):
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        # Chunked requests would bypass the size cap (GW-5); reject any chunked
        # body, and reject `Transfer-Encoding` combined with `Content-Length`
        # (request-smuggling / cap-bypass), regardless of ordering.
        transfer_encoding = (headers.get("transfer-encoding") or "").lower()
        if "chunked" in transfer_encoding or (transfer_encoding and headers.get("content-length")):
            await JSONResponse(
                status_code=411,
                content={
                    "error": {
                        "code": "LENGTH_REQUIRED",
                        "message": (
                            "chunked requests are not accepted; send "
                            "content-length so the request size can be "
                            "enforced"
                        ),
                        "retryable": False,
                    }
                },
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
            await JSONResponse(
                status_code=413,
                content={
                    "error": {
                        "code": "REQUEST_TOO_LARGE",
                        "message": (
                            f"request body exceeds the {settings.max_request_body_mib:g} MiB limit"
                        ),
                        "retryable": False,
                    }
                },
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
    yield
    try:
        await asyncio.wait_for(scheduler.close(), timeout=settings.shutdown_timeout_seconds)
    except TimeoutError:
        pass
    await runtime.stop()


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


class SecurityHeadersMiddleware:
    """Attach defense-in-depth response headers on every response."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message):
            if message.get("type") == "http.response.start":
                headers = message.setdefault("headers", [])
                headers.extend(
                    [
                        (b"X-Content-Type-Options", b"nosniff"),
                        (b"X-Frame-Options", b"DENY"),
                        (b"Referrer-Policy", b"no-referrer"),
                    ]
                )
            await send(message)

        await self.app(scope, receive, send_with_headers)


class RateLimitMiddleware:
    """In-memory sliding-window per-key rate limiting (per-process; GW rate cap).

    Keyed by caller key + client IP. Runs before auth so unauthenticated
    attempts are also throttled. Returns 429 + X-RateLimit-* + Retry-After.
    Disabled when `rate_limit_requests <= 0`. NOTE: in-memory, per-process;
    a shared store is required for multi-worker deployments.
    """

    def __init__(self, app) -> None:
        self.app = app
        self._hits: dict[str, list[float]] = {}

    async def __call__(self, scope, receive, send) -> None:
        if (
            scope.get("type") != "http"
            or not str(scope.get("path", "")).startswith("/v1/")
            or settings.rate_limit_requests <= 0
        ):
            await self.app(scope, receive, send)
            return
        import time as _time

        headers = Headers(scope=scope)
        auth = headers.get("authorization") or ""
        client = scope.get("client") or ("", 0)
        key = f"{auth}|{client[0]}"
        now = _time.monotonic()
        window = settings.rate_limit_window_seconds
        shared = _shared_rate_store()
        if shared is not None:
            blocked = not shared.hit(key, _time.time(), window, settings.rate_limit_requests)
            retry_after = max(1, int(window) + 1)
        else:
            bucket = self._hits.setdefault(key, [])
            bucket[:] = [t for t in bucket if now - t < window]
            blocked = len(bucket) >= settings.rate_limit_requests
            retry_after = max(1, int(window - (now - bucket[0])) + 1) if bucket else 1
        if blocked:
            await JSONResponse(
                status_code=429,
                content={
                    "error": {
                        "code": "RATE_LIMITED",
                        "message": "rate limit exceeded",
                        "retryable": True,
                    }
                },
                headers={
                    "X-RateLimit-Limit": str(settings.rate_limit_requests),
                    "X-RateLimit-Remaining": "0",
                    "Retry-After": str(retry_after),
                },
            )(scope, receive, send)
            return
        if shared is None:
            self._hits[key].append(now)
        await self.app(scope, receive, send)


app = FastAPI(title="Jarvis Inference", version=_app_version(), lifespan=lifespan)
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
    request_id = getattr(request.state, "request_id", None) or f"req-{uuid.uuid4().hex}"
    headers = getattr(exc, "headers", None)
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": _http_code(exc.status_code),
                "message": str(exc.detail),
                "retryable": exc.status_code in (429, 503, 504),
                "request_id": request_id,
            },
            # Preserve FastAPI-style `detail` for backward compatibility.
            "detail": exc.detail,
        },
        headers=headers,
    )


@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(request: Request, exc: RequestValidationError):
    """Uniform `UNSUPPORTED_PARAMETER`/`VALIDATION_ERROR` envelope instead of `{"detail"}`."""
    request_id = getattr(request.state, "request_id", None) or f"req-{uuid.uuid4().hex}"
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "VALIDATION_ERROR",
                "message": "request validation failed",
                "retryable": False,
                "request_id": request_id,
                "details": exc.errors() if exc else [],
            }
        },
    )


@app.exception_handler(InferenceError)
async def _inference_error_handler(request: Request, exc: InferenceError):
    """Catch-all: turn any `InferenceError` into the OpenAI-compatible envelope.

    Individual routes still map errors explicitly; this guarantees nothing
    leaks a 500 when an `InferenceError` is raised outside a route's own
    try/except (e.g. a `frontier` validation error or `_context_limits`).
    """
    request_id = getattr(request.state, "request_id", None) or f"req-{uuid.uuid4().hex}"
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": exc.code,
                "message": exc.message,
                "retryable": exc.retryable,
                "request_id": request_id,
            }
        },
    )


@app.get("/", response_class=HTMLResponse)
@app.get("/ui", response_class=HTMLResponse)
async def ui() -> HTMLResponse:
    from pathlib import Path

    html_path = Path(__file__).parent / "static" / "ui.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))
