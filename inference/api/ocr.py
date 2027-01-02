"""Gateway OCR passthrough; shares inference admission with chat and image tasks."""

from __future__ import annotations

import time
import uuid
from typing import Annotated

import httpx
from fastapi import File, Header, Request, UploadFile
from fastapi.responses import JSONResponse

from inference.api._common import (
    _attribution_headers,
    _await_until_disconnect,
    _ClientDisconnected,
    _correlation_id,
    _error_response,
    _request_id,
    _source_from_user_agent,
    _trace_headers,
    router,
)
from inference.api.auth import _auth, _bearer
from inference.config import settings
from inference.errors import InferenceError
from inference.runs import arecord_run
from inference.scheduler import scheduler

_CLIENT: httpx.AsyncClient | None = None


def _client() -> httpx.AsyncClient:
    global _CLIENT
    if _CLIENT is None or _CLIENT.is_closed:
        _CLIENT = httpx.AsyncClient(
            timeout=None,
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
            trust_env=False,
        )
    return _CLIENT


async def close_ocr_clients() -> None:
    global _CLIENT
    if _CLIENT is not None:
        await _CLIENT.aclose()
        _CLIENT = None


async def _record(
    *,
    request_id: str,
    status: str,
    tenant: str | None,
    source: str,
    started: float,
    lang: str,
    size_bytes: int,
    error: str | None = None,
) -> None:
    try:
        await arecord_run(
            {
                "run_id": request_id,
                "request_id": request_id,
                "model": "ocr",
                "provider": "ocr-server",
                "status": status,
                "stream": False,
                "kind": "ocr",
                "tenant": tenant,
                "source": source,
                "latency_ms": int((time.perf_counter() - started) * 1000),
                "timing": {"bytes": size_bytes, "lang": lang},
                "error": error,
            }
        )
    except Exception:  # noqa: BLE001 - accounting must not break the response
        pass


@router.post("/v1/ocr")
async def gateway_ocr(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    authorization: str | None = Header(default=None),
    lang: str = "eng",
) -> JSONResponse:
    tenant = await _auth(_bearer(authorization), request)
    request_id = _request_id(request)
    correlation_id = _correlation_id(request)
    source = _source_from_user_agent(request.headers.get("user-agent")) or "unknown"
    started = time.perf_counter()
    headers_out = {
        **_trace_headers(request_id, correlation_id, request),
        **_attribution_headers(request),
    }
    limit = max(1, int(settings.ocr_max_upload_mib)) * 1024 * 1024
    file.file.seek(0, 2)
    size = int(file.file.tell())
    file.file.seek(0)
    if size > limit:
        return _error_response(
            InferenceError(
                "OCR_UPLOAD_TOO_LARGE",
                f"OCR upload exceeds configured limit of {limit // (1024 * 1024)} MiB",
                False,
                413,
            ),
            request_id,
            correlation_id,
            request,
        )
    url = settings.ocr_server_url.rstrip("/")
    key = settings.ocr_api_key
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    run_id = request_id or f"ocr-{uuid.uuid4().hex[:12]}"

    async def forward() -> httpx.Response:
        return await _client().post(
            f"{url}/ocr",
            params={"lang": lang},
            headers=headers,
            files={
                "file": (
                    file.filename or "upload",
                    file.file,
                    file.content_type or "application/octet-stream",
                )
            },
            timeout=settings.ocr_timeout_seconds,
        )

    async def record(status: str, error: str | None = None) -> None:
        await _record(
            request_id=run_id,
            status=status,
            tenant=tenant,
            source=source,
            started=started,
            lang=lang,
            size_bytes=size,
            error=error,
        )

    async def run_task() -> httpx.Response:
        async with scheduler.admit_service_task(
            model="ocr",
            request_id=run_id,
            kind="ocr",
            tenant=tenant,
            source=source,
        ):
            return await forward()

    try:
        response = await _await_until_disconnect(request, run_task())
    except _ClientDisconnected:
        await record("failed", "client disconnected")
        return _error_response(
            InferenceError(
                "CLIENT_DISCONNECTED", "client disconnected; request cancelled", False, 499
            ),
            request_id,
            correlation_id,
            request,
        )
    except InferenceError as exc:
        await record("failed", exc.code)
        return _error_response(exc, request_id, correlation_id, request)
    except httpx.TimeoutException:
        await record("failed", "OCR_TIMEOUT")
        return _error_response(
            InferenceError("OCR_TIMEOUT", "OCR timed out", True, 504),
            request_id,
            correlation_id,
            request,
        )
    except httpx.HTTPError:
        await record("failed", "OCR_UNAVAILABLE")
        return _error_response(
            InferenceError("OCR_UNAVAILABLE", "OCR unavailable", True, 502),
            request_id,
            correlation_id,
            request,
        )
    try:
        body = response.json()
    except ValueError:
        await record("failed", "OCR_BAD_RESPONSE")
        return _error_response(
            InferenceError("OCR_BAD_RESPONSE", "Invalid OCR response", True, 502),
            request_id,
            correlation_id,
            request,
        )
    if response.status_code >= 400:
        # Preserve bounded, redacted sidecar detail in the gateway envelope.
        from inference.errors import safe_text

        detail = ""
        if isinstance(body, dict):
            detail = str(body.get("detail") or body.get("error") or "").strip()
        safe_detail = safe_text(detail, [settings.ocr_api_key], limit=300) if detail else ""
        await record("failed", f"HTTP {response.status_code}")
        return _error_response(
            InferenceError(
                "OCR_ERROR",
                safe_detail or f"OCR request failed with status {response.status_code}",
                response.status_code >= 500,
                response.status_code,
            ),
            request_id,
            correlation_id,
            request,
        )
    await record("succeeded")
    return JSONResponse(status_code=response.status_code, content=body, headers=headers_out)
