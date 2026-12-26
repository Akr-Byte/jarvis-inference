"""Gateway OCR passthrough; shares inference admission with chat and image tasks."""

from __future__ import annotations

import os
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
    _trace_headers,
    router,
)
from inference.api.auth import _auth, _bearer
from inference.errors import InferenceError
from inference.scheduler import scheduler


@router.post("/v1/ocr")
async def gateway_ocr(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    authorization: str | None = Header(default=None),
    lang: str = "eng",
) -> JSONResponse:
    await _auth(_bearer(authorization), request)
    request_id = _request_id(request)
    correlation_id = _correlation_id(request)
    headers_out = {
        **_trace_headers(request_id, correlation_id, request),
        **_attribution_headers(request),
    }
    limit = max(1, int(os.getenv("OCR_MAX_UPLOAD_MIB", "10"))) * 1024 * 1024
    raw = await file.read(limit + 1)
    if len(raw) > limit:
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
    url = os.getenv("OCR_SERVER_URL", "http://ocr-server:8080").rstrip("/")
    key = os.getenv("OCR_API_KEY", "").strip()
    headers = {"Authorization": f"Bearer {key}"} if key else {}

    async def forward() -> httpx.Response:
        async with httpx.AsyncClient(timeout=120.0, trust_env=False) as client:
            return await client.post(
                f"{url}/ocr",
                params={"lang": lang},
                headers=headers,
                files={"file": ("upload", raw, file.content_type or "application/octet-stream")},
            )

    try:
        async with scheduler.admit_service_task(
            model="ocr",
            request_id=request_id,
            kind="ocr",
            tenant=getattr(request.state, "tenant", None),
        ):
            response = await _await_until_disconnect(request, forward())
    except _ClientDisconnected:
        return JSONResponse(
            status_code=499,
            content={
                "error": {
                    "code": "CLIENT_DISCONNECTED",
                    "message": "client disconnected; request cancelled",
                    "retryable": False,
                    "request_id": request_id,
                }
            },
            headers=headers_out,
        )
    except InferenceError as exc:
        return _error_response(exc, request_id, correlation_id, request)
    except httpx.TimeoutException:
        return _error_response(
            InferenceError("OCR_TIMEOUT", "OCR timed out", True, 504),
            request_id,
            correlation_id,
            request,
        )
    except httpx.HTTPError:
        return _error_response(
            InferenceError("OCR_UNAVAILABLE", "OCR unavailable", True, 502),
            request_id,
            correlation_id,
            request,
        )
    try:
        body = response.json()
    except ValueError:
        return _error_response(
            InferenceError("OCR_BAD_RESPONSE", "Invalid OCR response", True, 502),
            request_id,
            correlation_id,
            request,
        )
    if response.status_code >= 400:
        # Preserve sidecar detail when possible, but keep gateway envelope stable.
        detail = ""
        if isinstance(body, dict):
            detail = str(body.get("detail") or body.get("error") or "").strip()
        return _error_response(
            InferenceError(
                "OCR_ERROR",
                detail or f"OCR request failed with status {response.status_code}",
                response.status_code >= 500,
                response.status_code,
            ),
            request_id,
            correlation_id,
            request,
        )
    return JSONResponse(status_code=response.status_code, content=body, headers=headers_out)
