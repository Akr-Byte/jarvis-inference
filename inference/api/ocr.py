"""Gateway OCR passthrough; shares inference admission with chat and image tasks."""

from __future__ import annotations

import os
import uuid
from typing import Annotated

import httpx
from fastapi import File, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from inference.api._common import _await_until_disconnect, _ClientDisconnected, router
from inference.api.auth import _auth, _bearer
from inference.scheduler import scheduler


@router.post("/v1/ocr")
async def gateway_ocr(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    authorization: str | None = Header(default=None),
    lang: str = "eng",
) -> object:
    tenant = await _auth(_bearer(authorization), request)
    limit = max(1, int(os.getenv("OCR_MAX_UPLOAD_MIB", "10"))) * 1024 * 1024
    raw = await file.read(limit + 1)
    if len(raw) > limit:
        raise HTTPException(status_code=413, detail="OCR upload exceeds configured limit")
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
            request_id=f"ocr-{uuid.uuid4().hex[:12]}",
            kind="ocr",
            tenant=tenant,
        ):
            response = await _await_until_disconnect(request, forward())
    except _ClientDisconnected:
        raise HTTPException(status_code=499, detail="client disconnected") from None
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="OCR timed out") from None
    except httpx.HTTPError:
        raise HTTPException(status_code=502, detail="OCR unavailable") from None
    try:
        body = response.json()
    except ValueError:
        raise HTTPException(status_code=502, detail="Invalid OCR response") from None
    return JSONResponse(status_code=response.status_code, content=body)
