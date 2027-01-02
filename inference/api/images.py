"""Image-generation visibility + optional passthrough for the sd-server.

The newsroom worker historically calls sd-server directly, which made
generations invisible to this gateway's dashboard/stats. Two surfaces:

* ``GET /v1/inference/sd-status`` — live sd-server health/model/progress
  (``current_image`` preview bytes are never forwarded).
* ``POST /sdapi/v1/txt2img`` — passthrough proxy: forwards the request
  to sd-server and records an ``images`` run (source-attributed), so
  generations routed through the gateway show up in /runs and /stats.
  Pointing a caller's SD base URL at this gateway (same
  ``/sdapi/v1/txt2img`` path) opts into tracking with no code change.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

import httpx
from fastapi import Header, HTTPException, Request
from fastapi.responses import JSONResponse

from inference.api._common import (
    _await_until_disconnect,
    _ClientDisconnected,
    _correlation_id,
    _error_response,
    _request_id,
    _source_from_user_agent,
    router,
)
from inference.api.auth import _auth, _bearer
from inference.config import settings
from inference.errors import InferenceError, safe_text
from inference.runs import arecord_run


def _sd_headers() -> dict[str, str]:
    # sd.cpp's origin check is Host-based: direct service-name calls
    # (Host: sd-server:8080) are outside --cors-origins and get 403.
    # Present the allowlisted authority (from SD_CORS_ORIGIN) as both
    # Origin and Host so in-network calls pass.
    from urllib.parse import urlsplit

    headers = {
        "Origin": settings.sd_cors_origin,
        "Host": urlsplit(settings.sd_cors_origin).netloc,
    }
    if settings.sd_server_api_key:
        headers["Authorization"] = f"Bearer {settings.sd_server_api_key}"
    return headers


_SD_CLIENT: httpx.AsyncClient | None = None


def _sd_client() -> httpx.AsyncClient:
    """Lazily-created process-wide client (one pool per gateway process).

    Per-request timeouts are passed on each call instead of being baked into
    the client: alternating 5s status checks and long image generations used
    to replace (and leak) the pooled client on every switch.
    """
    global _SD_CLIENT
    if _SD_CLIENT is None or _SD_CLIENT.is_closed:
        _SD_CLIENT = httpx.AsyncClient(
            timeout=None,
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
            trust_env=False,
        )
    return _SD_CLIENT


async def close_sd_clients() -> None:
    global _SD_CLIENT
    if _SD_CLIENT is not None:
        await _SD_CLIENT.aclose()
        _SD_CLIENT = None


async def _sd_get_json(path: str) -> dict:
    client = _sd_client()
    resp = await client.get(f"{settings.sd_server_url}{path}", headers=_sd_headers(), timeout=5.0)
    resp.raise_for_status()
    return resp.json()


async def _sd_post_txt2img(payload: dict) -> tuple[int, object]:
    client = _sd_client()
    resp = await client.post(
        f"{settings.sd_server_url}/sdapi/v1/txt2img",
        json=payload,
        headers=_sd_headers(),
        timeout=settings.sd_timeout_seconds,
    )
    try:
        body = resp.json()
    except ValueError:
        body = {"detail": safe_text(resp.text, [settings.sd_server_api_key], limit=300)}
    return resp.status_code, body


@router.get("/v1/inference/sd-status")
async def sd_status(request: Request, authorization: str | None = Header(default=None)) -> object:
    await _auth(_bearer(authorization), request)
    started = time.perf_counter()
    try:
        import asyncio

        options, progress = await asyncio.gather(
            _sd_get_json("/sdapi/v1/options"),
            _sd_get_json("/sdapi/v1/progress"),
        )
    except Exception as exc:
        return {
            "available": False,
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "error": f"{type(exc).__name__}: sd-server unreachable",
        }
    options_dict: dict[str, Any] = options if isinstance(options, dict) else {}
    progress_dict: dict[str, Any] = progress if isinstance(progress, dict) else {}
    _raw_state = progress_dict.get("state")
    state: dict[str, Any] = _raw_state if isinstance(_raw_state, dict) else {}
    try:
        progress_value = float(str(progress_dict.get("progress") or 0))
    except (TypeError, ValueError):
        progress_value = 0.0
    generating = bool(state.get("job_count")) or progress_value > 0
    return {
        "available": True,
        "latency_ms": int((time.perf_counter() - started) * 1000),
        "model": options_dict.get("sd_model_checkpoint"),
        "samples_format": options_dict.get("samples_format"),
        "generating": generating,
        "progress": progress_value,
        "sampling_step": state.get("sampling_step"),
        "sampling_steps": state.get("sampling_steps"),
        "eta_relative": progress_dict.get("eta_relative"),
        "job": state.get("job") or None,
    }


@router.post("/sdapi/v1/txt2img")
async def sd_txt2img(request: Request, authorization: str | None = Header(default=None)) -> object:
    tenant = await _auth(_bearer(authorization), request)
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="invalid JSON body")
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="JSON object expected")
    source = _source_from_user_agent(request.headers.get("user-agent"))
    run_id = f"sd-{uuid.uuid4().hex[:12]}"
    started = time.perf_counter()
    # Role aliases (e.g. model="image") are gateway vocabulary: sd.cpp serves
    # its single loaded checkpoint, so strip the alias before forwarding
    # (recorded below under the requested name).
    recorded_model = str(payload.get("model") or "sd-server")
    if recorded_model in settings.model_aliases:
        payload.pop("model", None)

    async def _record(status: str, error: str | None = None) -> None:
        try:
            await arecord_run(
                {
                    "run_id": run_id,
                    "request_id": run_id,
                    "model": recorded_model,
                    "provider": "sd-server",
                    "status": status,
                    "stream": False,
                    "kind": "images",
                    "tenant": tenant,
                    "source": source or "unknown",
                    "latency_ms": int((time.perf_counter() - started) * 1000),
                    "timing": {
                        "width": payload.get("width"),
                        "height": payload.get("height"),
                        "steps": payload.get("steps"),
                        "cfg_scale": payload.get("cfg_scale"),
                    },
                    "error": error,
                }
            )
        except Exception:
            pass

    # Admit through the scheduler so the render is visible as an active
    # request (kind="image") and respects the sd provider's admission cap.
    from inference.scheduler import scheduler

    admission_model = recorded_model if recorded_model != "sd-server" else "image"

    def _sd_error(code: str, message: str, status: int, *, retryable: bool = False):
        return _error_response(
            InferenceError(code, message, retryable, status),
            _request_id(request),
            _correlation_id(request),
            request,
        )

    async def _run() -> tuple[int, object]:
        async with scheduler.admit_service_task(
            model=admission_model,
            request_id=run_id,
            kind="image",
            tenant=tenant,
            source=source or "unknown",
        ):
            return await _sd_post_txt2img(payload)

    try:
        status_code, body = await _await_until_disconnect(request, _run())
    except _ClientDisconnected:
        await _record("failed", "client disconnected")
        return _sd_error("CLIENT_DISCONNECTED", "client disconnected; request cancelled", 499)
    except InferenceError as exc:
        await _record("failed", exc.code)
        return _error_response(exc, _request_id(request), _correlation_id(request), request)
    except httpx.TimeoutException:
        await _record("failed", "sd-server timed out")
        return _sd_error("SD_TIMEOUT", "sd-server timed out", 504, retryable=True)
    except httpx.HTTPError as exc:
        await _record("failed", type(exc).__name__)
        return _sd_error(
            "SD_UNAVAILABLE",
            f"sd-server unreachable: {type(exc).__name__}",
            502,
            retryable=True,
        )
    await _record(
        "succeeded" if status_code < 400 else "failed",
        None if status_code < 400 else f"HTTP {status_code}",
    )
    if status_code >= 400:
        if isinstance(body, dict):
            detail = body.get("detail")
            if isinstance(detail, str):
                body = {
                    **body,
                    "detail": safe_text(detail, [settings.sd_server_api_key], limit=300),
                }
    return JSONResponse(status_code=status_code, content=body)
