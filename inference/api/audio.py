"""Speech synthesis and transcription passthrough.

Two optional OpenAI-compatible surfaces are fronted by the gateway:

* ``POST /v1/audio/speech`` -> ``tts-server`` (Piper/Kokoro/espeak engines).
* ``POST /v1/audio/transcriptions`` -> ``whisper-server`` (whisper.cpp).

Both are admitted through the scheduler and recorded as runs, exactly like the
sd-server image passthrough. ``GET /v1/inference/audio-status`` reports upstream
reachability. Engine binaries stay outside the gateway; this module only proxies
and applies admission/tenancy/accounting.
"""

from __future__ import annotations

import asyncio
import time
import uuid

import httpx
from fastapi import File, Form, Header, Request, UploadFile
from fastapi.responses import JSONResponse, Response

from inference.api._common import (
    _await_until_disconnect,
    _ClientDisconnected,
    _source_from_user_agent,
    router,
)
from inference.api.auth import _auth, _bearer
from inference.config import settings
from inference.runs import arecord_run

MAX_AUDIO_UPLOAD_BYTES = 100 * 1024 * 1024
DEFAULT_SPEECH_MODEL = "speech"
DEFAULT_TRANSCRIPTION_MODEL = "transcription"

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


async def close_audio_clients() -> None:
    global _CLIENT
    if _CLIENT is not None:
        await _CLIENT.aclose()
        _CLIENT = None


def _headers(api_key: str) -> dict[str, str]:
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


async def _probe(name: str, base_url: str, api_key: str) -> dict[str, object]:
    started = time.perf_counter()
    try:
        response = await _client().get(
            f"{base_url}/health",
            headers=_headers(api_key),
            timeout=5.0,
        )
        latency = int((time.perf_counter() - started) * 1000)
        if response.status_code >= 400:
            return {
                "name": name,
                "available": False,
                "latency_ms": latency,
                "error": f"HTTP {response.status_code}",
            }
        try:
            body = response.json()
        except ValueError:
            body = {}
        detail = body.get("detail") if isinstance(body, dict) else None
        return {
            "name": name,
            "available": True,
            "latency_ms": latency,
            "status": body.get("status") if isinstance(body, dict) else None,
            "engine": body.get("engine") if isinstance(body, dict) else None,
            "model": body.get("model") if isinstance(body, dict) else None,
            "detail": detail,
        }
    except Exception as exc:  # noqa: BLE001 - status must never crash
        return {
            "name": name,
            "available": False,
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "error": f"{type(exc).__name__}: unreachable",
        }


@router.get("/v1/inference/audio-status")
async def audio_status(
    request: Request, authorization: str | None = Header(default=None)
) -> object:
    await _auth(_bearer(authorization), request)
    speech, transcription = await asyncio.gather(
        _probe("tts-server", settings.tts_server_url, settings.tts_server_api_key),
        _probe("whisper-server", settings.whisper_server_url, settings.whisper_server_api_key),
    )
    return {"speech": speech, "transcription": transcription}


async def _record(
    *,
    run_id: str,
    model: str,
    provider: str,
    kind: str,
    status: str,
    tenant: str | None,
    source: str,
    started: float,
    timing: dict[str, object],
    error: str | None = None,
) -> None:
    try:
        await arecord_run(
            {
                "run_id": run_id,
                "request_id": run_id,
                "model": model,
                "provider": provider,
                "status": status,
                "stream": False,
                "kind": kind,
                "tenant": tenant,
                "source": source or "unknown",
                "latency_ms": int((time.perf_counter() - started) * 1000),
                "timing": timing,
                "error": error,
            }
        )
    except Exception:  # noqa: BLE001 - accounting must not break the response
        pass


@router.post("/v1/audio/speech")
async def audio_speech(
    request: Request, authorization: str | None = Header(default=None)
) -> object:
    tenant = await _auth(_bearer(authorization), request)
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"detail": "invalid JSON body"})
    if not isinstance(payload, dict):
        return JSONResponse(status_code=400, content={"detail": "JSON object expected"})
    text = payload.get("input")
    if not isinstance(text, str) or not text.strip():
        return JSONResponse(status_code=400, content={"detail": "input is required"})
    if len(text) > 20000:
        return JSONResponse(status_code=400, content={"detail": "input is too long"})
    model = str(payload.get("model") or DEFAULT_SPEECH_MODEL)
    from inference.scheduler import scheduler

    scheduler.validate_service_capability(model, "audio_speech")

    source = _source_from_user_agent(request.headers.get("user-agent")) or "unknown"
    run_id = f"tts-{uuid.uuid4().hex[:12]}"
    started = time.perf_counter()

    async def _post() -> tuple[int, str, bytes]:
        response = await _client().post(
            f"{settings.tts_server_url}/v1/audio/speech",
            json=payload,
            headers=_headers(settings.tts_server_api_key),
            timeout=settings.tts_timeout_seconds,
        )
        return (
            response.status_code,
            response.headers.get("content-type", "application/octet-stream"),
            await response.aread(),
        )

    try:
        async with scheduler.admit_service_task(
            model=model,
            request_id=run_id,
            kind="audio_speech",
            tenant=tenant,
            source=source,
        ):
            status_code, content_type, body = await _await_until_disconnect(request, _post())
    except _ClientDisconnected:
        await _record(
            run_id=run_id,
            model=model,
            provider="tts-server",
            kind="audio_speech",
            status="failed",
            tenant=tenant,
            source=source,
            started=started,
            timing={"bytes": 0},
            error="client disconnected",
        )
        return JSONResponse(
            status_code=499, content={"detail": "client disconnected; request cancelled"}
        )
    except httpx.TimeoutException:
        await _record(
            run_id=run_id,
            model=model,
            provider="tts-server",
            kind="audio_speech",
            status="failed",
            tenant=tenant,
            source=source,
            started=started,
            timing={"bytes": 0},
            error="tts-server timed out",
        )
        return JSONResponse(status_code=504, content={"detail": "tts-server timed out"})
    except httpx.HTTPError as exc:
        await _record(
            run_id=run_id,
            model=model,
            provider="tts-server",
            kind="audio_speech",
            status="failed",
            tenant=tenant,
            source=source,
            started=started,
            timing={"bytes": 0},
            error=type(exc).__name__,
        )
        return JSONResponse(
            status_code=502,
            content={"detail": f"tts-server unreachable: {type(exc).__name__}"},
        )

    await _record(
        run_id=run_id,
        model=model,
        provider="tts-server",
        kind="audio_speech",
        status="succeeded" if status_code < 400 else "failed",
        tenant=tenant,
        source=source,
        started=started,
        timing={"bytes": len(body), "voice": payload.get("voice")},
        error=None if status_code < 400 else f"HTTP {status_code}",
    )
    return Response(content=body, status_code=status_code, media_type=content_type)


@router.post("/v1/audio/transcriptions")
async def audio_transcriptions(
    request: Request,
    file: UploadFile = File(...),
    model: str = Form(DEFAULT_TRANSCRIPTION_MODEL),
    language: str | None = Form(default=None),
    prompt: str | None = Form(default=None),
    response_format: str = Form(default="json"),
    temperature: float | None = Form(default=None),
    authorization: str | None = Header(default=None),
) -> object:
    tenant = await _auth(_bearer(authorization), request)
    data = await file.read(MAX_AUDIO_UPLOAD_BYTES + 1)
    if not data:
        return JSONResponse(status_code=400, content={"detail": "file is required"})
    if len(data) > MAX_AUDIO_UPLOAD_BYTES:
        return JSONResponse(status_code=413, content={"detail": "audio file is too large"})
    from inference.scheduler import scheduler

    scheduler.validate_service_capability(model, "audio_transcription")

    source = _source_from_user_agent(request.headers.get("user-agent")) or "unknown"
    run_id = f"stt-{uuid.uuid4().hex[:12]}"
    started = time.perf_counter()
    form = {
        "model": model,
        "response_format": response_format,
    }
    if language:
        form["language"] = language
    if prompt:
        form["prompt"] = prompt
    if temperature is not None:
        form["temperature"] = str(temperature)

    async def _post() -> tuple[int, str, bytes]:
        response = await _client().post(
            f"{settings.whisper_server_url}/v1/audio/transcriptions",
            files={
                "file": (
                    file.filename or "audio.wav",
                    data,
                    file.content_type or "application/octet-stream",
                )
            },
            data=form,
            headers=_headers(settings.whisper_server_api_key),
            timeout=settings.whisper_timeout_seconds,
        )
        return (
            response.status_code,
            response.headers.get("content-type", "application/json"),
            await response.aread(),
        )

    try:
        async with scheduler.admit_service_task(
            model=model,
            request_id=run_id,
            kind="audio_transcription",
            tenant=tenant,
            source=source,
        ):
            status_code, content_type, body = await _await_until_disconnect(request, _post())
    except _ClientDisconnected:
        await _record(
            run_id=run_id,
            model=model,
            provider="whisper-server",
            kind="audio_transcription",
            status="failed",
            tenant=tenant,
            source=source,
            started=started,
            timing={"bytes": len(data)},
            error="client disconnected",
        )
        return JSONResponse(
            status_code=499, content={"detail": "client disconnected; request cancelled"}
        )
    except httpx.TimeoutException:
        await _record(
            run_id=run_id,
            model=model,
            provider="whisper-server",
            kind="audio_transcription",
            status="failed",
            tenant=tenant,
            source=source,
            started=started,
            timing={"bytes": len(data)},
            error="whisper-server timed out",
        )
        return JSONResponse(status_code=504, content={"detail": "whisper-server timed out"})
    except httpx.HTTPError as exc:
        await _record(
            run_id=run_id,
            model=model,
            provider="whisper-server",
            kind="audio_transcription",
            status="failed",
            tenant=tenant,
            source=source,
            started=started,
            timing={"bytes": len(data)},
            error=type(exc).__name__,
        )
        return JSONResponse(
            status_code=502,
            content={"detail": f"whisper-server unreachable: {type(exc).__name__}"},
        )

    await _record(
        run_id=run_id,
        model=model,
        provider="whisper-server",
        kind="audio_transcription",
        status="succeeded" if status_code < 400 else "failed",
        tenant=tenant,
        source=source,
        started=started,
        timing={"bytes": len(data), "language": language},
        error=None if status_code < 400 else f"HTTP {status_code}",
    )
    return Response(content=body, status_code=status_code, media_type=content_type)
