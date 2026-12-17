from __future__ import annotations

import asyncio
import time

from fastapi.responses import JSONResponse

# Protocol v1 is required by the pinned Core release; these aliases keep the
from inference.api._common import router
from inference.config import settings
from inference.scheduler import scheduler

# /ready is unauthenticated and performs provider health probes plus a model
# refresh; a short cache keeps a flood from loading the backends. 0 disables it.
_READY_CACHE: tuple[float, dict, int] | None = None
_READY_LOCK = asyncio.Lock()


def reset_ready_cache() -> None:
    global _READY_CACHE
    _READY_CACHE = None


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "jarvis-inference"}


async def _compute_ready() -> tuple[dict, int]:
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
    return body, 200 if readiness["ready"] else 503


@router.get("/ready")
async def ready() -> JSONResponse:
    global _READY_CACHE
    cached = _READY_CACHE
    if cached is not None and cached[0] > time.monotonic():
        return JSONResponse(content=cached[1], status_code=cached[2])
    async with _READY_LOCK:
        cached = _READY_CACHE
        if cached is not None and cached[0] > time.monotonic():
            return JSONResponse(content=cached[1], status_code=cached[2])
        body, status_code = await _compute_ready()
        ttl = float(getattr(settings, "ready_cache_seconds", 0.0) or 0.0)
        if ttl > 0:
            _READY_CACHE = (time.monotonic() + ttl, body, status_code)
        return JSONResponse(content=body, status_code=status_code)
