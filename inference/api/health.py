from __future__ import annotations

from fastapi.responses import JSONResponse

# Protocol v1 is required by the pinned Core release; these aliases keep the
from inference.api._common import router
from inference.config import settings
from inference.scheduler import scheduler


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
