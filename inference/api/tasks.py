"""Unified asynchronous task API.

Clients submit one vendor-neutral task shape, then poll or cancel its durable
job identifier. Tenant ownership is enforced on every read/mutation.
"""

from __future__ import annotations

import time
from urllib.parse import urlsplit

from fastapi import Header, HTTPException, Request

from inference.api._common import _source_from_user_agent, router
from inference.api.auth import _auth, _bearer, _require_admin
from inference.config import settings
from inference.scheduler import scheduler
from inference.task_contracts import TaskRequest
from inference.task_jobs import task_manager


def _validate_callback_url(url: str | None) -> None:
    if not url:
        return
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise HTTPException(422, "callback_url must be an HTTPS URL without credentials")


@router.post("/v1/tasks", status_code=202)
async def submit_task(request: Request, authorization: str | None = Header(default=None)):
    tenant = await _auth(_bearer(authorization), request)
    try:
        payload = await request.json()
        task = TaskRequest.model_validate(payload)
    except Exception as exc:
        raise HTTPException(422, "invalid task request") from exc
    _validate_callback_url(task.callback_url)
    source = _source_from_user_agent(request.headers.get("user-agent")) or "unknown"
    return task_manager.submit(task, tenant, source)


@router.get("/v1/tasks/{job_id}")
async def get_task(job_id: str, request: Request, authorization: str | None = Header(default=None)):
    tenant = await _auth(_bearer(authorization), request)
    job = task_manager.get(job_id, tenant)
    if job is None:
        raise HTTPException(404, "task not found")
    return job


@router.delete("/v1/tasks/{job_id}")
async def cancel_task(
    job_id: str, request: Request, authorization: str | None = Header(default=None)
):
    tenant = await _auth(_bearer(authorization), request)
    job = task_manager.cancel(job_id, tenant)
    if job is None:
        raise HTTPException(404, "task not found")
    return job


@router.get("/v1/capabilities")
async def list_capabilities(request: Request, authorization: str | None = Header(default=None)):
    await _auth(_bearer(authorization), request)
    registry = getattr(scheduler, "_registry", None)
    if registry is None:
        return {
            "providers": {},
            "models": [{"id": settings.default_model, "capabilities": ["chat"]}],
        }
    return {
        "providers": scheduler.providers_status(),
        "aliases": dict(registry.aliases),
        "models": [
            {
                "id": route.id,
                "provider": route.provider,
                "upstream_model": route.upstream_model,
                "capabilities": list(route.capabilities),
                "fallback": list(route.fallback),
            }
            for route in registry.routes.values()
        ],
    }


@router.get("/v1/benchmarks")
async def list_benchmarks(request: Request, authorization: str | None = Header(default=None)):
    tenant = await _auth(_bearer(authorization), request)
    from inference.model_selection import benchmark_summary

    return {"object": "list", "data": benchmark_summary(tenant=tenant)}


@router.get("/v1/usage/budget")
async def tenant_budget(request: Request, authorization: str | None = Header(default=None)):
    tenant = await _auth(_bearer(authorization), request)
    if tenant is None:
        raise HTTPException(403, "tenant budget is available only for tenant credentials")
    from inference.billing import budget_status

    return budget_status(tenant) or {"configured": False}


@router.post("/v1/benchmarks/run")
async def run_benchmarks(request: Request, authorization: str | None = Header(default=None)):
    _require_admin(request)
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(400, "invalid JSON body") from exc
    models = body.get("models") if isinstance(body, dict) else None
    registry = getattr(scheduler, "_registry", None)
    if models is None:
        models = (
            [route.id for route in registry.routes.values() if route.supports("chat")]
            if registry
            else [settings.default_model]
        )
    if (
        not isinstance(models, list)
        or not models
        or len(models) > 20
        or not all(isinstance(model, str) for model in models)
    ):
        raise HTTPException(400, "models must be a non-empty array of at most 20 model ids")
    results = []
    for model in models:
        started = time.perf_counter()
        try:
            response = await scheduler.chat(
                {
                    "model": model,
                    "stream": False,
                    "max_tokens": 64,
                    "messages": [{"role": "user", "content": "Reply with exactly: benchmark-ok"}],
                },
                source="admin-benchmark",
                allow_fallback=False,
            )
            results.append(
                {
                    "model": model,
                    "status": "succeeded",
                    "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                    "usage": response.get("usage", {}),
                }
            )
        except Exception as exc:
            results.append(
                {
                    "model": model,
                    "status": "failed",
                    "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                    "error": type(exc).__name__,
                }
            )
    return {"object": "benchmark_run", "data": results}
