"""Unified asynchronous task API.

Clients submit one vendor-neutral task shape, then poll or cancel its durable
job identifier. Tenant ownership is enforced on every read/mutation.
"""
from __future__ import annotations

from fastapi import Header, HTTPException, Request

from inference.api._common import _source_from_user_agent, router
from inference.api.auth import _auth, _bearer
from inference.task_contracts import TaskRequest\nfrom inference.config import settings
from inference.task_jobs import task_manager


@router.post("/v1/tasks", status_code=202)
async def submit_task(request: Request, authorization: str | None = Header(default=None)):
    tenant = await _auth(_bearer(authorization), request)
    try:
        payload = await request.json()
        task = TaskRequest.model_validate(payload)
    except Exception as exc:
        raise HTTPException(422, "invalid task request") from exc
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
async def cancel_task(job_id: str, request: Request, authorization: str | None = Header(default=None)):
    tenant = await _auth(_bearer(authorization), request)
    job = task_manager.cancel(job_id, tenant)
    if job is None:
        raise HTTPException(404, "task not found")
    return job


@router.get("/v1/capabilities")
async def list_capabilities(request: Request, authorization: str | None = Header(default=None)):
    await _auth(_bearer(authorization), request)
    from inference.scheduler import scheduler
    registry = getattr(scheduler, "_registry", None)
    if registry is None:
        return {"providers": {}, "models": [{"id": settings.default_model, "capabilities": ["chat"]}]}
    return {
        "providers": scheduler.providers_status(),
        "models": [
            {"id": route.id, "provider": route.provider, "upstream_model": route.upstream_model,
             "capabilities": list(route.capabilities), "fallback": list(route.fallback)}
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
