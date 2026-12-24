"""Unified asynchronous task API.

Clients submit one vendor-neutral task shape, then poll or cancel its durable
job identifier. Tenant ownership is enforced on every read/mutation.
"""
from __future__ import annotations

from fastapi import Header, HTTPException, Request

from inference.api._common import _source_from_user_agent, router
from inference.api.auth import _auth, _bearer
from inference.task_contracts import TaskRequest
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
