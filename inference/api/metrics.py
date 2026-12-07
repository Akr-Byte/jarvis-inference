from __future__ import annotations

from fastapi import Header, HTTPException
from fastapi.responses import PlainTextResponse

# Protocol v1 is required by the pinned Core release; these aliases keep the
from inference.api._common import router
from inference.api.auth import _auth, _bearer
from inference.metrics import render
from inference.runs import get_run, list_runs
from inference.runs import stats as run_stats


@router.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics(
    authorization: str | None = Header(default=None),
) -> PlainTextResponse:
    _auth(_bearer(authorization))
    return PlainTextResponse(render().decode())


@router.get("/runs")
async def runs(
    limit: int = 100,
    model: str | None = None,
    tenant: str | None = None,
    authorization: str | None = Header(default=None),
) -> object:
    _auth(_bearer(authorization))
    return {"items": list_runs(limit=limit, model=model, tenant=tenant)}


@router.get("/runs/{run_id}")
async def run_detail(run_id: str, authorization: str | None = Header(default=None)) -> object:
    _auth(_bearer(authorization))
    run = get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    return run


@router.get("/stats")
async def stats(authorization: str | None = Header(default=None)) -> object:
    _auth(_bearer(authorization))
    return run_stats()
