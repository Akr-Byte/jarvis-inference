from __future__ import annotations

from fastapi import Header, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse

# Protocol v1 is required by the pinned Core release; these aliases keep the
from inference.api._common import _attribution, _safe_attribution, router
from inference.api.auth import _auth, _bearer
from inference.metrics import render
from inference.runs import count_runs, get_run, list_runs
from inference.runs import stats as run_stats


@router.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics(
    request: Request,
    authorization: str | None = Header(default=None),
) -> PlainTextResponse:
    await _auth(_bearer(authorization), request)
    return PlainTextResponse(render().decode())


@router.get("/runs")
async def runs(
    request: Request,
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    model: str | None = None,
    tenant: str | None = None,
    kind: str | None = None,
    authorization: str | None = Header(default=None),
) -> object:
    await _auth(_bearer(authorization), request)
    # Tenant keys only ever see their own runs; operator/admin keys are
    # unscoped (state.tenant unset) and may filter by any tenant.
    caller_tenant = (
        _safe_attribution(getattr(request.state, "tenant", None)) or _attribution(request)[0]
    )
    effective_tenant = caller_tenant or tenant
    items = list_runs(limit=limit, model=model, tenant=effective_tenant, kind=kind, offset=offset)
    return {
        "items": items,
        "total": count_runs(model=model, tenant=effective_tenant, kind=kind),
        "limit": limit,
        "offset": offset,
    }


@router.get("/runs/{run_id}")
async def run_detail(
    run_id: str, request: Request, authorization: str | None = Header(default=None)
) -> object:
    tenant = await _auth(_bearer(authorization), request)
    run = get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    if tenant and _safe_attribution(run.get("tenant")) != tenant:
        # Tenant keys may only ever see their own runs (404, not 403: the
        # run's existence is not theirs to learn).
        raise HTTPException(status_code=404, detail="Run not found")
    return run


@router.get("/stats")
async def stats(request: Request, authorization: str | None = Header(default=None)) -> object:
    tenant = await _auth(_bearer(authorization), request)
    return run_stats(tenant=tenant)
