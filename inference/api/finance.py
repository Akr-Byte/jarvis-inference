"""Deterministic FINANCE helper surfaces (upstream table extraction)."""

from __future__ import annotations

from fastapi import Header, Request
from fastapi.responses import JSONResponse

from inference.api._common import (
    _attribution_headers,
    _correlation_id,
    _error_response,
    _request_id,
    _trace_headers,
    router,
)
from inference.api.auth import _auth, _bearer
from inference.errors import InferenceError
from inference.finance_tables import parse_financial_tables, to_extraction_schema


@router.post("/v1/finance/tables/parse")
async def parse_finance_tables(
    request: Request,
    authorization: str | None = Header(default=None),
) -> object:
    """Deterministically parse supplied tables before/alongside model extraction."""
    await _auth(_bearer(authorization), request)
    request_id = _request_id(request)
    correlation_id = _correlation_id(request)
    headers = {
        **_trace_headers(request_id, correlation_id, request),
        **_attribution_headers(request),
    }
    try:
        body = await request.json()
    except Exception:
        return _error_response(
            InferenceError("VALIDATION_ERROR", "invalid JSON body", False, 400),
            request_id,
            correlation_id,
            request,
        )
    if not isinstance(body, dict):
        return _error_response(
            InferenceError("VALIDATION_ERROR", "request body must be an object", False, 400),
            request_id,
            correlation_id,
            request,
        )
    text = body.get("text")
    if not isinstance(text, str) or not text.strip():
        return _error_response(
            InferenceError("VALIDATION_ERROR", "text must be a non-empty string", False, 400),
            request_id,
            correlation_id,
            request,
        )
    default_source = body.get("source")
    if default_source is not None and not isinstance(default_source, str):
        return _error_response(
            InferenceError("VALIDATION_ERROR", "source must be a string", False, 400),
            request_id,
            correlation_id,
            request,
        )
    parsed = parse_financial_tables(text, default_source=default_source)
    return JSONResponse(
        content={
            "object": "financial_table_extraction",
            "deterministic": True,
            "extraction": to_extraction_schema(parsed),
            "tables": parsed["tables"],
        },
        headers=headers,
    )
