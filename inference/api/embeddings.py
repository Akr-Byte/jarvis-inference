from __future__ import annotations

import time

from fastapi import Header, Request
from fastapi.responses import JSONResponse

# Protocol v1 is required by the pinned Core release; these aliases keep the
from inference.api._common import (
    _accepts_kwarg,
    _attribution,
    _attribution_headers,
    _await_until_disconnect,
    _ClientDisconnected,
    _correlation_id,
    _encode_embedding,
    _error_response,
    _request_id,
    _request_source,
    _safe_attribution,
    _trace_headers,
    router,
)
from inference.api.auth import _auth, _bearer
from inference.config import settings
from inference.errors import InferenceError
from inference.runs import arecord_run
from inference.scheduler import scheduler
from inference.schemas import EmbeddingRequest


@router.post("/v1/embeddings")
async def embeddings(
    payload: EmbeddingRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> JSONResponse:
    await _auth(_bearer(authorization), request)
    request_id = _request_id(request)
    correlation_id = _correlation_id(request)
    model = payload.model or settings.default_embedding_model
    inputs = [payload.input] if isinstance(payload.input, str) else payload.input
    started = time.perf_counter()
    tenant = _safe_attribution(getattr(request.state, "tenant", None)) or _attribution(request)[0]
    actor = _attribution(request)[1]
    source = _request_source(request)
    try:
        _emb_kwargs: dict[str, object] = {}
        if _accepts_kwarg(scheduler.embeddings, "source"):
            _emb_kwargs["source"] = source
        if _accepts_kwarg(scheduler.embeddings, "tenant"):
            _emb_kwargs["tenant"] = tenant
        if _accepts_kwarg(scheduler.embeddings, "actor"):
            _emb_kwargs["actor"] = actor
        vectors = await _await_until_disconnect(
            request,
            scheduler.embeddings(
                model,
                inputs,
                request_id=request_id,
                **_emb_kwargs,  # type: ignore[arg-type]
            ),
        )
    except _ClientDisconnected:
        try:
            await arecord_run(
                {
                    "run_id": request_id,
                    "request_id": request_id,
                    "model": model,
                    "provider": "",
                    "status": "cancelled",
                    "kind": "embeddings",
                    "stream": False,
                    "latency_ms": int((time.perf_counter() - started) * 1000),
                    "source": source,
                    "tenant": tenant,
                    "actor": actor,
                    "error_code": "CLIENT_DISCONNECTED",
                }
            )
        except Exception:
            pass
        return JSONResponse(
            status_code=499,
            content={
                "error": {
                    "code": "CLIENT_DISCONNECTED",
                    "message": "client disconnected; request cancelled",
                    "retryable": False,
                    "request_id": request_id,
                }
            },
            headers=_trace_headers(request_id, correlation_id, request),
        )
    except InferenceError as exc:
        return _error_response(exc, request_id, correlation_id, request)
    estimated_tokens = max(1, (sum(len(str(item)) for item in inputs) + 2 * len(inputs)) // 3)
    headers = {
        **_trace_headers(request_id, correlation_id, request),
        **_attribution_headers(request),
    }
    return JSONResponse(
        content={
            "object": "list",
            "data": [
                {
                    "object": "embedding",
                    "embedding": _encode_embedding(vector, payload.encoding_format or "float"),
                    "index": index,
                }
                for index, vector in enumerate(vectors)
            ],
            "model": model,
            "usage": {
                "prompt_tokens": estimated_tokens,
                "total_tokens": estimated_tokens,
                "prompt_tokens_estimated": True,
            },
        },
        headers=headers,
    )
