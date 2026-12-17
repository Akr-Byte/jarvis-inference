from __future__ import annotations

from fastapi import Header, Request
from fastapi.responses import JSONResponse

# Protocol v1 is required by the pinned Core release; these aliases keep the
from inference.api._common import (
    _accepts_kwarg,
    _attribution_headers,
    _await_until_disconnect,
    _ClientDisconnected,
    _correlation_id,
    _encode_embedding,
    _error_response,
    _request_id,
    _request_source,
    _trace_headers,
    router,
)
from inference.api.auth import _auth, _bearer
from inference.config import settings
from inference.errors import InferenceError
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
    try:
        vectors = await _await_until_disconnect(
            request,
            scheduler.embeddings(
                model,
                inputs,
                request_id=request_id,
                **(
                    {"source": _request_source(request)}
                    if _accepts_kwarg(scheduler.embeddings, "source")
                    else {}
                ),
            ),
        )
    except _ClientDisconnected:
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
