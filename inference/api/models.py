from __future__ import annotations

import re
import uuid
from pathlib import Path

from fastapi import Header, Request
from fastapi.responses import JSONResponse

# Protocol v1 is required by the pinned Core release; these aliases keep the
from inference.api._common import (
    INFERENCE_PROTOCOL_VERSION,
    _attribution_headers,
    _correlation_id,
    _error_response,
    _request_id,
    _trace_headers,
    router,
)
from inference.api.auth import _auth, _bearer, _require_admin
from inference.config import settings
from inference.errors import InferenceError
from inference.errors import safe_exc_text as _safe_exc_text
from inference.llamacpp_runtime import runtime
from inference.model_registry import model_details, registry_status
from inference.models import model_manager
from inference.resources import status as resource_status
from inference.scheduler import scheduler


def _available_model_ids() -> set[str]:
    """Model ids currently reported as installed by their provider backends."""
    registry = scheduler.registry
    if registry is None:
        return set()
    ids: set[str] = set()
    for provider_runtime in registry.providers.values():
        if provider_runtime.cache_key:
            ids |= model_manager.available_models_for(provider_runtime.cache_key)
    return ids


def _route_available(route) -> bool:
    """Whether the route can currently serve requests.

    Passthrough service routes (sd-server, tts-server, whisper-server) have a
    placeholder backend catalog, so provider health decides. Other routes check
    the upstream model (or a fallback) against the last model-state refresh.
    """
    registry = scheduler.registry
    if registry is None:
        return True
    service_only = (
        route.supports("image_generation")
        or route.supports("video_generation")
        or (
            (route.supports("audio_speech") or route.supports("audio_transcription"))
            and not (route.supports("chat") or route.supports("embeddings"))
        )
    )
    if service_only:
        runtime = registry.provider(route.provider)
        return runtime is None or runtime.last_health is not False
    available = _available_model_ids()
    if route.upstream_model in available:
        return True
    return any(candidate in available for candidate in route.fallback)


@router.get("/v1/models", response_model=dict)
async def models(
    request: Request, authorization: str | None = Header(default=None)
) -> JSONResponse:
    await _auth(_bearer(authorization), request)
    request_id = _request_id(request)
    correlation_id = _correlation_id(request)
    routes = settings.model_routes
    data: list[dict[str, object]] = []
    if routes:
        for model_id, route in routes.items():
            ctx = route.context_length or settings.max_context_length
            data.append(
                {
                    "id": model_id,
                    "object": "model",
                    "owned_by": "jarvis-inference",
                    "capabilities": list(route.capabilities),
                    "sampling": dict(route.sampling),
                    "provider": route.provider,
                    "context_length": ctx,
                    "max_model_len": ctx,
                    "available": _route_available(route),
                }
            )
        for alias, target_id in settings.model_aliases.items():
            target = routes.get(target_id)
            if target is None:
                continue
            actx = target.context_length or settings.max_context_length
            data.append(
                {
                    "id": alias,
                    "object": "model",
                    "owned_by": "jarvis-inference",
                    "capabilities": list(target.capabilities),
                    "sampling": dict(target.sampling),
                    "provider": target.provider,
                    "alias_of": target_id,
                    "context_length": actx,
                    "max_model_len": actx,
                    "available": _route_available(target),
                }
            )
    else:
        for model in settings.models:
            data.append(
                {
                    "id": model,
                    "object": "model",
                    "owned_by": "jarvis-inference",
                    "capabilities": [
                        "chat",
                        "streaming",
                        "structured_output",
                        "tools",
                        "reasoning",
                    ],
                    "available": model in _available_model_ids(),
                }
            )
    headers = {
        **_trace_headers(request_id, correlation_id, request),
        **_attribution_headers(request),
    }
    return JSONResponse(content={"object": "list", "data": data}, headers=headers)


@router.get("/v1/capabilities", response_model=dict)
async def capabilities(
    request: Request,
    authorization: str | None = Header(default=None),
) -> JSONResponse:
    """Advertise the inference protocol and model capabilities."""
    await _auth(_bearer(authorization), request)
    request_id = _request_id(request)
    correlation_id = _correlation_id(request)
    routes = settings.model_routes
    models: list[dict[str, object]] = []
    if routes:
        for model_id, route in routes.items():
            ctx = route.context_length or settings.max_context_length
            models.append(
                {
                    "id": model_id,
                    "capabilities": list(route.capabilities),
                    "sampling": dict(route.sampling),
                    "provider": route.provider,
                    "context_length": ctx,
                    "max_model_len": ctx,
                }
            )
        for alias, target_id in settings.model_aliases.items():
            target = routes.get(target_id)
            if target is None:
                continue
            actx = target.context_length or settings.max_context_length
            models.append(
                {
                    "id": alias,
                    "capabilities": list(target.capabilities),
                    "sampling": dict(target.sampling),
                    "provider": target.provider,
                    "alias_of": target_id,
                    "context_length": actx,
                    "max_model_len": actx,
                }
            )
        embeddings_enabled = bool(settings.embedding_models)
    else:
        for model in settings.models:
            models.append(
                {
                    "id": model,
                    "capabilities": [
                        "chat",
                        "streaming",
                        "structured_output",
                        "tools",
                        "reasoning",
                    ],
                }
            )
        embeddings_enabled = scheduler.backend.name == "ollama" or (
            settings.llamacpp_embeddings
            and (not settings.llamacpp_managed or runtime.capabilities()["embeddings"] is True)
        )
        if embeddings_enabled:
            models.append(
                {
                    "id": settings.default_embedding_model,
                    "capabilities": ["embeddings"],
                }
            )
    features = [
        "chat",
        "streaming",
        "model_catalog",
        "request_ids",
        "structured_output",
        "tools",
        "reasoning",
        "tool_choice",
        "json_schema",
        "grammar",
    ]
    if embeddings_enabled:
        features.append("embeddings")
    if routes:
        features.append("provider_routing")
    payload = {
        "protocol": {
            "kind": "inference",
            "current": INFERENCE_PROTOCOL_VERSION,
            "min_client": 1,
            "max_client": 1,
        },
        "service": "jarvis-inference",
        "features": features + ["correlation_id", "protocol_header"],
        "limitations": [
            "frontier params (n/logprobs/logit_bias/presence/frequency) are implemented "
            "and forwarded; honoring depends on the backend build",
            "structured output validation + one self-repair retry is applied "
            "for non-streaming and buffered-streaming response_format "
            "json_object/json_schema; structured streaming responses are buffered "
            "and emitted after validation",
        ],
        "models": models,
        "providers": sorted(scheduler.providers_status()),
        "aliases": dict(settings.model_aliases),
        "model_roles": settings.model_roles,
        "workloads": settings.workload_defaults,
        "routing_policies": [
            "local_only",
            "local_first",
            "free_first",
            "lowest_cost",
            "quality_first",
            "hosted_only",
            "premium_allowed",
            "automatic",
        ],
        "limits": {
            "max_concurrent_requests": settings.max_concurrent_requests,
            "max_queue_size": settings.max_queue_size,
            "queue_timeout_seconds": settings.queue_timeout_seconds,
            "chat_timeout_seconds": settings.chat_timeout_seconds,
            "stream_timeout_seconds": settings.stream_timeout_seconds,
            "embedding_timeout_seconds": settings.embedding_timeout_seconds,
            "ocr_timeout_seconds": settings.ocr_timeout_seconds,
            "ocr_max_upload_mib": settings.ocr_max_upload_mib,
            "sd_timeout_seconds": settings.sd_timeout_seconds,
            "tts_timeout_seconds": settings.tts_timeout_seconds,
            "whisper_timeout_seconds": settings.whisper_timeout_seconds,
        },
    }
    headers = {
        **_trace_headers(request_id, correlation_id, request),
        **_attribution_headers(request),
    }
    return JSONResponse(content=payload, headers=headers)


@router.get("/v1/providers")
async def providers(
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, object]:
    """Authenticated provider health, circuit and routing status (admin)."""
    await _auth(_bearer(authorization), request)
    _require_admin(request)
    reg = scheduler.registry
    provider_rows = scheduler.providers_status()
    # Enrich with local/hosted classification and non-secret config metadata.
    for name, row in provider_rows.items():
        runtime = reg.provider(name) if reg is not None else None
        ptype = runtime.config.type if runtime is not None else row.get("type")
        row["local"] = ptype in {
            "llamacpp",
            "ik_llamacpp",
            "ollama",
            "local",
            "sd",
            "tts",
            "whisper",
            "local_video",
        }
        row["kind"] = (
            getattr(runtime.config, "kind", ptype) if runtime is not None else row.get("type")
        )
    return {
        "providers": provider_rows,
        "models": {
            model_id: {
                "provider": route.provider,
                "upstream_model": route.upstream_model,
                "capabilities": list(route.capabilities),
                "sampling": dict(route.sampling),
                "fallback": list(route.fallback),
                "context_length": route.context_length,
                "pricing": {
                    "input_cost_per_million_tokens": route.input_cost_per_million_tokens,
                    "output_cost_per_million_tokens": route.output_cost_per_million_tokens,
                    "image_cost_usd": route.image_cost_usd,
                    "video_cost_per_second_usd": route.video_cost_per_second_usd,
                    "audio_cost_per_second_usd": route.audio_cost_per_second_usd,
                },
            }
            for model_id, route in settings.model_routes.items()
        },
    }


@router.get("/v1/model-roles")
async def model_roles(
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, object]:
    """Three-category model roles and workload defaults (no credentials)."""
    await _auth(_bearer(authorization), request)
    return {
        "roles": settings.model_roles,
        "workloads": settings.workload_defaults,
        "policies": [
            "local_only",
            "local_first",
            "free_first",
            "lowest_cost",
            "quality_first",
            "hosted_only",
            "premium_allowed",
            "automatic",
        ],
    }


@router.post("/v1/routing/resolve")
async def routing_resolve(
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, object]:
    """Resolve role/workload/policy to a model selection (no execution)."""
    await _auth(_bearer(authorization), request)
    try:
        body = (
            await request.json()
            if request.headers.get("content-type", "").startswith("application/json")
            else {}
        )
    except Exception:
        return _error_response(
            InferenceError("VALIDATION_ERROR", "invalid JSON body", False, 400),
            _request_id(request),
            _correlation_id(request),
            request,
        )
    if not isinstance(body, dict):
        body = {}
    from inference.routing import resolve_model_for_request

    model, policy, role, workload = resolve_model_for_request(
        model=body.get("model"),
        role=body.get("model_role") or body.get("role"),
        workload=body.get("workload"),
        policy=body.get("routing_policy") or body.get("policy"),
    )
    selected = model or settings.default_model
    provider = None
    local = None
    reg = scheduler.registry
    if reg is not None:
        route = reg.route(selected)
        if route is not None:
            provider = route.provider
            runtime = reg.provider(route.provider)
            if runtime is not None:
                local = runtime.config.type in {
                    "llamacpp",
                    "ik_llamacpp",
                    "ollama",
                    "local",
                    "sd",
                    "tts",
                    "whisper",
                    "local_video",
                }
    else:
        local = True
    return {
        "decision": {
            "requested_model": body.get("model"),
            "requested_role": body.get("model_role") or body.get("role"),
            "workload": body.get("workload"),
            "policy": policy,
            "selected_model": selected,
            "selected_provider": provider,
            "local": local,
            "reason": "explicit_model"
            if body.get("model")
            else (
                "role_or_workload"
                if (body.get("model_role") or body.get("role") or body.get("workload"))
                else "legacy_default"
            ),
        }
    }


@router.get("/v1/inference/status")
async def inference_status(
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, object]:
    await _auth(_bearer(authorization), request)
    _require_admin(request)
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as package_version

    try:
        ver = package_version("jarvis-inference")
    except PackageNotFoundError:
        try:
            from inference import __version__

            ver = __version__
        except Exception:
            ver = "0.0.0.dev0"
    import asyncio

    return {
        "service": {"name": "jarvis-inference", "version": ver},
        "runtime": await asyncio.to_thread(scheduler.status),
        "engine_runtime": await asyncio.to_thread(runtime.status),
        "model_registry": await asyncio.to_thread(registry_status),
        "resources": await asyncio.to_thread(resource_status),
        "providers": scheduler.providers_status(),
    }


@router.get("/v1/runtime/status")
async def runtime_status(
    request: Request, authorization: str | None = Header(default=None)
) -> dict[str, object]:
    await _auth(_bearer(authorization), request)
    _require_admin(request)
    import asyncio

    return {
        "runtime": await asyncio.to_thread(runtime.status),
        "scheduler": await asyncio.to_thread(scheduler.status),
        "providers": scheduler.providers_status(),
    }


@router.get("/v1/runtime/capabilities")
async def runtime_capabilities(
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, object]:
    await _auth(_bearer(authorization), request)
    _require_admin(request)
    return runtime.capabilities()


@router.get("/v1/model-registry")
async def model_registry_status(
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, object]:
    await _auth(_bearer(authorization), request)
    _require_admin(request)
    import asyncio

    return await asyncio.to_thread(registry_status)


@router.get("/v1/models/{model_id}")
async def model_metadata(
    model_id: str, request: Request, authorization: str | None = Header(default=None)
) -> object:
    await _auth(_bearer(authorization), request)
    import asyncio

    resolved_id = settings.model_aliases.get(model_id, model_id)
    details = await asyncio.to_thread(model_details, resolved_id)
    if details is not None and resolved_id != model_id:
        details = {**details, "id": model_id, "alias_of": resolved_id}
    if details is None:
        return _error_response(
            InferenceError("UNKNOWN_MODEL", f"Unknown model '{model_id}'", False, 404),
            _request_id(request),
            _correlation_id(request),
            request,
        )
    return details


@router.get("/v1/models/{model_id}/status")
async def model_runtime_status(
    model_id: str, request: Request, authorization: str | None = Header(default=None)
) -> object:
    await _auth(_bearer(authorization), request)
    import asyncio

    resolved_id = settings.model_aliases.get(model_id, model_id)
    details = await asyncio.to_thread(model_details, resolved_id)
    if details is not None and resolved_id != model_id:
        details = {**details, "id": model_id, "alias_of": resolved_id}
    if details is None:
        return _error_response(
            InferenceError("UNKNOWN_MODEL", f"Unknown model '{model_id}'", False, 404),
            _request_id(request),
            _correlation_id(request),
            request,
        )
    return {
        key: details[key]
        for key in ("id", "registered", "available", "loaded", "accepting_requests", "enabled")
    }


async def _model_lifecycle(model_id: str, load: bool, request: Request | None = None) -> object:
    def _lifecycle_error(code: str, message: str, status: int, retryable: bool = False):
        return _error_response(
            InferenceError(code, message, retryable, status),
            _request_id(request) if request is not None else f"req-{uuid.uuid4().hex}",
            _correlation_id(request) if request is not None else None,
            request,
        )

    _require_admin(request)  # model lifecycle is an admin operation
    model_id = settings.model_aliases.get(model_id, model_id)
    details = model_details(model_id)
    if details is None or not details["registered"]:
        return _lifecycle_error("UNKNOWN_MODEL", f"Model '{model_id}' is not registered", 404)
    if not settings.llamacpp_managed:
        return _lifecycle_error(
            "LIFECYCLE_UNSUPPORTED",
            "Model lifecycle control requires managed llama.cpp mode",
            409,
        )
    configured_ids = set(settings.llamacpp_model_map)
    default_id = settings.llamacpp_alias or Path(settings.llamacpp_model).expanduser().stem
    default_id = re.sub(r"-\d{5}-of-\d{5}$", "", default_id)
    if model_id != default_id and model_id not in configured_ids:
        return _lifecycle_error(
            "MODEL_PROFILE_UNAVAILABLE",
            "This model has no configured managed runtime profile",
            409,
        )
    if not scheduler.begin_runtime_maintenance():
        return _lifecycle_error(
            "MODEL_BUSY",
            "Wait for active and queued requests to finish before changing runtime state",
            409,
        )
    if load:
        # Pre-flight the target profile before unloading the working model: a
        # missing or unreadable GGUF must not cause avoidable downtime.
        target = settings.llamacpp_model_map.get(model_id)
        if target is None and model_id == default_id:
            target = settings.llamacpp_model
        target_path = Path(target).expanduser() if target else None
        if target_path is None or not target_path.is_file():
            scheduler.end_runtime_maintenance()
            return _lifecycle_error(
                "MODEL_FILE_MISSING",
                f"The configured GGUF for '{model_id}' is missing or not a file; "
                "the current model was left loaded",
                409,
            )
        try:
            runtime.preflight_model(model_id)
        except (RuntimeError, OSError) as exc:
            scheduler.end_runtime_maintenance()
            return _lifecycle_error(
                "MODEL_PREFLIGHT_FAILED",
                _safe_exc_text(exc),
                409,
            )
    try:
        if load:
            current_id = runtime.active_model_id
            if runtime.process and runtime.process.returncode is None and current_id != model_id:
                await runtime.stop()
                if current_id:
                    model_manager.record_unloaded(current_id)
            await runtime.start(model_id)
            await model_manager.refresh(scheduler.backend, force=True)
            return {"id": model_id, "loaded": True, "runtime": runtime.status()}
        if runtime.active_model_id != model_id:
            return _lifecycle_error(
                "MODEL_NOT_LOADED",
                "The requested model is not the active runtime model",
                409,
            )
        await runtime.stop()
        model_manager.record_unloaded(model_id)
        return {"id": model_id, "loaded": False, "runtime": runtime.status()}
    except (RuntimeError, OSError) as exc:
        return _lifecycle_error(
            "RUNTIME_LIFECYCLE_FAILED", _safe_exc_text(exc), 503, retryable=True
        )
    finally:
        scheduler.end_runtime_maintenance()


@router.post("/v1/models/{model_id}/load")
async def load_model(
    model_id: str, request: Request, authorization: str | None = Header(default=None)
) -> object:
    await _auth(_bearer(authorization), request)
    return await _model_lifecycle(model_id, load=True, request=request)


@router.post("/v1/models/{model_id}/unload")
async def unload_model(
    model_id: str, request: Request, authorization: str | None = Header(default=None)
) -> object:
    await _auth(_bearer(authorization), request)
    return await _model_lifecycle(model_id, load=False, request=request)
