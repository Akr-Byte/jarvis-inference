"""Per-model USD estimation and per-tenant spend reservations."""

from __future__ import annotations

import json
import os
import threading
from typing import Any

from inference.errors import InferenceError
from inference.task_contracts import TaskRequest

_MEMORY_BUDGETS: dict[str, dict[str, float]] = {}
_MEMORY_RESERVATIONS: dict[str, tuple[str, float]] = {}
_BUDGET_LOCK = threading.Lock()


def _safe_int(value: Any, default: int = 0) -> int:
    """int() coercion that never raises on client-controlled usage fields."""
    if isinstance(value, bool):
        return default
    try:
        return int(float(value))  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return default


def _safe_num(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float(default)


def _tenant_limits() -> dict[str, float]:
    raw = os.getenv("INFERENCE_TENANT_BUDGET_USD", "")
    result = {}
    for item in raw.split(","):
        if "=" not in item:
            continue
        tenant, value = item.split("=", 1)
        try:
            amount = float(value)
        except ValueError:
            continue
        if tenant.strip() and amount >= 0:
            result[tenant.strip()] = amount
    return result


def estimate_cost(
    request: TaskRequest, model: str | None, result: dict[str, Any] | None = None
) -> float | None:
    from inference.scheduler import scheduler

    registry = getattr(scheduler, "_registry", None)
    if request.kind == "batch":
        steps = request.input.get("steps") or []
        total = 0.0
        for step in steps:
            if not isinstance(step, dict) or step.get("kind") not in {
                "chat",
                "vision",
                "embedding",
                "image_generation",
                "image_editing",
                "video_generation",
                "text_to_video",
                "image_to_video",
                "audio_speech",
                "audio_transcription",
                "ocr",
                "reranking",
            }:
                return None
            child = TaskRequest(
                kind=step["kind"],
                model=step.get("model") or model,
                input=step.get("input") or {},
                constraints=request.constraints,
            )
            child_model = child.model
            if child_model is None and registry is not None:
                from inference.task_jobs import _route_task_model

                child_model = _route_task_model(child)
            estimate = estimate_cost(child, child_model)
            if estimate is None:
                return None
            total += estimate
        if result and isinstance(result.get("usage"), dict):
            actual = result["usage"].get("billed_cost_usd")
            if actual is not None:
                return float(actual)
        return total
    route = registry.route(model) if registry is not None and model else None
    runtime = (
        registry.provider(route.provider) if registry is not None and route is not None else None
    )
    if runtime is not None and runtime.config.type in {
        "llamacpp",
        "ik_llamacpp",
        "ollama",
        "local",
        "sd",
        "tts",
        "whisper",
        "local_video",
    }:
        return 0.0
    if route is None:
        return 0.0 if registry is None else None
    result_dict: dict[str, Any] = result if isinstance(result, dict) else {}
    _raw_usage = result_dict.get("usage")
    usage: dict[str, Any] = _raw_usage if isinstance(_raw_usage, dict) else {}
    if request.kind == "embedding":
        if route.input_cost_per_million_tokens is None:
            return None
        source = json.dumps(request.input, ensure_ascii=False)
        input_tokens = _safe_int(
            usage.get("prompt_tokens") or usage.get("input_tokens") or max(1, len(source) // 3)
        )
        return input_tokens * route.input_cost_per_million_tokens / 1_000_000
    if request.kind in {"chat", "vision", "ocr", "reranking"}:
        source = json.dumps(request.input, ensure_ascii=False)
        input_tokens = _safe_int(
            usage.get("prompt_tokens") or usage.get("input_tokens") or max(1, len(source) // 3)
        )
        output_tokens = _safe_int(
            usage.get("completion_tokens")
            or usage.get("output_tokens")
            or request.input.get("max_tokens")
            or 1024
        )
        if (
            route.input_cost_per_million_tokens is None
            or route.output_cost_per_million_tokens is None
        ):
            return None
        return (
            input_tokens * route.input_cost_per_million_tokens / 1_000_000
            + output_tokens * route.output_cost_per_million_tokens / 1_000_000
        )
    if request.kind in {"image_generation", "image_editing"}:
        if route.image_cost_usd is None:
            return None
        return route.image_cost_usd * max(1, _safe_int(request.input.get("n") or 1, 1))
    if request.kind in {"video_generation", "text_to_video", "image_to_video"}:
        if route.video_cost_per_second_usd is None:
            return None
        settings = request.input.get("settings") or {}
        seconds = _safe_num(settings.get("duration") or request.input.get("duration") or 5, 5.0)
        return route.video_cost_per_second_usd * seconds
    if request.kind in {"audio_speech", "audio_transcription"}:
        if route.audio_cost_per_second_usd is None:
            return None
        # Prefer measured audio from the result (usage/result audio_seconds);
        # the client-supplied duration alone let hosted TTS/STT settle at 0.
        seconds = _safe_num(
            usage.get("audio_seconds")
            or result_dict.get("audio_seconds")
            or request.input.get("duration_seconds")
            or 0
        )
        return route.audio_cost_per_second_usd * seconds
    return 0.0


def reserve(
    tenant: str | None, task_id: str, request: TaskRequest, model: str | None
) -> float | None:
    estimate = estimate_cost(request, model)
    cap = request.constraints.max_cost_usd
    if cap is not None and estimate is None:
        raise InferenceError(
            "COST_ESTIMATE_UNAVAILABLE",
            "Configure model pricing before setting max_cost_usd",
            False,
            400,
        )
    if cap is not None and estimate is not None and estimate > cap:
        raise InferenceError(
            "COST_LIMIT_EXCEEDED", "Estimated task cost exceeds max_cost_usd", False, 400
        )
    limits = _tenant_limits()
    limit = limits.get(tenant or "")
    if limit is None and cap is None:
        return estimate
    amount = estimate if estimate is not None else cap
    if amount is None:
        raise InferenceError(
            "COST_ESTIMATE_UNAVAILABLE",
            "Configure model pricing before applying a spend limit",
            False,
            400,
        )
    if cap is not None:
        amount = min(amount, cap)
    if tenant is not None and limit is not None:
        from inference.shared_store import get_shared_store

        store = get_shared_store()
        if store is not None:
            allowed = store.reserve_budget(tenant, task_id, amount, limit)
        else:
            with _BUDGET_LOCK:
                state = _MEMORY_BUDGETS.setdefault(
                    tenant, {"spent": 0.0, "reserved": 0.0, "limit": limit}
                )
                allowed = state["spent"] + state["reserved"] + amount <= limit
                if allowed:
                    state["reserved"] += amount
                    _MEMORY_RESERVATIONS[task_id] = (tenant, amount)
        if not allowed:
            raise InferenceError(
                "TENANT_BUDGET_EXCEEDED", "Tenant USD budget would be exceeded", False, 429
            )
    return amount


def settle(tenant: str | None, task_id: str, actual: float | None) -> None:
    amount = max(0.0, actual or 0.0)
    from inference.shared_store import get_shared_store

    store = get_shared_store()
    if store is not None:
        store.settle_budget(task_id, amount)
        return
    with _BUDGET_LOCK:
        reservation = _MEMORY_RESERVATIONS.pop(task_id, None)
        if reservation:
            owner, reserved = reservation
            state = _MEMORY_BUDGETS.setdefault(owner, {"spent": 0.0, "reserved": 0.0, "limit": 0.0})
            state["reserved"] = max(0.0, state["reserved"] - reserved)
            state["spent"] += amount


def budget_status(tenant: str | None) -> dict[str, float] | None:
    if not tenant:
        return None
    from inference.shared_store import get_shared_store

    store = get_shared_store()
    state = store.kv_get(f"budget:{tenant}") if store is not None else _MEMORY_BUDGETS.get(tenant)
    if not isinstance(state, dict):
        limit = _tenant_limits().get(tenant)
        return (
            {"limit_usd": limit, "spent_usd": 0.0, "reserved_usd": 0.0}
            if limit is not None
            else None
        )
    limit = float(state.get("limit", 0))
    spent = float(state.get("spent", 0))
    reserved = float(state.get("reserved", 0))
    return {
        "limit_usd": limit,
        "spent_usd": spent,
        "reserved_usd": reserved,
        "available_usd": max(0.0, limit - spent - reserved),
    }
