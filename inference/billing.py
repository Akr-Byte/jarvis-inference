"""Per-model USD estimation and per-tenant spend reservations."""

from __future__ import annotations

import json
import math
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
    if isinstance(value, bool) or value is None:
        return float(default)
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(default)
    return number if math.isfinite(number) else float(default)


def _require_nonnegative(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise InferenceError(
            "INVALID_TASK_INPUT", f"{label} must be a finite non-negative number", False, 400
        )
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InferenceError(
            "INVALID_TASK_INPUT", f"{label} must be a finite non-negative number", False, 400
        ) from exc
    if not math.isfinite(number) or number < 0:
        raise InferenceError(
            "INVALID_TASK_INPUT", f"{label} must be a finite non-negative number", False, 400
        )
    return number


def _usage_value(usage: dict[str, Any], *keys: str) -> Any:
    """Return the first present key's value, preserving a legitimate zero."""
    for key in keys:
        if key in usage and usage.get(key) is not None:
            return usage.get(key)
    return None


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
        if tenant.strip() and math.isfinite(amount) and amount >= 0:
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
            explicit_child_model = step.get("model") or (model if model else None)
            child = TaskRequest(
                kind=step["kind"],
                model=explicit_child_model,
                input=step.get("input") or {},
                constraints=request.constraints.model_copy(),
            )
            child_model = child.model
            if not child_model and registry is not None:
                from inference.task_jobs import _route_task_model

                child_model = _route_task_model(child)
            estimate = estimate_cost(child, child_model)
            if estimate is None:
                return None
            total += estimate
        if result and isinstance(result.get("usage"), dict):
            actual = result["usage"].get("billed_cost_usd")
            if actual is not None:
                return _require_nonnegative(actual, "billed_cost_usd")
            if result.get("cost_known") is False:
                return None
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
        raw_prompt = _usage_value(usage, "prompt_tokens", "input_tokens")
        input_tokens = (
            max(0, _safe_int(raw_prompt)) if raw_prompt is not None else max(1, len(source) // 3)
        )
        return input_tokens * route.input_cost_per_million_tokens / 1_000_000
    if request.kind in {"chat", "vision", "ocr", "reranking"}:
        source = json.dumps(request.input, ensure_ascii=False)
        raw_prompt = _usage_value(usage, "prompt_tokens", "input_tokens")
        input_tokens = (
            max(0, _safe_int(raw_prompt)) if raw_prompt is not None else max(1, len(source) // 3)
        )
        raw_completion = _usage_value(usage, "completion_tokens", "output_tokens")
        if raw_completion is not None:
            output_tokens = max(0, _safe_int(raw_completion))
        elif request.input.get("max_tokens") is not None:
            output_tokens = int(_require_nonnegative(request.input["max_tokens"], "max_tokens"))
        else:
            output_tokens = 1024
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
        inner = request.input.get("settings")
        inner_dict = inner if isinstance(inner, dict) else {}
        raw_seconds = inner_dict.get("duration")
        if raw_seconds is None:
            raw_seconds = request.input.get("duration")
        seconds = 5.0 if raw_seconds is None else _require_nonnegative(raw_seconds, "duration")
        return route.video_cost_per_second_usd * seconds
    if request.kind in {"audio_speech", "audio_transcription"}:
        if route.audio_cost_per_second_usd is None:
            return None
        # Prefer measured audio from the result (usage/result audio_seconds),
        # preserving an explicit 0; fall back to client duration only if absent.
        raw_audio = _usage_value(usage, "audio_seconds")
        if raw_audio is None:
            raw_audio = _usage_value(result_dict, "audio_seconds")
        if raw_audio is None:
            raw_audio = request.input.get("duration_seconds")
        seconds = 0.0 if raw_audio is None else _require_nonnegative(raw_audio, "audio_seconds")
        return route.audio_cost_per_second_usd * seconds
    return 0.0


def reserve(
    tenant: str | None, task_id: str, request: TaskRequest, model: str | None
) -> float | None:
    estimate = estimate_cost(request, model)
    if estimate is not None:
        estimate = _require_nonnegative(estimate, "estimated_cost_usd")
    cap = request.constraints.max_cost_usd
    if cap is not None:
        cap = _require_nonnegative(cap, "max_cost_usd")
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
                existing = _MEMORY_RESERVATIONS.get(task_id)
                if existing is not None:
                    return existing[1]
                state = _MEMORY_BUDGETS.setdefault(
                    tenant, {"spent": 0.0, "reserved": 0.0, "limit": limit}
                )
                state["limit"] = limit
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
    amount = _safe_num(actual, 0.0)
    amount = max(0.0, amount)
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
    with _BUDGET_LOCK:
        raw_state = (
            store.kv_get(f"budget:{tenant}") if store is not None else _MEMORY_BUDGETS.get(tenant)
        )
        state = dict(raw_state) if isinstance(raw_state, dict) else None
    if state is None:
        limit = _tenant_limits().get(tenant)
        return (
            {"limit_usd": limit, "spent_usd": 0.0, "reserved_usd": 0.0}
            if limit is not None
            else None
        )
    limit = _safe_num(state.get("limit", 0))
    spent = _safe_num(state.get("spent", 0))
    reserved = _safe_num(state.get("reserved", 0))
    return {
        "limit_usd": limit,
        "spent_usd": spent,
        "reserved_usd": reserved,
        "available_usd": max(0.0, limit - spent - reserved),
    }
