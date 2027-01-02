"""Historical benchmark scoring and capability-aware automatic model selection."""

from __future__ import annotations

from collections import defaultdict
from statistics import median
from typing import Any

from inference.config import settings
from inference.runs import list_runs
from inference.scheduler import scheduler


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100) * (len(ordered) - 1)))))
    return ordered[idx]


def _summarize_samples(
    model: str, samples: list[dict[str, Any]], kind: str | None = None
) -> dict[str, Any]:
    successful = [row for row in samples if row.get("status") == "succeeded"]
    latencies = [float(row.get("latency_ms") or 0) for row in successful if row.get("latency_ms")]
    rates = [
        float(row.get("tokens_per_second") or 0)
        for row in successful
        if row.get("tokens_per_second")
    ]
    wall = [float(row.get("wall_seconds") or 0) for row in successful if row.get("wall_seconds")]
    costs = [
        float(row.get("billed_cost_usd") or 0)
        for row in successful
        if row.get("billed_cost_usd") is not None
    ]
    median_rate: float | None = median(rates) if rates else None
    median_latency: float | None = median(latencies) if latencies else None
    median_wall: float | None = median(wall) if wall else None
    median_cost: float | None = median(costs) if costs else None
    p95_latency = _percentile(latencies, 95)
    return {
        "model": model,
        "kind": kind,
        "samples": len(samples),
        "success_rate": round(len(successful) / len(samples), 4) if samples else 0.0,
        "median_latency_ms": round(median_latency, 2) if median_latency is not None else None,
        "p95_latency_ms": round(p95_latency, 2) if p95_latency is not None else None,
        "median_tokens_per_second": round(median_rate, 2) if median_rate is not None else None,
        "median_wall_seconds": round(median_wall, 3) if median_wall is not None else None,
        "median_billed_cost_usd": round(median_cost, 6) if median_cost is not None else None,
    }


def benchmark_summary(*, limit: int = 500, tenant: str | None = None) -> list[dict[str, Any]]:
    rows = list_runs(limit=limit, tenant=tenant)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_kind: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        model = row.get("model")
        if not model:
            continue
        model = str(model)
        grouped[model].append(row)
        kind = str(row.get("kind") or "unknown")
        by_kind[(model, kind)].append(row)
    result = []
    for model, samples in grouped.items():
        item = _summarize_samples(model, samples)
        kinds = {}
        for (m, kind), ksamples in by_kind.items():
            if m == model:
                kinds[kind] = _summarize_samples(model, ksamples, kind=kind)
        item["by_kind"] = kinds
        result.append(item)
    return sorted(result, key=lambda row: row["model"])


def _profile_satisfies_capability(registry: Any, route: Any, capability: str) -> bool:
    """Whether a semantic profile mapped to this route advertises capability."""
    from inference.profiles import (
        advertised_capabilities,
        profile_for_capability,
        profile_model_reference,
    )

    for profile in profile_for_capability(capability):
        try:
            reference = profile_model_reference(profile)
            target = registry.route(reference)
        except Exception:
            target = None
        if target is None or target.id != route.id:
            continue
        advertised = advertised_capabilities(profile, route.capabilities)
        if capability in advertised:
            return True
    return False


def select_model(capability: str, policy: str = "prefer_local", tenant: str | None = None) -> str:
    from inference.errors import InferenceError
    from inference.routing import normalize_policy

    normalized_policy = normalize_policy(policy)
    registry = getattr(scheduler, "_registry", None)
    if registry is None:
        return settings.default_model
    stats = {row["model"]: row for row in benchmark_summary(tenant=tenant)}
    candidates = []
    local_types = {
        "llamacpp",
        "ik_llamacpp",
        "ollama",
        "local",
        "sd",
        "tts",
        "whisper",
        "local_video",
    }
    for route in registry.routes.values():
        supports = route.supports(capability) or _profile_satisfies_capability(
            registry, route, capability
        )
        if not supports:
            continue
        runtime = registry.provider(route.provider)
        if runtime is None:
            continue
        local = runtime.config.type in local_types
        if normalized_policy == "local_only" and not local:
            continue
        if normalized_policy == "hosted_only" and local:
            continue
        sample = stats.get(route.id, {})
        success = float(sample.get("success_rate") or 0)
        latency = float(sample.get("median_latency_ms") or 1e9)
        tps = float(sample.get("median_tokens_per_second") or 0)
        locality = (
            0
            if (normalized_policy in {"prefer_local", "local_first", "local_only"} and local)
            or (normalized_policy in {"prefer_hosted", "hosted_only"} and not local)
            else 1
        )
        samples = int(sample.get("samples") or 0)
        candidates.append((route.id, success, tps, latency, locality, samples))
    if not candidates:
        raise InferenceError(
            "ROUTE_UNAVAILABLE",
            f"no route supports {capability} under policy {normalized_policy}",
            False,
            400,
        )
    # Historical quality dominates once enough samples exist; locality is the
    # deterministic cold-start/tie-breaker, not a way for one lucky sample to
    # override policy.
    candidates.sort(
        key=lambda row: (
            -(row[1] if row[5] >= 3 else 0),
            -(row[2] if row[5] >= 3 else 0),
            (row[3] if row[5] >= 3 else 1e9),
            row[4],
            row[0],
        )
    )
    return candidates[0][0]
