"""Historical benchmark scoring and capability-aware automatic model selection."""

from __future__ import annotations

from collections import defaultdict
from statistics import median
from typing import Any

from inference.config import settings
from inference.runs import list_runs
from inference.scheduler import scheduler


def benchmark_summary(*, limit: int = 500, tenant: str | None = None) -> list[dict[str, Any]]:
    rows = list_runs(limit=limit, tenant=tenant)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        model = row.get("model")
        if model:
            grouped[str(model)].append(row)
    result = []
    for model, samples in grouped.items():
        successful = [row for row in samples if row.get("status") == "succeeded"]
        latencies = [
            float(row.get("latency_ms") or 0) for row in successful if row.get("latency_ms")
        ]
        rates = [
            float(row.get("tokens_per_second") or 0)
            for row in successful
            if row.get("tokens_per_second")
        ]
        result.append(
            {
                "model": model,
                "samples": len(samples),
                "success_rate": round(len(successful) / len(samples), 4),
                "median_latency_ms": round(median(latencies), 2) if latencies else None,
                "median_tokens_per_second": round(median(rates), 2) if rates else None,
            }
        )
    return sorted(result, key=lambda row: row["model"])


def select_model(capability: str, policy: str = "prefer_local", tenant: str | None = None) -> str:
    registry = getattr(scheduler, "_registry", None)
    if registry is None:
        return settings.default_model
    stats = {row["model"]: row for row in benchmark_summary(tenant=tenant)}
    candidates = []
    local_types = {"llamacpp", "ollama", "local", "sd", "tts", "whisper"}
    for route in registry.routes.values():
        if not route.supports(capability):
            continue
        runtime = registry.provider(route.provider)
        if runtime is None:
            continue
        local = runtime.config.type in local_types
        if policy == "local_only" and not local:
            continue
        if policy == "hosted_only" and local:
            continue
        sample = stats.get(route.id, {})
        # Historical quality/latency dominates once enough samples exist;
        # deterministic locality is the cold-start tie-breaker.
        success = float(sample.get("success_rate") or 0)
        latency = float(sample.get("median_latency_ms") or 1e9)
        tps = float(sample.get("median_tokens_per_second") or 0)
        locality = (
            0
            if (policy in {"prefer_local", "local_only"} and local)
            or (policy in {"prefer_hosted", "hosted_only"} and not local)
            else 1
        )
        candidates.append((route.id, success, tps, latency, locality, sample.get("samples", 0)))
    if not candidates:
        raise ValueError(f"no route supports {capability} under policy {policy}")
    # Don't let a single lucky sample override the caller's locality preference.
    candidates.sort(
        key=lambda row: (row[4], -(row[1] if row[5] >= 3 else 0), -row[2], row[3], row[0])
    )
    return candidates[0][0]
