from __future__ import annotations

from collections import deque
from datetime import UTC, datetime
from threading import Lock
from typing import Any

MAX_RUNS = 1000

_runs: deque[dict[str, Any]] = deque(maxlen=MAX_RUNS)
_lock = Lock()


def record_run(run: dict[str, Any]) -> dict[str, Any]:
    item = {
        "run_id": run.get("run_id") or run.get("request_id") or "",
        "request_id": run.get("request_id") or run.get("run_id") or "",
        "created_at": run.get("created_at") or datetime.now(UTC).isoformat(),
        "model": run.get("model") or "unknown",
        "provider": run.get("provider") or "",
        "status": run.get("status") or "succeeded",
        "kind": run.get("kind") or "chat",
        "stream": bool(run.get("stream", False)),
        "prompt_tokens": int(run.get("prompt_tokens") or 0),
        "completion_tokens": int(run.get("completion_tokens") or 0),
        "total_tokens": int(run.get("total_tokens") or 0),
        "cached_tokens": int(run.get("cached_tokens") or 0),
        "reasoning_tokens": int(run.get("reasoning_tokens") or 0),
        "latency_ms": int(run.get("latency_ms") or 0),
        "queue_seconds": run.get("queue_seconds"),
        "wall_seconds": run.get("wall_seconds"),
        "load_seconds": run.get("load_seconds"),
        "generation_seconds": run.get("generation_seconds"),
        "time_to_first_token_seconds": run.get("time_to_first_token_seconds"),
        "tokens_per_second": run.get("tokens_per_second"),
        "total_tokens_per_second": run.get("total_tokens_per_second"),
        "tenant": run.get("tenant"),
        "actor": run.get("actor"),
        "error": run.get("error"),
        "usage": run.get("usage") or {},
        "timing": run.get("timing") or {},
    }
    with _lock:
        _runs.appendleft(item)
    store = _shared_run_store()
    if store is not None:
        try:
            store.append_run(item)
        except Exception:
            pass
    return item


def _shared_run_store():
    try:
        from inference.shared_store import get_shared_store

        return get_shared_store()
    except Exception:
        return None


def list_runs(
    *,
    limit: int = 100,
    model: str | None = None,
    tenant: str | None = None,
    offset: int = 0,
) -> list[dict[str, Any]]:
    with _lock:
        rows = list(_runs)
    store = _shared_run_store()
    if store is not None:
        try:
            # Fetch one window past the requested page so the in-memory
            # merge/dedupe below can still fill it; SQL filtering keeps
            # this bounded by newest rows instead of the whole table.
            shared_rows = store.list_runs(
                limit=MAX_RUNS + offset + limit, model=model, tenant=tenant
            )
            rows = shared_rows + rows
        except Exception:
            pass
    # Shared-store rows and in-memory rows overlap (record_run writes both);
    # dedupe by run identity keeping the first (shared-store) occurrence.
    seen: set[tuple[Any, Any, Any]] = set()
    deduped: list[dict[str, Any]] = []
    for row in rows:
        identity = (row.get("run_id"), row.get("created_at"), row.get("model"))
        if identity in seen:
            continue
        seen.add(identity)
        deduped.append(row)
    rows = deduped
    if model:
        rows = [r for r in rows if r.get("model") == model]
    if tenant:
        rows = [r for r in rows if r.get("tenant") == tenant]
    return rows[max(0, offset) : max(0, offset) + max(1, min(limit, MAX_RUNS))]


def count_runs(*, model: str | None = None, tenant: str | None = None) -> int:
    """Total runs matching filters (shared-store count when available)."""
    store = _shared_run_store()
    if store is not None:
        try:
            return int(store.count_runs(model=model, tenant=tenant))
        except Exception:
            pass
    with _lock:
        rows = list(_runs)
    if model:
        rows = [r for r in rows if r.get("model") == model]
    if tenant:
        rows = [r for r in rows if r.get("tenant") == tenant]
    return len(rows)


def get_run(run_id: str) -> dict[str, Any] | None:
    with _lock:
        for r in _runs:
            if r.get("run_id") == run_id or r.get("request_id") == run_id:
                return r
    store = _shared_run_store()
    if store is not None:
        try:
            for r in store.list_runs(limit=MAX_RUNS):
                if r.get("run_id") == run_id or r.get("request_id") == run_id:
                    return r
        except Exception:
            pass
    return None


def stats() -> dict[str, Any]:
    rows = list_runs(limit=MAX_RUNS)
    total = len(rows)
    total_tokens = sum(int(r.get("total_tokens") or 0) for r in rows)
    completion = sum(int(r.get("completion_tokens") or 0) for r in rows)
    prompt = sum(int(r.get("prompt_tokens") or 0) for r in rows)
    latency = sum(int(r.get("latency_ms") or 0) for r in rows)
    tps = [float(r["tokens_per_second"]) for r in rows if r.get("tokens_per_second") is not None]
    models: dict[str, dict[str, Any]] = {}
    for r in rows:
        m = models.setdefault(
            str(r.get("model") or "unknown"),
            {
                "model": r.get("model"),
                "runs": 0,
                "total_tokens": 0,
                "completion_tokens": 0,
                "latency_ms": 0,
                "tokens_per_second": [],
            },
        )
        m["runs"] += 1
        m["total_tokens"] += int(r.get("total_tokens") or 0)
        m["completion_tokens"] += int(r.get("completion_tokens") or 0)
        m["latency_ms"] += int(r.get("latency_ms") or 0)
        if r.get("tokens_per_second") is not None:
            m["tokens_per_second"].append(float(r["tokens_per_second"]))
    model_rows = []
    for m in models.values():
        model_rows.append(
            {
                "model": m["model"],
                "runs": m["runs"],
                "total_tokens": m["total_tokens"],
                "completion_tokens": m["completion_tokens"],
                "avg_latency_ms": m["latency_ms"] / max(1, m["runs"]),
                "tokens_per_second": sum(m["tokens_per_second"]) / len(m["tokens_per_second"])
                if m["tokens_per_second"]
                else None,
            }
        )
    return {
        "runs": total,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total_tokens,
        "avg_latency_ms": latency / total if total else 0.0,
        "tokens_per_second": sum(tps) / len(tps) if tps else None,
        "models": model_rows,
    }
