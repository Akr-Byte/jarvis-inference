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
        "source": run.get("source"),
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

    # Weighted rates (sum(tokens)/sum(seconds)), NOT mean-of-per-run-ratios:
    # the latter is dominated by queued short jobs whose wall-clock includes
    # minutes of queue wait (observed 0.017 tok/s rows dragging the mean).
    # Embeddings have no decode phase and are excluded from both rates.
    decode_tokens = 0.0
    decode_seconds = 0.0
    prefill_tokens = 0.0
    prefill_seconds = 0.0
    models: dict[str, dict[str, Any]] = {}
    sources: dict[str, dict[str, Any]] = {}
    kinds: dict[str, dict[str, Any]] = {}
    for r in rows:
        kind = str(r.get("kind") or "chat")
        source = str(r.get("source") or "unknown")
        comp = int(r.get("completion_tokens") or 0)
        gen = float(r.get("generation_seconds") or 0)
        prompt_n = int(r.get("prompt_tokens") or 0)
        ttft = float(r.get("time_to_first_token_seconds") or 0)

        k = kinds.setdefault(kind, {"runs": 0, "total_tokens": 0, "completion_tokens": 0})
        k["runs"] += 1
        k["total_tokens"] += int(r.get("total_tokens") or 0)
        k["completion_tokens"] += comp

        s = sources.setdefault(
            source,
            {
                "source": source,
                "runs": 0,
                "total_tokens": 0,
                "completion_tokens": 0,
                "_decode_tokens": 0.0,
                "_decode_seconds": 0.0,
            },
        )
        s["runs"] += 1
        s["total_tokens"] += int(r.get("total_tokens") or 0)
        s["completion_tokens"] += comp

        m = models.setdefault(
            str(r.get("model") or "unknown"),
            {
                "model": r.get("model"),
                "runs": 0,
                "total_tokens": 0,
                "completion_tokens": 0,
                "latency_ms": 0,
                "_decode_tokens": 0.0,
                "_decode_seconds": 0.0,
            },
        )
        m["runs"] += 1
        m["total_tokens"] += int(r.get("total_tokens") or 0)
        m["completion_tokens"] += comp
        m["latency_ms"] += int(r.get("latency_ms") or 0)

        if kind != "embeddings":
            if gen > 0 and comp > 0:
                decode_tokens += comp
                decode_seconds += gen
                s["_decode_tokens"] += comp
                s["_decode_seconds"] += gen
                m["_decode_tokens"] += comp
                m["_decode_seconds"] += gen
            if ttft > 0 and prompt_n > 0:
                prefill_tokens += prompt_n
                prefill_seconds += ttft

    def _weighted(tokens: float, seconds: float) -> float | None:
        return round(tokens / seconds, 3) if seconds > 0 else None

    decode_tps = _weighted(decode_tokens, decode_seconds)
    model_rows = []
    for m in models.values():
        model_rows.append(
            {
                "model": m["model"],
                "runs": m["runs"],
                "total_tokens": m["total_tokens"],
                "completion_tokens": m["completion_tokens"],
                "avg_latency_ms": m["latency_ms"] / max(1, m["runs"]),
                "tokens_per_second": _weighted(m["_decode_tokens"], m["_decode_seconds"]),
            }
        )
    source_rows = []
    for s in sources.values():
        source_rows.append(
            {
                "source": s["source"],
                "runs": s["runs"],
                "total_tokens": s["total_tokens"],
                "completion_tokens": s["completion_tokens"],
                "tokens_per_second": _weighted(s["_decode_tokens"], s["_decode_seconds"]),
            }
        )
    source_rows.sort(key=lambda s: s["runs"], reverse=True)
    return {
        "runs": total,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total_tokens,
        "avg_latency_ms": latency / total if total else 0.0,
        "tokens_per_second": decode_tps,
        "decode_tokens_per_second": decode_tps,
        "prefill_tokens_per_second": _weighted(prefill_tokens, prefill_seconds),
        "by_source": source_rows,
        "by_kind": kinds,
        "models": model_rows,
    }
