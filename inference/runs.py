from __future__ import annotations

import asyncio
import math
import time
import uuid
from collections import deque
from copy import deepcopy
from datetime import UTC, datetime
from threading import Lock
from typing import Any

MAX_RUNS = 1000
_TENANT_TOKEN_EVENTS_MAX = 4096  # bound per-tenant rolling-window event deque


def _safe_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    try:
        number = int(float(value))
    except (TypeError, ValueError, OverflowError):
        return default
    return number


def _safe_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


_runs: deque[dict[str, Any]] = deque(maxlen=MAX_RUNS)
_lock = Lock()
_run_seq = 0
_stats_cache: dict[str, Any] = {}
# Incremental per-tenant token accounting (quota hot path must never scan
# run history). Lifetime totals persist via the shared store counters when
# enabled; rolling-window events are in-process (pruned on read).
_tenant_token_totals: dict[str, int] = {}
_tenant_token_events: dict[str, deque[tuple[float, int]]] = {}


def _run_epoch(item: dict[str, Any]) -> float:
    raw = item.get("created_at") or item.get("timestamp") or item.get("started_at")
    if isinstance(raw, (int, float)):
        value = float(raw)
        if not math.isfinite(value) or value <= 0:
            return 0.0
        # Heuristic: millisecond epoch timestamps are > 1e12; normalize to seconds.
        return value / 1000.0 if value > 1e12 else value
    if isinstance(raw, str) and raw:
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            return dt.timestamp()
        except ValueError:
            pass
    return 0.0


def _record_tenant_tokens_locked(item: dict[str, Any]) -> None:
    tenant = item.get("tenant")
    tokens = _safe_int(item.get("total_tokens"), 0)
    if not tenant or tokens <= 0:
        return
    _tenant_token_totals[tenant] = _tenant_token_totals.get(tenant, 0) + tokens
    dq = _tenant_token_events.setdefault(tenant, deque())
    dq.append((_run_epoch(item), tokens))
    # Bound per-tenant event memory without dropping unexpired tokens: fold
    # overflow into the oldest retained entry at the newest dropped timestamp
    # (conservative: extends expiry rather than granting extra quota).
    if len(dq) > _TENANT_TOKEN_EVENTS_MAX:
        dropped = [dq.popleft() for _ in range(len(dq) - _TENANT_TOKEN_EVENTS_MAX)]
        extra = sum(tokens_value for _ts, tokens_value in dropped)
        newest_dropped_ts = max(ts_value for ts_value, _t in dropped)
        if dq and extra > 0:
            oldest_ts, oldest_tokens = dq[0]
            dq[0] = (max(oldest_ts, newest_dropped_ts), oldest_tokens + extra)


def tenant_token_total(tenant: str) -> int:
    """Lifetime tokens for a tenant from incremental counters (no scan)."""
    store = _shared_run_store()
    if store is not None:
        try:
            return int(store.get_count(f"tenant_tokens:{tenant}"))
        except Exception:
            pass
    with _lock:
        return int(_tenant_token_totals.get(tenant, 0))


def tenant_token_events(
    tenant: str, period_seconds: float, *, now: float | None = None
) -> list[tuple[float, int]]:
    """In-window (epoch, tokens) events for a tenant, oldest first, pruned.

    When a shared store is configured its persisted events are authoritative
    (rolling quotas then survive restarts and span workers instead of being
    a per-process counter that resets on restart).
    """
    now = time.time() if now is None else now
    store = _shared_run_store()
    if store is not None:
        try:
            shared_events = store.tenant_token_events(tenant)
            if period_seconds and period_seconds > 0:
                cutoff_s = now - period_seconds
                shared_events = [e for e in shared_events if e[0] >= cutoff_s]
            return shared_events
        except Exception:
            pass
    if store is not None:
        # Shared store configured but read failed: avoid returning partial
        # data; use the local fallback deque below if one exists.
        pass
    cutoff = now - period_seconds if period_seconds and period_seconds > 0 else None
    with _lock:
        events = list(_tenant_token_events.get(tenant, ()))
        if cutoff is not None:
            dq = _tenant_token_events.get(tenant)
            if dq is not None:
                pruned = [e for e in dq if e[0] >= cutoff]
                dq.clear()
                dq.extend(pruned)
    if cutoff is not None:
        events = [e for e in events if e[0] >= cutoff]
    return sorted(events)


def record_run(run: dict[str, Any], *, dedupe: bool = False) -> dict[str, Any]:
    error_code = run.get("error_code")
    if error_code is None:
        error_code = run.get("error")
    error_message = run.get("error_message")
    run_id = str(run.get("run_id") or run.get("request_id") or "")
    if not run_id:
        run_id = f"run-{uuid.uuid4().hex}"
    item = {
        "run_id": run_id,
        "request_id": str(run.get("request_id") or run_id),
        "created_at": run.get("created_at") or datetime.now(UTC).isoformat(),
        "model": run.get("model") or "unknown",
        "provider": run.get("provider") or "",
        "status": run.get("status") or "succeeded",
        "kind": run.get("kind") or "chat",
        "stream": bool(run.get("stream", False)),
        "prompt_tokens": max(0, _safe_int(run.get("prompt_tokens"), 0)),
        "completion_tokens": max(0, _safe_int(run.get("completion_tokens"), 0)),
        "total_tokens": max(0, _safe_int(run.get("total_tokens"), 0)),
        "output_images": max(0, _safe_int(run.get("output_images"), 0)),
        "audio_seconds": max(0.0, _safe_float(run.get("audio_seconds"), 0.0)),
        "video_seconds": max(0.0, _safe_float(run.get("video_seconds"), 0.0)),
        "estimated_cost_usd": run.get("estimated_cost_usd"),
        "billed_cost_usd": run.get("billed_cost_usd"),
        "cached_tokens": max(0, _safe_int(run.get("cached_tokens"), 0)),
        "reasoning_tokens": max(0, _safe_int(run.get("reasoning_tokens"), 0)),
        "latency_ms": max(0, _safe_int(run.get("latency_ms"), 0)),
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
        "error": run.get("error") if run.get("error") is not None else error_code,
        "error_code": error_code,
        "error_message": error_message,
        "usage": run.get("usage") or {},
        "timing": run.get("timing") or {},
    }
    store = _shared_run_store()
    if store is not None:
        try:
            inserted = store.record_run_once(
                item,
                tenant=item.get("tenant"),
                tokens=int(item["total_tokens"]),
                ts=_run_epoch(item),
            )
            if inserted is False and dedupe:
                existing = store.get_run(run_id)
                return existing or item
        except Exception:
            try:
                store.append_run(item)
                _tenant = item.get("tenant")
                _tokens = int(item["total_tokens"])
                if _tenant and _tokens > 0:
                    try:
                        store.incr(f"tenant_tokens:{_tenant}", _tokens)
                    except Exception:
                        pass
                    try:
                        store.append_tenant_token_event(_tenant, _run_epoch(item), _tokens)
                    except Exception:
                        pass
            except Exception:
                pass
    with _lock:
        if dedupe and any(row.get("run_id") == run_id for row in _runs):
            existing_local = next((row for row in _runs if row.get("run_id") == run_id), item)
            return deepcopy(existing_local)
        _runs.appendleft(item)
        globals()["_run_seq"] = globals().get("_run_seq", 0) + 1
        _record_tenant_tokens_locked(item)
    return item


async def arecord_run(run: dict[str, Any], *, dedupe: bool = False) -> dict[str, Any]:
    """Record a run off the event loop (the shared SQLite store may block)."""
    if dedupe:
        return await asyncio.to_thread(record_run, run, dedupe=True)
    return await asyncio.to_thread(record_run, run)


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
    kind: str | None = None,
    offset: int = 0,
    unscoped_only: bool = False,
) -> list[dict[str, Any]]:
    with _lock:
        rows = list(_runs)
    store = _shared_run_store()
    if store is not None:
        try:
            # Fetch a window past the requested page so the merge can fill it.
            shared_rows = store.list_runs(
                limit=MAX_RUNS + offset + limit,
                model=model,
                tenant=tenant,
                kind=kind,
            )
            rows = shared_rows + rows
        except Exception:
            pass
    # Shared-store rows and in-memory rows overlap (record_run writes both);
    # dedupe by unique run identity and keep newest-first ordering.
    seen: set[Any] = set()
    deduped: list[dict[str, Any]] = []
    for row in rows:
        run_id = row.get("run_id")
        identity = (
            ("id", run_id)
            if run_id
            else (
                "content",
                row.get("created_at"),
                row.get("model"),
                row.get("tenant"),
                row.get("kind"),
                row.get("status"),
                row.get("total_tokens"),
            )
        )
        if identity in seen:
            continue
        seen.add(identity)
        deduped.append(row)
    deduped.sort(key=lambda r: str(r.get("created_at") or ""), reverse=True)
    rows = deduped
    if model:
        rows = [r for r in rows if r.get("model") == model]
    if tenant:
        rows = [r for r in rows if r.get("tenant") == tenant]
    if unscoped_only:
        rows = [r for r in rows if not r.get("tenant")]
    if kind:
        rows = [r for r in rows if r.get("kind") == kind]
    return rows[max(0, offset) : max(0, offset) + max(1, min(limit, MAX_RUNS))]


def count_runs(
    *,
    model: str | None = None,
    tenant: str | None = None,
    kind: str | None = None,
    unscoped_only: bool = False,
) -> int:
    """Total runs matching filters (shared-store count when available)."""
    if unscoped_only:
        return len(
            list_runs(
                limit=MAX_RUNS,
                model=model,
                tenant=tenant,
                kind=kind,
                unscoped_only=True,
            )
        )
    store = _shared_run_store()
    if store is not None:
        try:
            return int(store.count_runs(model=model, tenant=tenant, kind=kind))
        except Exception:
            pass
    with _lock:
        rows = list(_runs)
    if model:
        rows = [r for r in rows if r.get("model") == model]
    if tenant:
        rows = [r for r in rows if r.get("tenant") == tenant]
    if kind:
        rows = [r for r in rows if r.get("kind") == kind]
    return len(rows)


def get_run(run_id: str) -> dict[str, Any] | None:
    with _lock:
        for r in _runs:
            if r.get("run_id") == run_id or r.get("request_id") == run_id:
                return r
    store = _shared_run_store()
    if store is not None:
        try:
            found = store.get_run(run_id)
            if found is not None:
                return found
        except Exception:
            pass
    return None


def stats(tenant: str | None = None, *, unscoped_only: bool = False) -> dict[str, Any]:
    with _lock:
        seq = _run_seq
    cache_key = (tenant, unscoped_only, seq)
    if _stats_cache.get("key") == cache_key:
        return deepcopy(_stats_cache["value"])
    if unscoped_only:
        rows = list_runs(limit=MAX_RUNS, tenant=tenant, unscoped_only=True)
    else:
        rows = list_runs(limit=MAX_RUNS, tenant=tenant)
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
    result = {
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
    with _lock:
        _stats_cache["key"] = cache_key
        _stats_cache["value"] = deepcopy(result)
    return deepcopy(result)
