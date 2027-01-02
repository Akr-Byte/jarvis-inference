from __future__ import annotations

import threading
from datetime import UTC

from fastapi import HTTPException, Request

# Protocol v1 is required by the pinned Core release; these aliases keep the
from inference.api._common import _safe_attribution
from inference.config import settings
from inference.runs import tenant_token_events, tenant_token_total

_TENANT_REQUEST_COUNTS: dict[str, int] = {}
_TENANT_REQUEST_WINDOWS: dict[str, list[float]] = {}
_MEMORY_QUOTA_LOCK = threading.RLock()


def _tenant_quota_period_seconds() -> float:
    try:
        return max(0.0, float(getattr(settings, "tenant_quota_period_seconds", 0.0) or 0.0))
    except (TypeError, ValueError):
        return 0.0


def _retry_after_header(seconds: float) -> str:
    import math

    return str(max(1, int(math.ceil(max(0.0, seconds)))))


def _run_created_at_epoch(run: dict) -> float:
    """Best-effort UTC epoch seconds for a run's `created_at`. 0.0 when unknown."""
    from datetime import datetime

    raw = (
        run.get("created_at")
        or run.get("timestamp")
        or run.get("started_at")
        or run.get("discovered_at")
    )
    if raw is None:
        return 0.0
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        try:
            s = raw.strip()
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            dt = datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            return dt.timestamp()
        except ValueError:
            return 0.0
    return 0.0


def _tenant_token_usage(
    tenant: str, period_seconds: float = 0.0, *, _now: float | None = None
) -> list[tuple[float, int]]:
    """`(created_at_epoch, total_tokens)` for runs in-window, oldest first.

    Served from incremental per-tenant counters maintained by record_run —
    never scans run history on the auth hot path.
    """
    return tenant_token_events(tenant, period_seconds, now=_now)


def _token_quota_retry_after(
    tenant: str, quota: int, period_seconds: float, *, _now: float | None = None
) -> float:
    """Earliest accurate reset moment for a rolling-window token quota rejection."""
    import math
    import time

    if quota <= 0:
        return float(max(1, int(math.ceil(period_seconds or 1))))
    now = time.time() if _now is None else _now
    usage = _tenant_token_usage(tenant, period_seconds, _now=now)
    total = sum(tokens for _created, tokens in usage)
    if total < quota:
        return 1.0
    need_to_expire = total - quota + 1
    expired = 0
    for created, tokens in usage:
        expired += tokens
        if expired >= need_to_expire:
            return max(1.0, float(math.ceil(created + period_seconds - now)))
    if usage:
        return max(1.0, float(math.ceil(usage[0][0] + period_seconds - now)))
    return float(max(1, int(math.ceil(period_seconds or 1))))


def _tenant_request_quota(tenant: str | None) -> int | None:
    if not tenant:
        return None
    from inference.config import _parse_tenant_quotas

    quota = _parse_tenant_quotas(settings.tenant_request_quotas_raw).get(tenant)
    return quota


def _tenant_token_quota(tenant: str | None) -> int | None:
    if not tenant:
        return None
    from inference.config import _parse_tenant_quotas

    return _parse_tenant_quotas(settings.tenant_token_quotas_raw).get(tenant)


def _enforce_tenant_quota_rolling(tenant: str, period_seconds: float) -> None:
    """Rolling per-tenant request + token quota with accurate `Retry-After`."""
    import time

    req_quota = _tenant_request_quota(tenant)
    tok_quota = _tenant_token_quota(tenant)
    shared = _shared_store() if req_quota is not None or tok_quota is not None else None
    now = time.time()

    # Check token capacity BEFORE consuming a request slot; rejected checks
    # don't inflate any counter. Rolling token reset computed from expiries.
    if tok_quota is not None:
        used_tokens = _tenant_used_tokens(tenant, period_seconds)
        if used_tokens >= tok_quota:
            retry_after = _token_quota_retry_after(tenant, tok_quota, period_seconds, _now=now)
            raise HTTPException(
                429,
                f"per-tenant token quota exceeded ({tok_quota})",
                headers={"Retry-After": _retry_after_header(retry_after)},
            )

    if req_quota is not None:
        key = f"tenant_requests_window:{tenant}"
        if shared is not None:
            try:
                allowed, retry_after, _count = shared.check_and_hit(
                    key, now, period_seconds, req_quota
                )
            except Exception:
                # Shared-store failure falls back to in-memory per process; no
                # rejected-request inflation.
                allowed, retry_after = _memory_rolling_request(
                    tenant, period_seconds, req_quota, now
                )
        else:
            allowed, retry_after = _memory_rolling_request(tenant, period_seconds, req_quota, now)
        if not allowed:
            raise HTTPException(
                429,
                f"per-tenant request quota exceeded ({req_quota})",
                headers={"Retry-After": _retry_after_header(retry_after)},
            )


def _memory_rolling_request(
    tenant: str, period_seconds: float, req_quota: int, now: float
) -> tuple[bool, float]:
    """Atomically check-then-record in-process; rejected requests are not appended."""
    import math

    with _MEMORY_QUOTA_LOCK:
        cutoff = now - period_seconds
        arr = [t for t in _TENANT_REQUEST_WINDOWS.get(tenant, []) if t >= cutoff]
        if req_quota <= 0:
            _TENANT_REQUEST_WINDOWS[tenant] = arr
            return False, float(max(1, int(math.ceil(period_seconds or 1))))
        if len(arr) >= req_quota:
            retry_after = max(0.0, arr[0] + period_seconds - now)
            _TENANT_REQUEST_WINDOWS[tenant] = arr
            return False, float(math.ceil(retry_after))
        arr.append(now)
        _TENANT_REQUEST_WINDOWS[tenant] = arr
        return True, 0.0


def _enforce_tenant_quota(request: Request | None) -> None:
    """Per-tenant request + total-token quota; 429 when exceeded (GW quota).

    Quota semantic (`tenant_quota_period_seconds`):
    - `0` (default): **lifetime** per-tenant quotas (backward compatible);
    - `>0`: **rolling window** per-tenant request + token quotas, accurate
      `Retry-After`, rejected requests don't inflate. `Retry-After` rounded up
      to integer seconds. Period reset = oldest in-window entries aging out;
      no calendar reset. Env `INFERENCE_TENANT_QUOTA_PERIOD_SECONDS`.
    """
    if request is None:
        return
    tenant = _safe_attribution(getattr(request.state, "tenant", None))
    if not tenant:
        return
    period_seconds = _tenant_quota_period_seconds()
    if period_seconds > 0:
        _enforce_tenant_quota_rolling(tenant, period_seconds)
        return
    shared = (
        _shared_store()
        if _tenant_request_quota(tenant) is not None or _tenant_token_quota(tenant) is not None
        else None
    )
    request_counted = False

    def _request_key() -> str:
        return f"tenant_requests:{tenant}"

    def _revert_request_count() -> None:
        """Rejected requests must not inflate any request quota."""
        if not request_counted:
            return
        if shared is not None:
            try:
                shared.incr(_request_key(), -1)
            except Exception:
                pass
        else:
            with _MEMORY_QUOTA_LOCK:
                current = _TENANT_REQUEST_COUNTS.get(tenant, 0)
                _TENANT_REQUEST_COUNTS[tenant] = max(0, current - 1)

    req_quota = _tenant_request_quota(tenant)
    if req_quota is not None:
        if shared is not None:
            # Cross-process shared counter (multi-worker). `incr` is atomic;
            # revert our contribution when quota checks reject. Fall back to
            # the locked in-memory counter if the shared store fails.
            try:
                used = shared.incr(_request_key(), 1) - 1
                if used >= req_quota:
                    try:
                        shared.incr(_request_key(), -1)
                    except Exception:
                        pass
                    raise HTTPException(
                        429,
                        f"per-tenant request quota exceeded ({req_quota})",
                        headers={"Retry-After": "1"},
                    )
                request_counted = True
            except HTTPException:
                raise
            except Exception:
                shared = None
                with _MEMORY_QUOTA_LOCK:
                    used = _TENANT_REQUEST_COUNTS.get(tenant, 0)
                    if used >= req_quota:
                        raise HTTPException(
                            429,
                            f"per-tenant request quota exceeded ({req_quota})",
                            headers={"Retry-After": "1"},
                        )
                    _TENANT_REQUEST_COUNTS[tenant] = used + 1
                    request_counted = True
        else:
            with _MEMORY_QUOTA_LOCK:
                used = _TENANT_REQUEST_COUNTS.get(tenant, 0)
                if used >= req_quota:
                    raise HTTPException(
                        429,
                        f"per-tenant request quota exceeded ({req_quota})",
                        headers={"Retry-After": "1"},
                    )
                _TENANT_REQUEST_COUNTS[tenant] = used + 1
                request_counted = True
    tok_quota = _tenant_token_quota(tenant)
    if tok_quota is not None:
        used_tokens = _tenant_used_tokens(tenant)
        if used_tokens >= tok_quota:
            _revert_request_count()
            raise HTTPException(
                429, f"per-tenant token quota exceeded ({tok_quota})", headers={"Retry-After": "1"}
            )


def _shared_store():
    try:
        from inference.shared_store import get_shared_store

        return get_shared_store()
    except Exception:
        return None


def _tenant_used_tokens(tenant: str, period_seconds: float = 0.0) -> int:
    """Tokens consumed. `period_seconds=0` = lifetime; `>0` = rolling window."""
    if period_seconds and period_seconds > 0:
        return sum(tokens for _created, tokens in _tenant_token_usage(tenant, period_seconds))
    return tenant_token_total(tenant)
