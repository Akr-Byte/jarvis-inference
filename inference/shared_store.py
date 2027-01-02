"""Cross-process shared store backed by SQLite (local, transactional).

Optional shared backend for multi-worker deployments on one host. SQLite WAL
coordination is intended for a local filesystem, not arbitrary network mounts.
Cohesive pieces live in ``shared_store_base`` (schema/connection helpers),
``shared_store_kv`` (key/value, counters, admission leases, hits),
``shared_store_tasks`` (task records, idempotency, budget reservations) and
``shared_store_runs`` (durable run history); this module keeps the public
``SharedStore`` surface and process-wide accessors stable.

Global and provider concurrency capacity is coordinated through transactional,
weighted, expiring admission leases when this store is enabled. Active request
maps, asyncio semaphores, provider health observations and circuit-breaker state
remain process-local. A future Redis implementation can provide the same lease
API for multi-host deployments.
"""

from __future__ import annotations

import logging
import threading

from inference.shared_store_base import _lock, shared_store_path
from inference.shared_store_kv import SharedKvMixin
from inference.shared_store_runs import SharedRunMixin
from inference.shared_store_tasks import SharedTaskMixin


class SharedStore(SharedRunMixin, SharedKvMixin, SharedTaskMixin):
    """SQLite-backed shared store composed from cohesive capability mixins."""

    def close(self) -> None:
        global _store
        with _lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
        with _store_lock:
            if _store is self:
                _store = None


_store: SharedStore | None = None
_store_lock = threading.Lock()
_store_error: str | None = None
logger = logging.getLogger(__name__)


def get_shared_store() -> SharedStore | None:
    """Return a process-wide shared store if `INFERENCE_SHARED_STORE` is set."""
    global _store, _store_error
    path = shared_store_path()
    if not path:
        return None
    with _store_lock:
        if _store is not None and _store._conn is not None:
            return _store
        if _store is not None and _store._conn is None:
            _store = None
        try:
            _store = SharedStore(path)
            _store_error = None
        except Exception as exc:
            _store_error = str(exc)
            logger.warning("shared store unavailable at %s: %s", path, exc)
            return None
    return _store


def close_shared_store() -> None:
    """Close and clear the process-wide shared store (shutdown/test helper)."""
    global _store
    with _store_lock:
        store = _store
        _store = None
    if store is not None:
        store.close()


def require_shared_store() -> SharedStore | None:
    """Return shared store when configured, or raise when configured but unavailable."""
    store = get_shared_store()
    if store is None and shared_store_path():
        from inference.errors import InferenceError

        raise InferenceError(
            "SHARED_STORE_UNAVAILABLE",
            "Shared task storage is configured but unavailable",
            True,
            503,
        )
    return store
