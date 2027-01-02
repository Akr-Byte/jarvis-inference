"""Cross-process shared store backed by SQLite (local, transactional).

Optional shared backend for multi-worker deployments on one host. SQLite WAL
coordination is intended for a local filesystem, not arbitrary network mounts.

Global and provider concurrency capacity is coordinated through transactional,
weighted, expiring admission leases when this store is enabled. Active request
maps, asyncio semaphores, provider health observations and circuit-breaker state
remain process-local. A future Redis implementation can provide the same lease
API for multi-host deployments.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import threading
import time
from collections.abc import Callable
from typing import Any

_lock = threading.RLock()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS kv (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS counters (
    key TEXT PRIMARY KEY,
    count INTEGER NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS hits (
    key TEXT NOT NULL,
    ts REAL NOT NULL,
    expires_at REAL
);
CREATE INDEX IF NOT EXISTS idx_hits_key_ts ON hits (key, ts);
CREATE INDEX IF NOT EXISTS idx_hits_ts ON hits (ts);
CREATE TABLE IF NOT EXISTS admission_leases (scope TEXT NOT NULL, owner TEXT NOT NULL, expires_at REAL NOT NULL, weight INTEGER NOT NULL DEFAULT 1, PRIMARY KEY(scope, owner));
CREATE INDEX IF NOT EXISTS idx_admission_leases_expiry ON admission_leases (expires_at);
"""


def shared_store_path() -> str | None:
    raw = os.getenv("INFERENCE_SHARED_STORE", "").strip()
    return raw or None


class SharedStore:
    """SQLite-backed shared key/value + counters + sliding-window hits."""

    def __init__(self, path: str) -> None:
        if not os.path.isabs(path):
            raise ValueError("shared store path must be absolute (same-host local filesystem)")
        self._path = path
        self._conn: sqlite3.Connection | None = None
        with _lock:
            try:
                self._conn = sqlite3.connect(path, check_same_thread=False, timeout=5.0)
                self._conn.execute("PRAGMA journal_mode=WAL;")
                self._conn.executescript(_SCHEMA)
                self._conn.commit()
                columns = {
                    row[1] for row in self._conn.execute("PRAGMA table_info(admission_leases)")
                }
                if "weight" not in columns:
                    self._conn.execute(
                        "ALTER TABLE admission_leases ADD COLUMN weight INTEGER NOT NULL DEFAULT 1"
                    )
                    self._conn.commit()
                hit_columns = {row[1] for row in self._conn.execute("PRAGMA table_info(hits)")}
                if "expires_at" not in hit_columns:
                    self._conn.execute("ALTER TABLE hits ADD COLUMN expires_at REAL")
                    self._conn.commit()
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_hits_expires ON hits (expires_at)"
                )
                self._conn.commit()
            except Exception:
                if self._conn is not None:
                    self._conn.close()
                    self._conn = None
                raise
        self._appends_since_prune = 0
        self._hits_since_prune = 0
        self._ensure_run_indexes()

    def _rollback_quietly(self) -> None:
        if self._conn is not None:
            try:
                self._conn.rollback()
            except Exception:
                pass

    def update_task(
        self,
        task_id: str,
        mutator: Callable[[dict[str, Any]], None],
        *,
        expected_statuses: set[str] | None = None,
    ) -> dict[str, Any] | None:
        """Atomically read-modify-write a persisted task record under one transaction."""
        key = f"inference_task:{task_id}"
        with _lock:
            assert self._conn
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
                if row is None:
                    self._conn.rollback()
                    return None
                try:
                    job = json.loads(row[0])
                except (TypeError, ValueError):
                    self._conn.rollback()
                    return None
                if not isinstance(job, dict):
                    self._conn.rollback()
                    return None
                if (
                    expected_statuses is not None
                    and str(job.get("status")) not in expected_statuses
                ):
                    self._conn.commit()
                    return job
                mutator(job)
                self._conn.execute(
                    "UPDATE kv SET value=?,updated_at=? WHERE key=?",
                    (json.dumps(job), _now(), key),
                )
                self._conn.commit()
                return job
            except Exception:
                self._rollback_quietly()
                raise

    def get_idempotency_record(self, key: str, retention_seconds: int) -> dict[str, Any] | None:
        """Read a live idempotency record using the durable KV timestamp."""
        now = _now()
        with _lock:
            assert self._conn
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT value,updated_at FROM kv WHERE key=?", (key,)
                ).fetchone()
                if row is None:
                    self._conn.commit()
                    return None
                if float(row[1]) < now - max(1, retention_seconds):
                    self._conn.execute("DELETE FROM kv WHERE key=?", (key,))
                    self._conn.commit()
                    return None
                try:
                    value = json.loads(row[0])
                except (TypeError, ValueError):
                    value = None
                self._conn.commit()
                return value if isinstance(value, dict) else None
            except Exception:
                self._conn.rollback()
                raise

    def create_task_submission(
        self,
        task_id: str,
        task_value: dict[str, Any],
        input_value: dict[str, Any],
        *,
        idempotency_key: str | None = None,
        idempotency_value: dict[str, Any] | None = None,
        idempotency_retention_seconds: int = 86400,
    ) -> dict[str, Any] | None:
        """Atomically persist a task, its input, and its idempotency key.

        Returns the existing live idempotency record when another worker already
        submitted the same key; otherwise returns None after creating the task.
        """
        now = _now()
        with _lock:
            assert self._conn
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if idempotency_key:
                    row = self._conn.execute(
                        "SELECT value,updated_at FROM kv WHERE key=?", (idempotency_key,)
                    ).fetchone()
                    if row is not None:
                        if float(row[1]) >= now - max(1, idempotency_retention_seconds):
                            try:
                                existing = json.loads(row[0])
                            except (TypeError, ValueError):
                                existing = None
                            if isinstance(existing, dict) and existing.get("id"):
                                self._conn.commit()
                                return existing
                        self._conn.execute("DELETE FROM kv WHERE key=?", (idempotency_key,))
                records = (
                    (f"inference_task:{task_id}", task_value),
                    (f"inference_task_input:{task_id}", input_value),
                )
                for key, value in records:
                    self._conn.execute(
                        "INSERT INTO kv(key,value,updated_at) VALUES(?,?,?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value,updated_at=excluded.updated_at",
                        (key, json.dumps(value), now),
                    )
                if idempotency_key and idempotency_value is not None:
                    self._conn.execute(
                        "INSERT INTO kv(key,value,updated_at) VALUES(?,?,?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value,updated_at=excluded.updated_at",
                        (idempotency_key, json.dumps(idempotency_value), now),
                    )
                self._conn.commit()
                return None
            except Exception:
                self._conn.rollback()
                raise

    def kv_set(self, key: str, value: Any) -> None:
        with _lock:
            assert self._conn
            try:
                self._conn.execute(
                    "INSERT INTO kv(key,value,updated_at) VALUES(?,?,?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                    (key, json.dumps(value), _now()),
                )
                self._conn.commit()
            except Exception:
                self._rollback_quietly()
                raise

    def kv_get(self, key: str, default: Any = None) -> Any:
        with _lock:
            assert self._conn
            row = self._conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row[0])
        except ValueError:
            return default

    def kv_delete(self, key: str) -> None:
        """Delete one persisted key/value record."""
        with _lock:
            assert self._conn
            try:
                self._conn.execute("DELETE FROM kv WHERE key=?", (key,))
                self._conn.commit()
            except Exception:
                self._rollback_quietly()
                raise

    def acquire_admission_lease(
        self, scope: str, owner: str, limit: int, ttl_seconds: float, weight: int = 1
    ) -> bool:
        """Atomically reserve weighted shared capacity until its lease expires."""
        import math

        if (
            not scope
            or not owner
            or limit < 1
            or weight < 1
            or weight > limit
            or not math.isfinite(ttl_seconds)
            or ttl_seconds <= 0
        ):
            raise ValueError("scope/owner, positive limit and finite positive TTL are required")
        now = _now()
        with _lock:
            assert self._conn
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                self._conn.execute("DELETE FROM admission_leases WHERE expires_at <= ?", (now,))
                existing = self._conn.execute(
                    "SELECT 1 FROM admission_leases WHERE scope=? AND owner=?",
                    (scope, owner),
                ).fetchone()
                if existing:
                    used = self._conn.execute(
                        "SELECT COALESCE(SUM(weight),0) FROM admission_leases "
                        "WHERE scope=? AND owner<>?",
                        (scope, owner),
                    ).fetchone()[0]
                    if int(used) + weight > limit:
                        self._conn.rollback()
                        return False
                    self._conn.execute(
                        "UPDATE admission_leases SET expires_at=?,weight=? "
                        "WHERE scope=? AND owner=?",
                        (now + ttl_seconds, weight, scope, owner),
                    )
                    self._conn.commit()
                    return True
                count = self._conn.execute(
                    "SELECT COALESCE(SUM(weight),0) FROM admission_leases WHERE scope=?",
                    (scope,),
                ).fetchone()[0]
                if int(count) + weight > limit:
                    self._conn.rollback()
                    return False
                self._conn.execute(
                    "INSERT INTO admission_leases(scope,owner,expires_at,weight) VALUES(?,?,?,?)",
                    (scope, owner, now + ttl_seconds, weight),
                )
                self._conn.commit()
                return True
            except Exception:
                self._conn.rollback()
                raise

    def renew_admission_lease(self, scope: str, owner: str, ttl_seconds: float) -> bool:
        """Extend a live lease; expired leases cannot be resurrected."""
        if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("lease TTL must be finite and positive")
        now = _now()
        with _lock:
            assert self._conn
            try:
                cursor = self._conn.execute(
                    "UPDATE admission_leases SET expires_at=? WHERE scope=? AND owner=? AND expires_at>?",
                    (now + ttl_seconds, scope, owner, now),
                )
                self._conn.commit()
                return cursor.rowcount == 1
            except Exception:
                self._rollback_quietly()
                raise

    def release_admission_lease(self, scope: str, owner: str) -> None:
        """Release a lease idempotently."""
        with _lock:
            assert self._conn
            try:
                self._conn.execute(
                    "DELETE FROM admission_leases WHERE scope=? AND owner=?", (scope, owner)
                )
                self._conn.commit()
            except Exception:
                self._rollback_quietly()
                raise

    def admission_lease_count(self, scope: str) -> int:
        """Return the number of currently live leases for observability/tests."""
        now = _now()
        with _lock:
            assert self._conn
            try:
                self._conn.execute("DELETE FROM admission_leases WHERE expires_at <= ?", (now,))
                row = self._conn.execute(
                    "SELECT COALESCE(SUM(weight),0) FROM admission_leases WHERE scope=?", (scope,)
                ).fetchone()
                self._conn.commit()
                return int(row[0]) if row else 0
            except Exception:
                self._rollback_quietly()
                raise

    def prune_task_records(
        self,
        *,
        now: float,
        retention_seconds: int,
        idempotency_retention_seconds: int,
        max_terminal_records: int,
    ) -> dict[str, int]:
        """Bound durable task and idempotency state without deleting active jobs."""
        import json

        removed_tasks = 0
        removed_keys = 0
        with _lock:
            assert self._conn
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                prefix = "inference_task:"
                rows = self._conn.execute(
                    "SELECT key,value,updated_at FROM kv WHERE substr(key,1,?)=?",
                    (len(prefix), prefix),
                ).fetchall()
                idempotency_rows = self._conn.execute(
                    "SELECT key,value FROM kv WHERE key LIKE 'idempotency:%'"
                ).fetchall()
                idempotency_by_task: dict[str, list[str]] = {}
                for idempotency_key, raw_idempotency in idempotency_rows:
                    try:
                        idempotency_value = json.loads(raw_idempotency)
                    except (TypeError, ValueError):
                        cursor = self._conn.execute(
                            "DELETE FROM kv WHERE key=?", (idempotency_key,)
                        )
                        removed_keys += max(0, cursor.rowcount)
                        continue
                    if isinstance(idempotency_value, dict) and idempotency_value.get("id"):
                        idempotency_by_task.setdefault(str(idempotency_value["id"]), []).append(
                            str(idempotency_key)
                        )
                terminal: list[tuple[str, float]] = []
                for key, raw, updated_at in rows:
                    task_id = str(key)[len(prefix) :]
                    try:
                        job = json.loads(raw)
                        updated = float(updated_at)
                    except (TypeError, ValueError, OverflowError):
                        self._conn.execute("DELETE FROM kv WHERE key=?", (key,))
                        self._conn.execute(
                            "DELETE FROM kv WHERE key=?",
                            (f"inference_task_input:{task_id}",),
                        )
                        for idempotency_key in idempotency_by_task.get(task_id, []):
                            cursor = self._conn.execute(
                                "DELETE FROM kv WHERE key=?", (idempotency_key,)
                            )
                            removed_keys += max(0, cursor.rowcount)
                        continue
                    if not isinstance(job, dict):
                        self._conn.execute("DELETE FROM kv WHERE key=?", (key,))
                        self._conn.execute(
                            "DELETE FROM kv WHERE key=?",
                            (f"inference_task_input:{task_id}",),
                        )
                        for idempotency_key in idempotency_by_task.get(task_id, []):
                            cursor = self._conn.execute(
                                "DELETE FROM kv WHERE key=?", (idempotency_key,)
                            )
                            removed_keys += max(0, cursor.rowcount)
                        continue
                    if job.get("status") in {
                        "succeeded",
                        "failed",
                        "cancelled",
                    }:
                        terminal.append((str(key), updated))
                terminal.sort(key=lambda item: item[1])
                cutoff = now - max(1, retention_seconds)
                recent_count = sum(1 for _key, updated_at in terminal if updated_at >= cutoff)
                excess = max(0, recent_count - max(1, max_terminal_records))
                for key, updated_at in terminal:
                    if updated_at >= cutoff and excess <= 0:
                        continue
                    task_id = key.removeprefix(prefix)
                    self._conn.execute("DELETE FROM kv WHERE key=?", (key,))
                    self._conn.execute(
                        "DELETE FROM kv WHERE key=?",
                        (f"inference_task_input:{task_id}",),
                    )
                    for idempotency_key in idempotency_by_task.get(task_id, []):
                        cursor = self._conn.execute(
                            "DELETE FROM kv WHERE key=?", (idempotency_key,)
                        )
                        removed_keys += max(0, cursor.rowcount)
                    removed_tasks += 1
                    if updated_at >= cutoff:
                        excess -= 1
                cursor = self._conn.execute(
                    "DELETE FROM kv WHERE key LIKE 'idempotency:%' AND updated_at < ?",
                    (now - max(1, idempotency_retention_seconds),),
                )
                removed_keys += max(0, cursor.rowcount)
                # Drop stale/orphan budget reservations so crashed tasks cannot
                # permanently consume tenant budget.
                stale_rows = self._conn.execute(
                    "SELECT key FROM kv WHERE key LIKE 'budget_reservation:%' AND updated_at < ?",
                    (now - max(1, retention_seconds),),
                ).fetchall()
                for (reservation_key,) in stale_rows:
                    task_id = str(reservation_key).removeprefix("budget_reservation:")
                    self._release_reservation_locked(task_id)
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return {"tasks": removed_tasks, "idempotency_keys": removed_keys}

    def _release_reservation_locked(self, task_id: str) -> None:
        """Release a budget reservation and subtract it from the tenant's reserved total."""
        reservation_key = f"budget_reservation:{task_id}"
        row = self._conn.execute("SELECT value FROM kv WHERE key=?", (reservation_key,)).fetchone()
        if row is None:
            return
        try:
            reservation = json.loads(row[0])
        except (TypeError, ValueError):
            reservation = {}
        tenant = str(reservation.get("tenant") or "")
        amount = reservation.get("amount")
        try:
            amount_value = float(amount)
        except (TypeError, ValueError):
            amount_value = 0.0
        if tenant and math.isfinite(amount_value) and amount_value > 0:
            budget_row = self._conn.execute(
                "SELECT value FROM kv WHERE key=?", (f"budget:{tenant}",)
            ).fetchone()
            if budget_row is not None:
                try:
                    state = json.loads(budget_row[0])
                except (TypeError, ValueError):
                    state = {}
                if isinstance(state, dict):
                    reserved = state.get("reserved", 0.0)
                    try:
                        reserved_value = float(reserved)
                    except (TypeError, ValueError):
                        reserved_value = 0.0
                    if not math.isfinite(reserved_value):
                        reserved_value = 0.0
                    state["reserved"] = max(0.0, reserved_value - amount_value)
                    self._conn.execute(
                        "UPDATE kv SET value=?,updated_at=? WHERE key=?",
                        (json.dumps(state), _now(), f"budget:{tenant}"),
                    )
        self._conn.execute("DELETE FROM kv WHERE key=?", (reservation_key,))

    def delete_task_record(self, task_id: str) -> None:
        """Remove an unusable task, its input payload, and linked idempotency keys."""
        task_key = f"inference_task:{task_id}"
        input_key = f"inference_task_input:{task_id}"
        with _lock:
            assert self._conn
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._release_reservation_locked(task_id)
                self._conn.execute("DELETE FROM kv WHERE key IN (?, ?)", (task_key, input_key))
                rows = self._conn.execute(
                    "SELECT key,value FROM kv WHERE key LIKE 'idempotency:%'"
                ).fetchall()
                for key, raw in rows:
                    try:
                        value = json.loads(raw)
                    except (TypeError, ValueError):
                        self._conn.execute("DELETE FROM kv WHERE key=?", (key,))
                        continue
                    if isinstance(value, dict) and str(value.get("id") or "") == task_id:
                        self._conn.execute("DELETE FROM kv WHERE key=?", (key,))
                self._conn.commit()
            except Exception:
                self._rollback_quietly()
                raise

    def kv_list(self, prefix: str) -> dict[str, Any]:
        """Return persisted JSON values whose keys start with prefix."""
        with _lock:
            assert self._conn
            rows = self._conn.execute(
                "SELECT key,value FROM kv WHERE substr(key,1,?) = ?", (len(prefix), prefix)
            ).fetchall()
        result: dict[str, Any] = {}
        for key, value in rows:
            try:
                result[str(key)] = json.loads(value)
            except ValueError:
                continue
        return result

    def next_queued_task_id(self) -> str | None:
        """Return the oldest persisted queued task for idle gateway workers."""
        prefix = "inference_task:"
        with _lock:
            assert self._conn
            rows = self._conn.execute(
                "SELECT key,value FROM kv WHERE substr(key,1,?)=? ORDER BY updated_at ASC",
                (len(prefix), prefix),
            ).fetchall()
        for key, raw in rows:
            try:
                value = json.loads(raw)
            except (TypeError, ValueError):
                continue
            if isinstance(value, dict) and value.get("status") == "queued":
                return str(value.get("id") or str(key)[len(prefix) :])
        return None

    def claim_next_queued_task(
        self, worker_pid: int, worker_id: str | None = None
    ) -> dict[str, Any] | None:
        """Atomically claim the oldest queued task so concurrent workers never race it."""
        prefix = "inference_task:"
        with _lock:
            assert self._conn
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                rows = self._conn.execute(
                    "SELECT key,value FROM kv WHERE substr(key,1,?)=? ORDER BY updated_at ASC",
                    (len(prefix), prefix),
                ).fetchall()
                for key, raw in rows:
                    try:
                        job = json.loads(raw)
                    except (TypeError, ValueError):
                        continue
                    if not isinstance(job, dict) or job.get("status") != "queued":
                        continue
                    job["status"] = "routing"
                    job["started_at"] = _now_str()
                    metadata = job.setdefault("metadata", {})
                    if not isinstance(metadata, dict):
                        metadata = {}
                        job["metadata"] = metadata
                    metadata.update(
                        {
                            "worker_pid": str(worker_pid),
                            "worker_id": worker_id or str(worker_pid),
                            "heartbeat_at": _now_str(),
                        }
                    )
                    self._conn.execute(
                        "UPDATE kv SET value=?,updated_at=? WHERE key=?",
                        (json.dumps(job), _now(), key),
                    )
                    self._conn.commit()
                    return job
                self._conn.commit()
                return None
            except Exception:
                self._rollback_quietly()
                raise

    def next_terminal_task_to_finalize(self) -> dict[str, Any] | None:
        """Return one terminal task whose finalizer is absent or its lease expired."""
        now = _now()
        prefix = "inference_task:"
        with _lock:
            assert self._conn
            rows = self._conn.execute(
                "SELECT key,value FROM kv WHERE substr(key,1,?)=? ORDER BY updated_at ASC",
                (len(prefix), prefix),
            ).fetchall()
        for key, raw in rows:
            try:
                job = json.loads(raw)
            except (TypeError, ValueError):
                continue
            if not isinstance(job, dict) or job.get("status") not in {
                "succeeded",
                "failed",
                "cancelled",
            }:
                continue
            job.setdefault("id", str(key)[len(prefix) :])
            metadata = job.get("metadata")
            if not isinstance(metadata, dict):
                metadata = {}
                job["metadata"] = metadata
            if metadata.get("finalized_at"):
                continue
            try:
                lease_expires = float(metadata.get("finalizer_expires_at") or 0)
            except (TypeError, ValueError, OverflowError):
                lease_expires = 0
            if lease_expires <= now:
                return job
        return None

    def recover_stale_tasks(self, stale_after_seconds: float) -> list[str]:
        """Fail tasks whose owning worker stopped refreshing its heartbeat."""
        now = _now()
        cutoff = now - max(60.0, stale_after_seconds)
        recovered: list[str] = []
        prefix = "inference_task:"
        with _lock:
            assert self._conn
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                rows = self._conn.execute(
                    "SELECT key,value,updated_at FROM kv "
                    "WHERE substr(key,1,?)=? AND updated_at < ?",
                    (len(prefix), prefix, cutoff),
                ).fetchall()
                for key, raw, _updated_at in rows:
                    try:
                        job = json.loads(raw)
                    except (TypeError, ValueError):
                        continue
                    if not isinstance(job, dict) or job.get("status") not in {
                        "routing",
                        "running",
                    }:
                        continue
                    task_id = str(job.get("id") or str(key)[len(prefix) :])
                    job["status"] = "failed"
                    job["error"] = {
                        "code": "WORKER_RESTARTED",
                        "message": "Task worker stopped refreshing its heartbeat",
                        "retryable": True,
                    }
                    job["completed_at"] = _now_str()
                    self._conn.execute(
                        "UPDATE kv SET value=?,updated_at=? WHERE key=?",
                        (json.dumps(job), now, key),
                    )
                    recovered.append(task_id)
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return recovered

    def claim_task(
        self, task_id: str, worker_pid: int, worker_id: str | None = None
    ) -> dict[str, Any] | None:
        """Atomically claim a queued job so gateway workers cannot execute it twice."""
        key = f"inference_task:{task_id}"
        with _lock:
            assert self._conn
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
                if row is None:
                    self._conn.rollback()
                    return None
                try:
                    job = json.loads(row[0])
                except (TypeError, ValueError):
                    self._conn.rollback()
                    return None
                if not isinstance(job, dict) or job.get("status") != "queued":
                    self._conn.rollback()
                    return None
                job["status"] = "routing"
                job["started_at"] = _now_str()
                job.setdefault("metadata", {}).update(
                    {
                        "worker_pid": str(worker_pid),
                        "worker_id": worker_id or str(worker_pid),
                        "heartbeat_at": _now_str(),
                    }
                )
                self._conn.execute(
                    "UPDATE kv SET value=?,updated_at=? WHERE key=?",
                    (json.dumps(job), _now(), key),
                )
                self._conn.commit()
                return job
            except Exception:
                self._conn.rollback()
                raise

    def claim_task_finalization(
        self, task_id: str, owner: str, lease_seconds: float = 60.0
    ) -> bool:
        """Claim terminal-task cleanup so only one live worker sends its callback."""
        import math

        if not owner or not math.isfinite(lease_seconds) or lease_seconds <= 0:
            raise ValueError("finalizer owner and finite positive lease are required")
        key = f"inference_task:{task_id}"
        now = _now()
        with _lock:
            assert self._conn
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
                if row is None:
                    self._conn.rollback()
                    return False
                try:
                    job = json.loads(row[0])
                except (TypeError, ValueError):
                    self._conn.rollback()
                    return False
                if not isinstance(job, dict) or job.get("status") not in {
                    "succeeded",
                    "failed",
                    "cancelled",
                }:
                    self._conn.rollback()
                    return False
                job.setdefault("id", task_id)
                metadata = job.get("metadata")
                if not isinstance(metadata, dict):
                    metadata = {}
                    job["metadata"] = metadata
                if metadata.get("finalized_at"):
                    self._conn.rollback()
                    return False
                current_owner = metadata.get("finalizer_owner")
                try:
                    lease_expires = float(metadata.get("finalizer_expires_at") or 0)
                except (TypeError, ValueError, OverflowError):
                    lease_expires = 0
                if current_owner and current_owner != owner and lease_expires > now:
                    self._conn.rollback()
                    return False
                metadata["finalizer_owner"] = owner
                metadata["finalizer_expires_at"] = str(now + lease_seconds)
                self._conn.execute(
                    "UPDATE kv SET value=?,updated_at=? WHERE key=?",
                    (json.dumps(job), now, key),
                )
                self._conn.commit()
                return True
            except Exception:
                self._conn.rollback()
                raise

    def defer_task_finalization(
        self, task_id: str, owner: str, delay_seconds: float, error: str
    ) -> bool:
        """Keep a terminal task unfinalized and delay the next delivery attempt."""
        key = f"inference_task:{task_id}"
        now = _now()
        delay = max(1.0, min(300.0, float(delay_seconds)))
        with _lock:
            assert self._conn
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
                if row is None:
                    self._conn.commit()
                    return False
                try:
                    job = json.loads(row[0])
                except (TypeError, ValueError):
                    self._conn.commit()
                    return False
                if not isinstance(job, dict):
                    self._conn.commit()
                    return False
                metadata = job.setdefault("metadata", {})
                if not isinstance(metadata, dict):
                    metadata = {}
                    job["metadata"] = metadata
                if metadata.get("finalizer_owner") != owner or metadata.get("finalized_at"):
                    self._conn.commit()
                    return False
                attempts = int(metadata.get("callback_attempts") or 0) + 1
                metadata["callback_attempts"] = str(attempts)
                metadata["callback_last_error"] = str(error)[:300]
                metadata["finalizer_expires_at"] = str(now + delay)
                metadata.pop("finalizer_owner", None)
                self._conn.execute(
                    "UPDATE kv SET value=?,updated_at=? WHERE key=?",
                    (json.dumps(job), now, key),
                )
                self._conn.commit()
                return True
            except Exception:
                self._rollback_quietly()
                raise

    def complete_task_finalization(self, task_id: str, owner: str) -> bool:
        """Mark terminal cleanup complete only for the worker holding its lease."""
        key = f"inference_task:{task_id}"
        with _lock:
            assert self._conn
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
                if row is None:
                    self._conn.rollback()
                    return False
                try:
                    job = json.loads(row[0])
                except (TypeError, ValueError):
                    self._conn.rollback()
                    return False
                if not isinstance(job, dict):
                    self._conn.rollback()
                    return False
                metadata = job.get("metadata")
                if not isinstance(metadata, dict) or metadata.get("finalizer_owner") != owner:
                    self._conn.rollback()
                    return False
                metadata["finalized_at"] = _now_str()
                metadata.pop("finalizer_owner", None)
                metadata.pop("finalizer_expires_at", None)
                self._conn.execute(
                    "UPDATE kv SET value=?,updated_at=? WHERE key=?",
                    (json.dumps(job), _now(), key),
                )
                self._conn.commit()
                return True
            except Exception:
                self._conn.rollback()
                raise

    def reserve_budget(self, tenant: str, task_id: str, amount: float, limit: float) -> bool:
        """Atomically reserve estimated spend against a tenant USD budget.

        BEGIN IMMEDIATE takes the SQLite write lock before the read, so the
        check-and-reserve is atomic across processes (the in-process lock
        alone allowed concurrent workers to double-spend the budget).
        """
        if not math.isfinite(amount) or amount < 0 or not math.isfinite(limit) or limit < 0:
            raise ValueError("budget amount and limit must be finite and non-negative")
        with _lock:
            assert self._conn
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                reservation_key = f"budget_reservation:{task_id}"
                existing = self._conn.execute(
                    "SELECT value FROM kv WHERE key=?", (reservation_key,)
                ).fetchone()
                if existing:
                    self._conn.commit()
                    return True
                budget_key = f"budget:{tenant}"
                row = self._conn.execute(
                    "SELECT value FROM kv WHERE key=?", (budget_key,)
                ).fetchone()
                state = json.loads(row[0]) if row else {"spent": 0.0, "reserved": 0.0}
                spent = float(state.get("spent", 0.0))
                reserved = float(state.get("reserved", 0.0))
                if not math.isfinite(spent) or spent < 0:
                    spent = 0.0
                if not math.isfinite(reserved) or reserved < 0:
                    reserved = 0.0
                if spent + reserved + amount > limit:
                    self._conn.rollback()
                    return False
                state["spent"] = spent
                state["reserved"] = reserved + amount
                state["limit"] = limit
                now = _now()
                self._conn.execute(
                    "INSERT INTO kv(key,value,updated_at) VALUES(?,?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value,updated_at=excluded.updated_at",
                    (budget_key, json.dumps(state), now),
                )
                self._conn.execute(
                    "INSERT INTO kv(key,value,updated_at) VALUES(?,?,?)",
                    (reservation_key, json.dumps({"tenant": tenant, "amount": amount}), now),
                )
                self._conn.commit()
                return True
            except Exception:
                self._rollback_quietly()
                raise

    def settle_budget(self, task_id: str, actual: float) -> None:
        """Release a reservation and atomically book the final USD spend."""
        actual_value = (
            float(actual) if isinstance(actual, (int, float)) and math.isfinite(actual) else 0.0
        )
        actual_value = max(0.0, actual_value)
        with _lock:
            assert self._conn
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                key = f"budget_reservation:{task_id}"
                row = self._conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
                if row is None:
                    self._conn.commit()
                    return
                reservation = json.loads(row[0])
                budget_key = f"budget:{reservation['tenant']}"
                budget_row = self._conn.execute(
                    "SELECT value FROM kv WHERE key=?", (budget_key,)
                ).fetchone()
                state = json.loads(budget_row[0]) if budget_row else {"spent": 0.0, "reserved": 0.0}
                reserved = float(state.get("reserved", 0))
                spent = float(state.get("spent", 0))
                reserved_amount = float(reservation.get("amount", 0))
                if not math.isfinite(reserved) or reserved < 0:
                    reserved = 0.0
                if not math.isfinite(spent) or spent < 0:
                    spent = 0.0
                if not math.isfinite(reserved_amount) or reserved_amount < 0:
                    reserved_amount = 0.0
                state["reserved"] = max(0.0, reserved - reserved_amount)
                state["spent"] = spent + actual_value
                now = _now()
                self._conn.execute(
                    "INSERT INTO kv(key,value,updated_at) VALUES(?,?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value,updated_at=excluded.updated_at",
                    (budget_key, json.dumps(state), now),
                )
                self._conn.execute("DELETE FROM kv WHERE key=?", (key,))
                self._conn.commit()
            except Exception:
                self._rollback_quietly()
                raise

    def incr(self, key: str, amount: int = 1) -> int:
        with _lock:
            assert self._conn
            try:
                self._conn.execute(
                    "INSERT INTO counters(key,count,updated_at) VALUES(?,?,?) "
                    "ON CONFLICT(key) DO UPDATE SET count=count+?, updated_at=excluded.updated_at",
                    (key, amount, _now(), amount),
                )
                row = self._conn.execute(
                    "SELECT count FROM counters WHERE key=?", (key,)
                ).fetchone()
                self._conn.commit()
            except Exception:
                self._rollback_quietly()
                raise
        return int(row[0]) if row else amount

    def get_count(self, key: str) -> int:
        with _lock:
            assert self._conn
            row = self._conn.execute("SELECT count FROM counters WHERE key=?", (key,)).fetchone()
        return int(row[0]) if row else 0

    def append_tenant_token_event(self, tenant: str, ts: float, tokens: int) -> None:
        """Persist one rolling-quota token event (survives restart, shared
        across workers). Stored as a capped JSON list under one kv key,
        updated under BEGIN IMMEDIATE so concurrent appends cannot lose
        events. Entries older than 31 days are pruned (the longest
        suggested quota period is 30 days)."""
        import json

        if not tenant or tokens <= 0:
            return
        key = f"tenant_token_events:{tenant}"
        cutoff = ts - 31 * 86400
        with _lock:
            assert self._conn
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
                events: list[Any] = []
                if row:
                    try:
                        loaded = json.loads(row[0])
                        if isinstance(loaded, list):
                            events = loaded
                    except ValueError:
                        events = []
                events = [
                    e
                    for e in events
                    if isinstance(e, list) and len(e) == 2 and float(e[0]) >= cutoff
                ]
                events.append([float(ts), int(tokens)])
                if len(events) > 5000:
                    # Never drop still-in-window tokens: fold overflow into the
                    # oldest retained bucket at the newest dropped timestamp
                    # (conservative: extends expiry slightly rather than granting quota).
                    dropped = events[:-5000]
                    kept = events[-5000:]
                    extra = sum(int(e[1]) for e in dropped)
                    if kept and extra > 0:
                        kept[0] = [
                            max(float(kept[0][0]), float(dropped[-1][0])),
                            int(kept[0][1]) + extra,
                        ]
                    events = kept
                self._conn.execute(
                    "INSERT INTO kv(key,value,updated_at) VALUES(?,?,?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                    (key, json.dumps(events), _now()),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def tenant_token_events(self, tenant: str) -> list[tuple[float, int]]:
        """All persisted rolling-quota token events for a tenant, oldest first."""
        import json

        with _lock:
            assert self._conn
            row = self._conn.execute(
                "SELECT value FROM kv WHERE key=?", (f"tenant_token_events:{tenant}",)
            ).fetchone()
        if not row:
            return []
        try:
            loaded = json.loads(row[0])
        except ValueError:
            return []
        if not isinstance(loaded, list):
            return []
        out: list[tuple[float, int]] = []
        for e in loaded:
            if isinstance(e, list) and len(e) == 2:
                try:
                    out.append((float(e[0]), int(e[1])))
                except (TypeError, ValueError):
                    continue
        return sorted(out)

    def _maybe_prune_hits(self, ts: float) -> None:
        """Periodically drop expired hits for *all* keys without using a caller's window."""
        assert self._conn
        self._hits_since_prune += 1
        if self._hits_since_prune % 256:
            return
        self._conn.execute(
            "DELETE FROM hits WHERE (expires_at IS NOT NULL AND expires_at <= ?) "
            "OR (expires_at IS NULL AND ts < ?)",
            (ts, ts - 31 * 86400),
        )

    def hit(self, key: str, ts: float, window_seconds: float, limit: int) -> bool:
        """Record an allowed hit; return True if `key` is within `limit` inside `window`.

        Delegates to `check_and_hit` so rejected attempts are not inserted
        (inserting first inflated the window and pushed out the retry point).
        """
        allowed, _retry_after, _count = self.check_and_hit(key, ts, window_seconds, limit)
        return allowed

    def check_and_hit(
        self, key: str, ts: float, window_seconds: float, limit: int
    ) -> tuple[bool, float, int]:
        """Check-then-record within rolling `window_seconds`; rejected hits aren't recorded.

        Returns `(allowed, retry_after_seconds, count_in_window)`. `retry_after`
        is accurate (rounded-up earliest in-window expiry) when rejected.
        """
        with _lock:
            assert self._conn
            try:
                self._conn.execute(
                    "DELETE FROM hits WHERE key=? AND (ts < ? OR (expires_at IS NOT NULL AND expires_at <= ?))",
                    (key, ts - window_seconds, ts),
                )
                self._maybe_prune_hits(ts)
                oldest_rows = self._conn.execute(
                    "SELECT ts FROM hits WHERE key=? ORDER BY ts ASC LIMIT 1", (key,)
                ).fetchall()
                count = int(
                    self._conn.execute("SELECT COUNT(*) FROM hits WHERE key=?", (key,)).fetchone()[
                        0
                    ]
                )
                if count >= limit:
                    retry_after = 1.0
                    if oldest_rows:
                        retry_after = max(0.0, float(oldest_rows[0][0]) + window_seconds - ts)
                    self._conn.commit()
                    return False, float(math.ceil(retry_after)), count
                self._conn.execute(
                    "INSERT INTO hits(key,ts,expires_at) VALUES(?,?,?)",
                    (key, ts, ts + window_seconds),
                )
                self._conn.commit()
            except Exception:
                self._rollback_quietly()
                raise
        return True, 0.0, count + 1

    def _ensure_run_indexes(self) -> None:
        """Expression indexes for tenant/model run filtering (best effort).

        Requires SQLite JSON1 (bundled in supported CPython builds); on
        builds without it, list_runs falls back to Python-side filtering.
        """
        with _lock:
            assert self._conn
            try:
                self._conn.execute(
                    "CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY AUTOINCREMENT, data TEXT NOT NULL, created_at TEXT)"
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_runs_tenant ON runs (json_extract(data, '$.tenant'))"
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_runs_model ON runs (json_extract(data, '$.model'))"
                )
                self._conn.commit()
            except sqlite3.Error:
                self._rollback_quietly()

    def append_run(self, item: dict[str, Any]) -> None:
        with _lock:
            assert self._conn
            try:
                self._conn.execute(
                    "CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY AUTOINCREMENT, data TEXT NOT NULL, created_at TEXT)"
                )
                self._conn.execute(
                    "INSERT INTO runs(data, created_at) VALUES(?, ?)",
                    (json.dumps(item, ensure_ascii=False), item.get("created_at") or _now_str()),
                )
                self._conn.commit()
            except Exception:
                self._rollback_quietly()
                raise
            self._appends_since_prune += 1
            if self._appends_since_prune >= 1000:
                self._appends_since_prune = 0
                self._prune_runs_locked()

    def record_run_once(
        self, item: dict[str, Any], *, tenant: str | None, tokens: int, ts: float
    ) -> bool:
        """Persist a run, tenant token counter and rolling event atomically and idempotently."""
        run_id = str(item.get("run_id") or "")
        key = f"tenant_token_events:{tenant}" if tenant else ""
        cutoff = ts - 31 * 86400
        with _lock:
            assert self._conn
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY AUTOINCREMENT, data TEXT NOT NULL, created_at TEXT)"
                )
                if run_id:
                    existing = self._conn.execute(
                        "SELECT 1 FROM runs WHERE json_extract(data, '$.run_id') = ? LIMIT 1",
                        (run_id,),
                    ).fetchone()
                    if existing is not None:
                        self._conn.commit()
                        return False
                self._conn.execute(
                    "INSERT INTO runs(data, created_at) VALUES(?, ?)",
                    (json.dumps(item, ensure_ascii=False), item.get("created_at") or _now_str()),
                )
                if tenant and tokens > 0:
                    self._conn.execute(
                        "INSERT INTO counters(key,count,updated_at) VALUES(?,?,?) "
                        "ON CONFLICT(key) DO UPDATE SET count=count+?, updated_at=excluded.updated_at",
                        (f"tenant_tokens:{tenant}", tokens, _now(), tokens),
                    )
                    row = self._conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
                    events: list[Any] = []
                    if row:
                        try:
                            loaded = json.loads(row[0])
                            if isinstance(loaded, list):
                                events = loaded
                        except (TypeError, ValueError):
                            events = []
                    events = [
                        e
                        for e in events
                        if isinstance(e, list) and len(e) == 2 and float(e[0]) >= cutoff
                    ]
                    events.append([float(ts), int(tokens)])
                    if len(events) > 5000:
                        dropped = events[:-5000]
                        kept = events[-5000:]
                        extra = sum(int(e[1]) for e in dropped)
                        if kept and extra > 0:
                            kept[0] = [
                                max(float(kept[0][0]), float(dropped[-1][0])),
                                int(kept[0][1]) + extra,
                            ]
                        events = kept
                    self._conn.execute(
                        "INSERT INTO kv(key,value,updated_at) VALUES(?,?,?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                        (key, json.dumps(events), _now()),
                    )
                self._conn.commit()
            except Exception:
                self._rollback_quietly()
                raise
            self._appends_since_prune += 1
            if self._appends_since_prune >= 1000:
                self._appends_since_prune = 0
                self._prune_runs_locked()
        return True

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with _lock:
            assert self._conn
            try:
                row = self._conn.execute(
                    "SELECT data FROM runs WHERE json_extract(data, '$.run_id') = ? "
                    "OR json_extract(data, '$.request_id') = ? ORDER BY id DESC LIMIT 1",
                    (run_id, run_id),
                ).fetchone()
            except sqlite3.Error:
                row = None
        if row is not None:
            try:
                value = json.loads(row[0])
                if isinstance(value, dict):
                    return value
            except (TypeError, ValueError):
                pass
        for item in self.list_runs(limit=50_000):
            if item.get("run_id") == run_id or item.get("request_id") == run_id:
                return item
        return None

    def _prune_runs_locked(self) -> None:
        """Bound table growth: keep the newest 50k runs. Caller holds _lock."""
        assert self._conn
        try:
            excess = self._conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] - 50_000
            if excess > 0:
                self._conn.execute(
                    "DELETE FROM runs WHERE id IN (SELECT id FROM runs ORDER BY id ASC LIMIT ?)",
                    (excess,),
                )
                self._conn.commit()
        except sqlite3.Error:
            pass

    def _run_where(
        self, model: str | None, tenant: str | None, kind: str | None = None
    ) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if tenant:
            clauses.append("json_extract(data, '$.tenant') = ?")
            params.append(tenant)
        if model:
            clauses.append("json_extract(data, '$.model') = ?")
            params.append(model)
        if kind:
            clauses.append("json_extract(data, '$.kind') = ?")
            params.append(kind)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        return where, params

    def list_runs(
        self,
        *,
        limit: int = 100,
        model: str | None = None,
        tenant: str | None = None,
        kind: str | None = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        with _lock:
            assert self._conn
            try:
                self._conn.execute(
                    "CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY AUTOINCREMENT, data TEXT NOT NULL, created_at TEXT)"
                )
                where, params = self._run_where(model, tenant, kind)
                rows = self._conn.execute(
                    f"SELECT data FROM runs{where} ORDER BY id DESC LIMIT ? OFFSET ?",
                    (*params, max(1, limit), max(0, offset)),
                ).fetchall()
            except sqlite3.Error:
                # No JSON1 (or other SQL issue): fall back to a bounded scan
                # with Python-side filtering over the newest rows.
                try:
                    rows = self._conn.execute(
                        "SELECT data FROM runs ORDER BY id DESC LIMIT ?",
                        (max(1, limit + offset) * 10,),
                    ).fetchall()
                except sqlite3.Error:
                    return []
                return self._filter_run_rows(
                    rows, model=model, tenant=tenant, kind=kind, limit=limit, offset=offset
                )
        out = []
        for (data,) in rows:
            try:
                out.append(json.loads(data))
            except ValueError:
                continue
        return out

    @staticmethod
    def _filter_run_rows(
        rows: Any,
        *,
        model: str | None,
        tenant: str | None,
        kind: str | None = None,
        limit: int,
        offset: int,
    ) -> list[dict[str, Any]]:
        out = []
        for (data,) in rows:
            try:
                item = json.loads(data)
            except ValueError:
                continue
            if model and item.get("model") != model:
                continue
            if tenant and item.get("tenant") != tenant:
                continue
            if kind and item.get("kind") != kind:
                continue
            out.append(item)
        return out[offset : offset + max(1, limit)]

    def count_runs(
        self,
        *,
        model: str | None = None,
        tenant: str | None = None,
        kind: str | None = None,
    ) -> int:
        with _lock:
            assert self._conn
            try:
                where, params = self._run_where(model, tenant, kind)
                row = self._conn.execute(f"SELECT COUNT(*) FROM runs{where}", params).fetchone()
                return int(row[0]) if row else 0
            except sqlite3.Error:
                rows = self._filter_run_rows(
                    self._conn.execute("SELECT data FROM runs").fetchall(),
                    model=model,
                    tenant=tenant,
                    kind=kind,
                    limit=1 << 62,
                    offset=0,
                )
                return len(rows)

    def close(self) -> None:
        global _store
        with _lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
        with _store_lock:
            if _store is self:
                _store = None


def _now_str() -> str:
    import datetime

    return datetime.datetime.now(datetime.UTC).isoformat()


def _now() -> float:

    return time.time()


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
