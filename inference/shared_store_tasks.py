"""Shared SQLite task submission, idempotency, leases and budget reservations."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from typing import Any

from inference.shared_store_base import SharedStoreBase, _lock, _now, _now_str


class SharedTaskMixin(SharedStoreBase):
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
