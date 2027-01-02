"""Shared SQLite key/value, counters, admission leases and sliding-window hits."""

from __future__ import annotations

import json
import math
from typing import Any

from inference.shared_store_base import SharedStoreBase, _lock, _now


class SharedKvMixin(SharedStoreBase):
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
