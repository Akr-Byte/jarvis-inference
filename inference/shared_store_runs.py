"""Shared SQLite durable run history and aggregation."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from inference.shared_store_base import SharedStoreBase, _lock, _now, _now_str


class SharedRunMixin(SharedStoreBase):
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
