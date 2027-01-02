"""SQLite shared-store base: schema, connection lifecycle and helpers."""

from __future__ import annotations

import os
import sqlite3
import threading
import time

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


def _now_str() -> str:
    import datetime

    return datetime.datetime.now(datetime.UTC).isoformat()


def _now() -> float:
    return time.time()


class SharedStoreBase:
    """Connection lifecycle shared by the SQLite store mixins."""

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

    def _ensure_run_indexes(self) -> None:
        raise NotImplementedError
