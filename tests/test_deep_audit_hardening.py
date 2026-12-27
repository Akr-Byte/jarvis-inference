from __future__ import annotations

import math

import pytest

from inference.provider_config import ProviderConfigError, parse_provider_document
from inference.shared_store import SharedStore


def _provider_document(timeout: float) -> dict:
    return {
        "providers": {
            "local": {
                "type": "ollama",
                "base_url": "http://127.0.0.1:11434",
                "timeout_seconds": timeout,
            }
        },
        "models": {"local-chat": {"provider": "local"}},
    }


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_provider_timeout_rejects_non_finite_values(value: float) -> None:
    with pytest.raises(ProviderConfigError, match="positive number"):
        parse_provider_document(_provider_document(value))


def test_prune_task_records_expires_terminal_jobs_and_idempotency_keys(tmp_path) -> None:
    store = SharedStore(str(tmp_path / "retention.sqlite"))
    try:
        store.kv_set(
            "inference_task:old",
            {"status": "succeeded", "id": "old"},
        )
        store.kv_set("inference_task_input:old", {"prompt": "sensitive"})
        store.kv_set(
            "inference_task:active",
            {"status": "running", "id": "active"},
        )
        store.kv_set("idempotency:tenant:key", {"id": "old"})
        store._conn.execute(
            "UPDATE kv SET updated_at=? WHERE key IN (?, ?, ?)",
            (100.0, "inference_task:old", "inference_task_input:old", "idempotency:tenant:key"),
        )
        store._conn.commit()

        result = store.prune_task_records(
            now=1000.0,
            retention_seconds=100,
            idempotency_retention_seconds=100,
            max_terminal_records=10,
        )

        assert result == {"tasks": 1, "idempotency_keys": 1}
        assert store.kv_get("inference_task:old") is None
        assert store.kv_get("inference_task_input:old") is None
        assert store.kv_get("inference_task:active")["status"] == "running"
    finally:
        store.close()


def test_prune_task_records_enforces_terminal_count_cap(tmp_path) -> None:
    store = SharedStore(str(tmp_path / "retention-cap.sqlite"))
    try:
        for index in range(3):
            store.kv_set(
                f"inference_task:job-{index}",
                {"status": "succeeded", "id": f"job-{index}"},
            )
            store._conn.execute(
                "UPDATE kv SET updated_at=? WHERE key=?",
                (float(index + 1), f"inference_task:job-{index}"),
            )
        store._conn.commit()

        result = store.prune_task_records(
            now=100.0,
            retention_seconds=1000,
            idempotency_retention_seconds=1000,
            max_terminal_records=2,
        )

        assert result["tasks"] == 1
        assert store.kv_get("inference_task:job-0") is None
        assert store.kv_get("inference_task:job-1") is not None
        assert store.kv_get("inference_task:job-2") is not None
    finally:
        store.close()
