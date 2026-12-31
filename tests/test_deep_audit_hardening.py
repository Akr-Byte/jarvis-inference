from __future__ import annotations

import asyncio
import math
import multiprocessing
from concurrent.futures import ThreadPoolExecutor

import pytest

from inference.admission import WeightedAdmission
from inference.config import _validate_limits, settings
from inference.errors import InferenceError
from inference.provider_config import ProviderConfigError, parse_provider_document
from inference.shared_store import SharedStore
from inference.task_contracts import TaskJob, TaskRequest
from inference.task_jobs import (
    _INPUTS,
    _MEMORY,
    TaskManager,
    _adaptive_batch_parallelism,
    _notify_callback,
)


def _acquire_shared_lease_in_process(path, barrier, results, owner) -> None:
    store = SharedStore(path)
    try:
        barrier.wait(timeout=10)
        results.put(store.acquire_admission_lease("global", owner, 1, 60))
    finally:
        store.close()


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
        store.kv_set("inference_task:old", {"status": "succeeded", "id": "old"})
        store.kv_set("inference_task_input:old", {"prompt": "sensitive"})
        store.kv_set("inference_task:active", {"status": "running", "id": "active"})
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


def test_prune_task_records_removes_idempotency_for_pruned_jobs(tmp_path) -> None:
    store = SharedStore(str(tmp_path / "retention-idempotency.sqlite"))
    try:
        store.kv_set("inference_task:old", {"status": "succeeded", "id": "old"})
        store.kv_set("inference_task_input:old", {"prompt": "payload"})
        store.kv_set("idempotency:tenant:key", {"id": "old", "fingerprint": "same"})
        store._conn.execute(
            "UPDATE kv SET updated_at=1 WHERE key IN (?, ?, ?)",
            (
                "inference_task:old",
                "inference_task_input:old",
                "idempotency:tenant:key",
            ),
        )
        store._conn.commit()
        store.prune_task_records(
            now=1000,
            retention_seconds=100,
            idempotency_retention_seconds=5000,
            max_terminal_records=10,
        )
        assert store.kv_get("inference_task:old") is None
        assert store.kv_get("inference_task_input:old") is None
        assert store.kv_get("idempotency:tenant:key") is None
    finally:
        store.close()


def test_prune_task_records_ignores_valid_non_object_json_rows(tmp_path) -> None:
    store = SharedStore(str(tmp_path / "retention-shape.sqlite"))
    try:
        store.kv_set("inference_task:unexpected-shape", ["not", "a", "job"])
        result = store.prune_task_records(
            now=1000.0,
            retention_seconds=100,
            idempotency_retention_seconds=100,
            max_terminal_records=10,
        )
        assert result["tasks"] == 0
        assert store.kv_get("inference_task:unexpected-shape") is None
    finally:
        store.close()


def test_prune_task_records_removes_malformed_json_rows(tmp_path) -> None:
    store = SharedStore(str(tmp_path / "retention-malformed.sqlite"))
    try:
        store._conn.execute(
            "INSERT INTO kv(key,value,updated_at) VALUES(?,?,?)",
            ("inference_task:broken", "{not-json", 1.0),
        )
        store.kv_set("inference_task_input:broken", {"payload": "orphan"})
        store.kv_set("idempotency:tenant:broken", {"id": "broken"})
        store._conn.execute(
            "INSERT INTO kv(key,value,updated_at) VALUES(?,?,?)",
            ("idempotency:malformed", "{not-json", 1.0),
        )
        store._conn.commit()
        result = store.prune_task_records(
            now=1000,
            retention_seconds=100,
            idempotency_retention_seconds=5000,
            max_terminal_records=10,
        )
        assert result == {"tasks": 0, "idempotency_keys": 2}
        assert store.kv_get("inference_task:broken") is None
        assert store.kv_get("inference_task_input:broken") is None
        assert store.kv_get("idempotency:tenant:broken") is None
    finally:
        store.close()


def test_default_runtime_limits_allow_documented_zero_sentinels() -> None:
    _validate_limits()


def test_prune_task_records_enforces_terminal_count_cap(tmp_path) -> None:
    store = SharedStore(str(tmp_path / "retention-cap.sqlite"))
    try:
        for index in range(3):
            key = f"inference_task:job-{index}"
            store.kv_set(key, {"status": "succeeded", "id": f"job-{index}"})
            store._conn.execute("UPDATE kv SET updated_at=? WHERE key=?", (float(index + 1), key))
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


def test_runtime_limits_reject_non_finite_memory_budget(monkeypatch) -> None:
    monkeypatch.setattr(settings, "memory_budget_gb", math.nan)
    with pytest.raises(RuntimeError, match="MEMORY_BUDGET_GB.*finite"):
        _validate_limits()


def test_expired_jobs_do_not_consume_the_recent_record_cap(tmp_path) -> None:
    store = SharedStore(str(tmp_path / "retention-mixed.sqlite"))
    try:
        store.kv_set("inference_task:expired", {"status": "succeeded", "id": "expired"})
        store._conn.execute(
            "UPDATE kv SET updated_at=? WHERE key=?", (1.0, "inference_task:expired")
        )
        for index in range(2):
            key = f"inference_task:recent-{index}"
            store.kv_set(key, {"status": "succeeded", "id": key})
            store._conn.execute("UPDATE kv SET updated_at=? WHERE key=?", (900.0 + index, key))
        store._conn.commit()
        result = store.prune_task_records(
            now=1000.0,
            retention_seconds=100,
            idempotency_retention_seconds=1000,
            max_terminal_records=2,
        )
        assert result["tasks"] == 1
        assert store.kv_get("inference_task:expired") is None
        assert store.kv_get("inference_task:recent-0") is not None
        assert store.kv_get("inference_task:recent-1") is not None
    finally:
        store.close()


@pytest.mark.asyncio
async def test_task_execution_does_not_fall_back_when_shared_store_is_unavailable(
    monkeypatch,
) -> None:
    manager = TaskManager()
    job = TaskJob(id="shared-store-unavailable", kind="chat")
    _MEMORY[job.id] = job.model_dump(mode="json")
    _INPUTS[job.id] = {"kind": "chat", "input": {"messages": []}}
    monkeypatch.setattr("inference.task_jobs._store", lambda: None)
    monkeypatch.setattr("inference.task_jobs.shared_store_path", lambda: "/tmp/inference.sqlite")
    try:
        await manager._execute(job.id)
        assert _MEMORY[job.id]["status"] == "queued"
    finally:
        _MEMORY.pop(job.id, None)
        _INPUTS.pop(job.id, None)


@pytest.mark.asyncio
async def test_memory_backlog_drains_without_shared_store(monkeypatch) -> None:
    from inference.task_jobs import _INPUTS, _MEMORY

    _MEMORY.clear()
    _INPUTS.clear()
    manager = TaskManager()
    monkeypatch.setattr("inference.task_jobs._store", lambda: None)
    monkeypatch.setattr("inference.task_jobs.shared_store_path", lambda: None)
    monkeypatch.setattr(settings, "max_queue_size", 1)
    monkeypatch.setattr(settings, "max_concurrent_requests", 1)
    task_ids = ["memory-overflow-0", "memory-overflow-1"]
    for task_id in task_ids:
        job = TaskJob(id=task_id, kind="chat")
        _MEMORY[task_id] = job.model_dump(mode="json")
        _INPUTS[task_id] = {"kind": "chat", "input": {"messages": []}}
    processed = []
    completed = asyncio.Event()

    async def execute(task_id):
        processed.append(task_id)
        _MEMORY[task_id]["status"] = "succeeded"
        if len(processed) == 2:
            completed.set()

    monkeypatch.setattr(manager, "_execute", execute)
    try:
        manager.start()
        await asyncio.wait_for(completed.wait(), timeout=2)
        assert set(task_ids).issubset(set(processed))
    finally:
        await manager.close()
        for task_id in task_ids:
            _MEMORY.pop(task_id, None)
            _INPUTS.pop(task_id, None)


@pytest.mark.asyncio
async def test_startup_skips_malformed_durable_task_without_aborting(tmp_path, monkeypatch) -> None:
    store = SharedStore(str(tmp_path / "malformed-startup.sqlite"))
    manager = TaskManager()
    monkeypatch.setattr("inference.task_jobs._store", lambda: store)
    store.kv_set("inference_task:malformed", {"id": "malformed", "kind": "not-a-task-kind"})
    try:
        manager.start()
        assert manager._workers
        assert store.kv_get("inference_task:malformed") is None
    finally:
        await manager.close()
        store.close()


@pytest.mark.asyncio
async def test_startup_keeps_durable_tasks_beyond_local_queue_capacity(
    tmp_path, monkeypatch
) -> None:
    store = SharedStore(str(tmp_path / "startup-overflow.sqlite"))
    manager = TaskManager()
    monkeypatch.setattr("inference.task_jobs._store", lambda: store)
    monkeypatch.setattr(settings, "max_queue_size", 1)
    monkeypatch.setattr(settings, "max_concurrent_requests", 1)
    jobs = [
        TaskJob(id=f"overflow-{index}", kind="chat").model_dump(mode="json") for index in range(2)
    ]
    for job in jobs:
        store.kv_set(f"inference_task:{job['id']}", job)
        store.kv_set(
            f"inference_task_input:{job['id']}",
            {"kind": "chat", "input": {"messages": []}},
        )

    async def idle_worker() -> None:
        # Startup restoration is the subject of this test. Keep workers from
        # consuming the queue so assertions observe the deterministic snapshot.
        await asyncio.Event().wait()

    monkeypatch.setattr(manager, "_work", idle_worker)
    try:
        manager.start()
        assert manager._queue.qsize() == 1
        assert all(
            store.kv_get(f"inference_task:{job['id']}")["status"] == "queued" for job in jobs
        )
        assert store.kv_get("inference_task_input:overflow-1") is not None
    finally:
        await manager.close()
        store.close()


@pytest.mark.asyncio
async def test_durable_startup_backlog_is_drained_after_local_queue_fills(
    tmp_path, monkeypatch
) -> None:
    store = SharedStore(str(tmp_path / "startup-drain.sqlite"))
    manager = TaskManager()
    monkeypatch.setattr("inference.task_jobs._store", lambda: store)
    monkeypatch.setattr(settings, "max_queue_size", 1)
    monkeypatch.setattr(settings, "max_concurrent_requests", 1)
    jobs = [TaskJob(id=f"drain-{index}", kind="chat").model_dump(mode="json") for index in range(2)]
    for job in jobs:
        store.kv_set(f"inference_task:{job['id']}", job)
        store.kv_set(
            f"inference_task_input:{job['id']}",
            {"kind": "chat", "input": {"messages": []}},
        )
    processed: list[str] = []
    completed = asyncio.Event()

    async def execute(job_id: str) -> None:
        claimed = await asyncio.to_thread(store.claim_task, job_id, 1234, "drain-test-worker")
        if claimed is None:
            return
        claimed["status"] = "succeeded"
        store.kv_set(f"inference_task:{job_id}", claimed)
        processed.append(job_id)
        if len(processed) == len(jobs):
            completed.set()

    monkeypatch.setattr(manager, "_execute", execute)
    try:
        manager.start()
        await asyncio.wait_for(completed.wait(), timeout=5)
        assert set(processed) == {job["id"] for job in jobs}
        assert all(
            store.kv_get(f"inference_task:{job['id']}")["status"] == "succeeded" for job in jobs
        )
    finally:
        await manager.close()
        store.close()


def test_two_workers_cannot_claim_the_same_durable_task(tmp_path) -> None:
    path = str(tmp_path / "two-worker-claim.sqlite")
    first = SharedStore(path)
    second = SharedStore(path)
    try:
        first.kv_set(
            "inference_task:single-claim",
            {"id": "single-claim", "status": "queued", "metadata": {}},
        )
        barrier = multiprocessing.Barrier(2)

        def claim(store: SharedStore, worker_id: str):
            barrier.wait(timeout=10)
            return store.claim_task("single-claim", 1000, worker_id)

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(
                pool.map(
                    lambda args: claim(*args),
                    [(first, "worker-a"), (second, "worker-b")],
                )
            )

        winners = [result for result in results if result is not None]
        assert len(winners) == 1
        assert winners[0]["status"] == "routing"
        assert winners[0]["metadata"]["worker_id"] in {"worker-a", "worker-b"}
    finally:
        first.close()
        second.close()


def test_durable_queue_poll_finds_queued_tasks_and_ignores_claimed_tasks(tmp_path) -> None:
    store = SharedStore(str(tmp_path / "durable-queue.sqlite"))
    try:
        store.kv_set("inference_task:queued", {"id": "queued", "status": "queued"})
        store.kv_set("inference_task_input:queued", {"input": {"messages": []}})
        assert store.next_queued_task_id() == "queued"
        claimed = store.claim_task("queued", 1234)
        assert claimed is not None
        assert claimed["status"] == "routing"
        assert claimed["metadata"]["heartbeat_at"]
        assert store.next_queued_task_id() is None
    finally:
        store.close()


def test_stale_task_recovery_preserves_fresh_workers_and_removes_orphans(tmp_path) -> None:
    store = SharedStore(str(tmp_path / "stale-task-recovery.sqlite"))
    try:
        store.kv_set(
            "inference_task:orphan",
            {"id": "orphan", "status": "running", "metadata": {}},
        )
        store.kv_set("inference_task_input:orphan", {"input": {"prompt": "old"}})
        store.kv_set(
            "inference_task:active",
            {"id": "active", "status": "running", "metadata": {}},
        )
        store._conn.execute(
            "UPDATE kv SET updated_at=1 WHERE key IN (?, ?)",
            ("inference_task:orphan", "inference_task_input:orphan"),
        )
        store._conn.commit()
        recovered = store.recover_stale_tasks(60)
        assert recovered == ["orphan"]
        assert store.kv_get("inference_task:orphan")["error"]["code"] == "WORKER_RESTARTED"
        assert store.kv_get("inference_task_input:orphan") is not None
        assert store.kv_get("inference_task:active")["status"] == "running"
    finally:
        store.close()


def test_durable_finalizer_poll_skips_active_and_leased_tasks(tmp_path) -> None:
    store = SharedStore(str(tmp_path / "finalizer-poll.sqlite"))
    try:
        store.kv_set(
            "inference_task:active",
            {"id": "active", "status": "running", "metadata": {}},
        )
        store.kv_set(
            "inference_task:terminal",
            {"id": "terminal", "status": "failed", "metadata": {}},
        )
        assert store.next_terminal_task_to_finalize()["id"] == "terminal"
        assert store.claim_task_finalization("terminal", "worker-a", lease_seconds=60)
        assert store.next_terminal_task_to_finalize() is None
        assert store.complete_task_finalization("terminal", "worker-a")
        assert store.next_terminal_task_to_finalize() is None
    finally:
        store.close()


def test_delete_task_record_removes_linked_idempotency_keys(tmp_path) -> None:
    store = SharedStore(str(tmp_path / "delete-task-record.sqlite"))
    try:
        store.kv_set("inference_task:broken", {"id": "broken", "status": "failed"})
        store.kv_set("inference_task_input:broken", {"callback_url": "https://example.test"})
        store.kv_set("idempotency:tenant:request", {"id": "broken", "fingerprint": "abc"})
        store.delete_task_record("broken")
        assert store.kv_get("inference_task:broken") is None
        assert store.kv_get("inference_task_input:broken") is None
        assert store.kv_get("idempotency:tenant:request") is None
    finally:
        store.close()


def test_terminal_poll_normalizes_missing_task_identity_and_metadata(tmp_path) -> None:
    store = SharedStore(str(tmp_path / "terminal-malformed-metadata.sqlite"))
    try:
        store.kv_set(
            "inference_task:legacy-terminal",
            {"status": "failed", "kind": "chat"},
        )
        pending = store.next_terminal_task_to_finalize()
        assert pending is not None
        assert pending["id"] == "legacy-terminal"
        assert pending["metadata"] == {}
        assert store.claim_task_finalization("legacy-terminal", "worker-a", lease_seconds=60)
        persisted = store.kv_get("inference_task:legacy-terminal")
        assert persisted["id"] == "legacy-terminal"
        TaskJob.model_validate(persisted)
    finally:
        store.close()


def test_terminal_task_finalization_has_one_durable_owner(tmp_path) -> None:
    store = SharedStore(str(tmp_path / "task-finalization.sqlite"))
    try:
        store.kv_set(
            "inference_task:terminal",
            TaskJob(id="terminal", kind="chat", status="succeeded").model_dump(mode="json"),
        )
        assert store.claim_task_finalization("terminal", "worker-a", lease_seconds=60)
        claimed_job = store.kv_get("inference_task:terminal")
        assert isinstance(claimed_job["metadata"]["finalizer_expires_at"], str)
        TaskJob.model_validate(claimed_job)
        assert not store.claim_task_finalization("terminal", "worker-b", lease_seconds=60)
        assert store.complete_task_finalization("terminal", "worker-a")
        assert not store.claim_task_finalization("terminal", "worker-c", lease_seconds=60)
        job = store.kv_get("inference_task:terminal")
        assert job["metadata"]["finalized_at"]
        assert "finalizer_owner" not in job["metadata"]
    finally:
        store.close()


def test_terminal_task_finalization_lease_can_be_recovered_after_expiry(tmp_path) -> None:
    store = SharedStore(str(tmp_path / "task-finalization-expiry.sqlite"))
    try:
        store.kv_set(
            "inference_task:terminal",
            {"id": "terminal", "status": "failed", "metadata": {}},
        )
        assert store.claim_task_finalization("terminal", "worker-a", lease_seconds=60)
        job = store.kv_get("inference_task:terminal")
        job["metadata"]["finalizer_expires_at"] = 0
        store.kv_set("inference_task:terminal", job)
        assert store.claim_task_finalization("terminal", "worker-b", lease_seconds=60)
        assert not store.complete_task_finalization("terminal", "worker-a")
        assert store.complete_task_finalization("terminal", "worker-b")
    finally:
        store.close()


@pytest.mark.asyncio
async def test_task_manager_finalizes_terminal_task_once_across_workers(
    tmp_path, monkeypatch
) -> None:
    store = SharedStore(str(tmp_path / "task-finalization-workers.sqlite"))
    job = TaskJob(id="terminal-shared", kind="chat", status="succeeded")
    store.kv_set(f"inference_task:{job.id}", job.model_dump(mode="json"))
    first = TaskManager()
    second = TaskManager()
    recorded = []
    callbacks = []

    async def record(_job):
        recorded.append(_job.id)

    async def callback(_url, _job):
        callbacks.append(_job.id)

    monkeypatch.setattr("inference.task_jobs._store", lambda: store)
    monkeypatch.setattr("inference.task_jobs._delete_input", lambda _job_id: None)
    monkeypatch.setattr("inference.task_jobs._notify_callback", callback)
    monkeypatch.setattr(first, "_record_run", record)
    monkeypatch.setattr(second, "_record_run", record)
    try:
        await asyncio.gather(
            first._finalize_terminal_task(job.id, job, "https://callback.example"),
            second._finalize_terminal_task(job.id, job, "https://callback.example"),
        )
        assert recorded == [job.id]
        assert callbacks == [job.id]
        assert store.kv_get(f"inference_task:{job.id}")["metadata"]["finalized_at"]
    finally:
        store.close()


def test_shared_admission_leases_enforce_global_weighted_capacity(tmp_path) -> None:
    path = str(tmp_path / "admission.sqlite")
    first = SharedStore(path)
    second = SharedStore(path)
    try:
        assert first.acquire_admission_lease("global", "chat-1", 4, 60, weight=1)
        assert second.acquire_admission_lease("global", "image-1", 4, 60, weight=2)
        assert first.admission_lease_count("global") == 3
        assert not second.acquire_admission_lease("global", "video-1", 4, 60, weight=2)
        first.release_admission_lease("global", "chat-1")
        assert second.acquire_admission_lease("global", "video-1", 4, 60, weight=2)
        assert first.admission_lease_count("global") == 4
    finally:
        first.close()
        second.close()


def test_shared_admission_lease_expiry_and_renewal(tmp_path) -> None:
    store = SharedStore(str(tmp_path / "admission-expiry.sqlite"))
    try:
        assert store.acquire_admission_lease("global", "worker-a", 1, 60)
        assert not store.acquire_admission_lease("global", "worker-b", 1, 60)
        assert store.renew_admission_lease("global", "worker-a", 60)
        store._conn.execute(
            "UPDATE admission_leases SET expires_at=0 WHERE scope=? AND owner=?",
            ("global", "worker-a"),
        )
        store._conn.commit()
        assert not store.renew_admission_lease("global", "worker-a", 60)
        assert store.acquire_admission_lease("global", "worker-b", 1, 60)
        store.release_admission_lease("global", "worker-b")
        store.release_admission_lease("global", "worker-b")
        assert store.admission_lease_count("global") == 0
    finally:
        store.close()


def test_shared_admission_provider_scopes_are_independent(tmp_path) -> None:
    store = SharedStore(str(tmp_path / "provider-admission.sqlite"))
    try:
        assert store.acquire_admission_lease("inference-global", "worker-a", 4, 60)
        assert store.acquire_admission_lease("inference-provider:local", "worker-a", 1, 60)
        assert store.acquire_admission_lease("inference-global", "worker-b", 4, 60)
        assert not store.acquire_admission_lease("inference-provider:local", "worker-b", 1, 60)
        assert store.acquire_admission_lease("inference-provider:hosted", "worker-b", 1, 60)
    finally:
        store.close()


@pytest.mark.asyncio
async def test_multi_worker_failure_injection_reclaims_crashed_lease(tmp_path) -> None:
    """Worker crash (no release) must not permanently block other workers."""
    store = SharedStore(str(tmp_path / "admission.sqlite"))
    try:
        # worker A "crashes" while holding the only global slot
        assert store.acquire_admission_lease("inference-global", "worker-a", 1, 1)
        assert not store.acquire_admission_lease("inference-global", "worker-b", 1, 1)
        # expire crashed worker lease
        store._conn.execute(
            "UPDATE admission_leases SET expires_at=0 WHERE scope=? AND owner=?",
            ("inference-global", "worker-a"),
        )
        store._conn.commit()
        # worker B can recover capacity
        assert store.acquire_admission_lease("inference-global", "worker-b", 1, 60)
        assert store.admission_lease_count("inference-global") == 1
    finally:
        store.close()


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_provider_prices_reject_non_finite_values(value: float) -> None:
    document = _provider_document(60.0)
    document["models"]["local-chat"]["input_cost_per_million_tokens"] = value
    with pytest.raises(ProviderConfigError, match="finite non-negative"):
        parse_provider_document(document)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_provider_sampling_rejects_non_finite_values(value: float) -> None:
    document = _provider_document(60.0)
    document["models"]["local-chat"]["sampling"] = {"temperature": value}
    with pytest.raises(ProviderConfigError, match="finite"):
        parse_provider_document(document)


def test_provider_timeout_rejects_unrepresentable_integer() -> None:
    document = _provider_document(10**10000)
    with pytest.raises(ProviderConfigError, match="finite positive"):
        parse_provider_document(document)


@pytest.mark.parametrize(
    ("attribute", "value", "message"),
    [
        ("queue_timeout_seconds", math.nan, "QUEUE_TIMEOUT_SECONDS"),
        ("sd_timeout_seconds", math.inf, "SD_TIMEOUT_SECONDS"),
        ("whisper_timeout_seconds", -math.inf, "WHISPER_TIMEOUT_SECONDS"),
        ("ready_cache_seconds", math.nan, "READY_CACHE_SECONDS"),
        ("rate_limit_requests", -1, "RATE_LIMIT_REQUESTS"),
    ],
)
def test_runtime_limits_reject_invalid_service_settings(
    monkeypatch, attribute: str, value: float, message: str
) -> None:
    monkeypatch.setattr(settings, attribute, value)
    with pytest.raises(RuntimeError, match=message):
        _validate_limits()


@pytest.mark.asyncio
async def test_retention_loop_prunes_during_quiet_periods(monkeypatch) -> None:
    class FakeStore:
        def __init__(self):
            self.calls = []

        def prune_task_records(self, **kwargs):
            self.calls.append(kwargs)
            return {"tasks": 0, "idempotency_keys": 0}

    store = FakeStore()
    manager = TaskManager()
    monkeypatch.setattr("inference.task_jobs._store", lambda: store)
    monkeypatch.setattr(settings, "task_retention_seconds", 4)
    sleep_calls = 0

    async def stop_after_one_interval(_seconds):
        nonlocal sleep_calls
        sleep_calls += 1
        if sleep_calls > 1:
            raise asyncio.CancelledError

    monkeypatch.setattr("inference.task_jobs.asyncio.sleep", stop_after_one_interval)
    with pytest.raises(asyncio.CancelledError):
        await manager._retention_loop()
    assert len(store.calls) == 1
    assert store.calls[0]["retention_seconds"] == 4


@pytest.mark.asyncio
async def test_weighted_admission_coordinates_different_modalities() -> None:
    admission = WeightedAdmission(3)
    reserved = await admission.acquire(2, timeout=0.1)
    assert admission.used == 2
    with pytest.raises(TimeoutError):
        await admission.acquire(2, timeout=0.01)
    admission.release(reserved)
    reserved = await admission.acquire(3, timeout=0.1)
    assert admission.used == 3
    admission.release(reserved)
    assert admission.used == 0


@pytest.mark.asyncio
async def test_task_media_uses_local_provider_and_weighted_admission(monkeypatch) -> None:
    from types import SimpleNamespace

    from inference.task_jobs import TaskManager

    provider_semaphore = asyncio.Semaphore(1)
    route = SimpleNamespace(provider="local", semaphore=provider_semaphore)

    class FakeRegistry:
        def route(self, _model):
            return route

        def provider(self, _provider):
            return SimpleNamespace(config=SimpleNamespace(max_concurrency=1))

    controller = WeightedAdmission(settings.max_concurrent_requests)
    monkeypatch.setattr("inference.task_jobs.get_shared_store", lambda: None)
    monkeypatch.setattr("inference.task_jobs.shared_store_path", lambda: None)
    monkeypatch.setattr(
        "inference.task_jobs.get_local_admission_controller", lambda _capacity: controller
    )
    monkeypatch.setattr("inference.task_jobs.scheduler._registry", FakeRegistry())
    manager = TaskManager()
    request = TaskRequest(
        kind="image_generation",
        model="local-image",
        input={"prompt": "test"},
    )

    async with manager._shared_admission("task-image", request=request):
        assert controller.used == 2
        assert provider_semaphore._value == 0

    assert controller.used == 0
    assert provider_semaphore._value == 1


def test_batch_parallelism_adapts_to_runtime_pressure(monkeypatch) -> None:
    monkeypatch.setattr(settings, "max_concurrent_requests", 4)
    monkeypatch.setattr(settings, "memory_headroom_gb", 2.0)
    monkeypatch.setattr(
        "inference.resources.status",
        lambda: {"cpu_percent": 92.0, "admission_memory_available_gb": 8.0},
    )
    assert _adaptive_batch_parallelism() == 1
    monkeypatch.setattr(
        "inference.resources.status",
        lambda: {"cpu_percent": 75.0, "admission_memory_available_gb": 8.0},
    )
    assert _adaptive_batch_parallelism() == 2
    monkeypatch.setattr(
        "inference.resources.status",
        lambda: {"cpu_percent": 20.0, "admission_memory_available_gb": 8.0},
    )
    assert _adaptive_batch_parallelism() == 4


def test_shared_admission_cap_is_enforced_across_processes(tmp_path) -> None:
    path = str(tmp_path / "multiprocess-admission.sqlite")
    bootstrap = SharedStore(path)
    bootstrap.close()
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(2)
    results = context.Queue()
    processes = [
        context.Process(
            target=_acquire_shared_lease_in_process,
            args=(path, barrier, results, f"worker-{index}"),
        )
        for index in range(2)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=15)
    assert all(process.exitcode == 0 for process in processes)
    outcomes = sorted([results.get(timeout=2), results.get(timeout=2)])
    assert outcomes == [False, True]


@pytest.mark.asyncio
async def test_weighted_admission_timeout_includes_waiting_for_gate() -> None:
    admission = WeightedAdmission(2)
    await admission._gate.acquire()
    try:
        with pytest.raises(TimeoutError):
            await admission.acquire(1, timeout=0.01)
    finally:
        admission._gate.release()


@pytest.mark.asyncio
async def test_callback_connects_to_validated_ip_with_original_tls_hostname(monkeypatch) -> None:
    calls = {}

    class FakeWriter:
        def write(self, data):
            calls["request"] = data

        async def drain(self):
            return None

        def close(self):
            calls["closed"] = True

        async def wait_closed(self):
            return None

    reader = asyncio.StreamReader()
    reader.feed_data(b"HTTP/1.1 204 No Content\r\n")
    reader.feed_eof()

    async def open_connection_with_response(**kwargs):
        calls["connection"] = kwargs
        return reader, FakeWriter()

    monkeypatch.setattr(
        "inference.task_jobs.socket.getaddrinfo",
        lambda *_args, **_kwargs: [(None, None, None, None, ("93.184.216.34", 443))],
    )
    monkeypatch.setattr(
        "inference.task_jobs.asyncio.open_connection", open_connection_with_response
    )
    job = TaskJob(id="callback-pin", kind="chat")
    await _notify_callback("https://callback.example.test/task?x=1", job)
    assert calls["connection"]["host"] == "93.184.216.34"
    assert calls["connection"]["server_hostname"] == "callback.example.test"
    assert b"POST /task?x=1 HTTP/1.1" in calls["request"]
    assert calls["closed"] is True


@pytest.mark.asyncio
async def test_callback_rejects_private_dns_answers(monkeypatch) -> None:
    connected = False

    async def open_connection(**_kwargs):
        nonlocal connected
        connected = True
        raise AssertionError("private callback address must not be connected")

    monkeypatch.setattr(
        "inference.task_jobs.socket.getaddrinfo",
        lambda *_args, **_kwargs: [(None, None, None, None, ("127.0.0.1", 443))],
    )
    monkeypatch.setattr("inference.task_jobs.asyncio.open_connection", open_connection)
    await _notify_callback("https://callback.example.test/task", TaskJob(kind="chat"))
    assert connected is False


@pytest.mark.asyncio
async def test_remote_task_cancellation_leaves_input_for_owner(monkeypatch) -> None:
    from types import SimpleNamespace

    from inference.task_jobs import TaskManager

    job = SimpleNamespace(
        id="remote-task",
        status="running",
        completed_at=None,
        metadata={"worker_id": "worker-remote"},
        model=None,
    )
    deleted = []
    manager = TaskManager()
    monkeypatch.setattr(manager, "get", lambda _job_id, _tenant: job)
    monkeypatch.setattr(manager, "_cancel_upstream", lambda _job: asyncio.sleep(0))
    monkeypatch.setattr("inference.task_jobs._load", lambda _job_id: job)
    monkeypatch.setattr("inference.task_jobs._save", lambda _job: None)
    monkeypatch.setattr("inference.task_jobs._delete_input", deleted.append)

    result = manager.cancel(job.id, "tenant-a")
    await asyncio.sleep(0)
    assert result is job
    assert job.status == "cancelled"
    assert deleted == []


def test_task_submission_idempotency_is_atomic_across_store_connections(tmp_path) -> None:
    path = str(tmp_path / "atomic-submit.sqlite")
    first = SharedStore(path)
    second = SharedStore(path)
    try:

        def submit(store, task_id):
            return store.create_task_submission(
                task_id,
                {"id": task_id, "status": "queued"},
                {"input": {"prompt": "hello"}},
                idempotency_key="idempotency:tenant:request-1",
                idempotency_value={"id": task_id, "fingerprint": "same"},
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(
                pool.map(
                    lambda args: submit(*args),
                    [(first, "task-a"), (second, "task-b")],
                )
            )
        assert sum(result is None for result in results) == 1
        existing = next(result for result in results if result is not None)
        assert existing["id"] in {"task-a", "task-b"}
        tasks = first.kv_list("inference_task:")
        assert len(tasks) == 1
    finally:
        first.close()
        second.close()


def test_submit_fails_closed_when_shared_store_is_unavailable(monkeypatch) -> None:
    from inference.task_jobs import TaskManager

    manager = TaskManager()
    manager._closed = False
    monkeypatch.setattr("inference.task_jobs._store", lambda: None)
    monkeypatch.setattr("inference.task_jobs.shared_store_path", lambda: "/unavailable/store.db")
    request = TaskRequest(kind="chat", input={"messages": [{"role": "user", "content": "hi"}]})
    with pytest.raises(InferenceError) as exc:
        manager.submit(request, "tenant-a", "test")
    assert exc.value.code == "SHARED_STORE_UNAVAILABLE"


def test_backend_failure_does_not_trip_circuit_on_non_retryable_4xx() -> None:
    from inference.circuit import CircuitBreaker
    from inference.errors import InferenceError
    from inference.scheduler import Scheduler

    scheduler = Scheduler.__new__(Scheduler)
    route = type(
        "R",
        (),
        {
            "provider": "embed",
            "circuit": CircuitBreaker(failure_threshold=1, recovery_seconds=60, trial_timeout=30),
        },
    )()
    # Simulate a half-open trial that produced a client/input error.
    route.circuit._opened_at = 1.0
    route.circuit._trial_in_progress = True
    exc = InferenceError("BACKEND_ERROR", "input too large", False, 400)
    # owns_trial=True: this caller started the half-open trial, so the
    # no-verdict path releases it (other callers must not abandon blindly).
    scheduler._backend_failure(exc, route, owns_trial=True)
    status = route.circuit.status()
    # No failure verdict and probe released; circuit remains open until a real success.
    assert status["failures"] == 0
    assert status["half_open"] is False
    assert status["state"] == "open"


def test_backend_failure_trips_circuit_on_retryable_backend_error() -> None:
    from inference.circuit import CircuitBreaker
    from inference.errors import InferenceError
    from inference.scheduler import Scheduler

    scheduler = Scheduler.__new__(Scheduler)
    route = type(
        "R",
        (),
        {
            "provider": "local",
            "circuit": CircuitBreaker(failure_threshold=1, recovery_seconds=60, trial_timeout=30),
        },
    )()
    exc = InferenceError("BACKEND_ERROR", "upstream 503", True, 503)
    scheduler._backend_failure(exc, route)
    status = route.circuit.status()
    assert status["state"] == "open"
    assert status["failures"] == 1


def test_split_embedding_chunks_respects_small_budget() -> None:
    from inference.scheduler_context import split_embedding_chunks

    text = "word " * 2000
    chunks = split_embedding_chunks(text, budget=64)
    assert len(chunks) > 1
    # rough estimator is bytes/3; allow generous bound but ensure chunks are bounded.
    assert all(len(chunk.encode("utf-8")) <= 400 for chunk in chunks)
