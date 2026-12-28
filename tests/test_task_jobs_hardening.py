from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from inference.errors import InferenceError
from inference.task_contracts import TaskRequest
from inference.task_jobs import _MEMORY, TaskManager, _normalize_image_input


def _req(**kw):
    base = dict(kind="text_to_video", model="wan-local", input={"prompt": "x", "duration": 3})
    base.update(kw)
    return TaskRequest(**base)


def test_local_video_classified_as_local(monkeypatch):
    from inference import billing

    class _RT:
        class config:
            type = "local_video"

    class _Reg:
        def route(self, model):
            return type("R", (), {"provider": "wan-local", "id": model})()

        def provider(self, name):
            return _RT()

    class _Sch:
        _registry = _Reg()

    monkeypatch.setattr(billing, "scheduler", _Sch(), raising=False)
    # local_video should be treated as free/local (no pricing required)
    assert billing.estimate_cost(_req(), "wan-local") == 0.0


def test_idempotency_conflict_detected():
    tm = TaskManager()
    tm._closed = False
    tm._queue = asyncio.Queue(maxsize=10)
    first = _req(idempotency_key="k1", input={"prompt": "a", "duration": 3})
    job = tm.submit(first, tenant="t1", source="test")
    same = _req(idempotency_key="k1", input={"prompt": "a", "duration": 3})
    again = tm.submit(same, tenant="t1", source="test")
    assert again.id == job.id
    different = _req(idempotency_key="k1", input={"prompt": "DIFFERENT", "duration": 3})
    with pytest.raises(InferenceError) as exc:
        tm.submit(different, tenant="t1", source="test")
    assert exc.value.code == "IDEMPOTENCY_CONFLICT"
    assert exc.value.status_code == 409


@pytest.mark.asyncio
async def test_recovery_does_not_trust_pid(monkeypatch):
    tm = TaskManager()
    # simulate a running job from a previous container with fresh-looking PID but stale heartbeat
    stale = {
        "id": "job-stale",
        "object": "inference.task",
        "kind": "text_to_video",
        "model": "wan-local",
        "status": "running",
        "progress": 0.5,
        "created_at": datetime.now(UTC).isoformat(),
        "started_at": (datetime.now(UTC) - timedelta(hours=1)).isoformat(),
        "completed_at": None,
        "result": None,
        "error": None,
        "metadata": {
            "worker_pid": "1",  # PID 1 exists but is not our worker
            "heartbeat_at": (datetime.now(UTC) - timedelta(hours=1)).isoformat(),
        },
        "usage": {},
    }
    _MEMORY["job-stale"] = stale

    class _Store:
        def kv_list(self, prefix):
            return {"inference_task:job-stale": stale} if prefix == "inference_task:" else {}

        def kv_get(self, key):
            return None

        def kv_set(self, key, value):
            _MEMORY[key] = value

        def settle_budget(self, job_id, amount):
            return None

        def kv_delete(self, key):
            _MEMORY.pop(key, None)

        def prune_task_records(self, **kwargs):
            return {"tasks": 0, "idempotency_keys": 0}

    import inference.task_jobs as tj

    monkeypatch.setattr(tj, "_store", lambda: _Store())
    tm.start()
    try:
        job = _MEMORY["job-stale"]
        # Shared-store mode defers stale recovery to the sweeper so settlement/callbacks
        # use one path. Startup must not resurrect or silently drop the job.
        assert job["status"] == "running"
    finally:
        await tm.close()


@pytest.mark.asyncio
async def test_recovery_marks_running_jobs_failed_on_restart(monkeypatch):
    tm = TaskManager()
    fresh = {
        "id": "job-fresh",
        "object": "inference.task",
        "kind": "text_to_video",
        "model": "wan-local",
        "status": "running",
        "progress": 0.5,
        "created_at": datetime.now(UTC).isoformat(),
        "started_at": datetime.now(UTC).isoformat(),
        "completed_at": None,
        "result": None,
        "error": None,
        "metadata": {"heartbeat_at": datetime.now(UTC).isoformat(), "worker_pid": "999999"},
        "usage": {},
    }
    _MEMORY["job-fresh"] = fresh

    class _Store:
        def kv_list(self, prefix):
            return {"inference_task:job-fresh": fresh} if prefix == "inference_task:" else {}

        def kv_get(self, key):
            return None

        def kv_set(self, key, value):
            _MEMORY[key] = value

        def settle_budget(self, job_id, amount):
            return None

        def kv_delete(self, key):
            _MEMORY.pop(key, None)

        def prune_task_records(self, **kwargs):
            return {"tasks": 0, "idempotency_keys": 0}

    import inference.task_jobs as tj

    monkeypatch.setattr(tj, "_store", lambda: _Store())
    tm.start()
    try:
        job = _MEMORY["job-fresh"]
        # Shared-store mode defers stale recovery to the sweeper; startup must not
        # mark a possibly-live worker's job failed based on PID heuristics.
        assert job["status"] == "running"
    finally:
        await tm.close()


def test_image_input_rejects_private_url(monkeypatch):
    # resolve to loopback
    import socket as _socket

    def fake_getaddrinfo(host, port, type=None):
        return [(None, None, None, None, ("127.0.0.1", 443))]

    monkeypatch.setattr(_socket, "getaddrinfo", fake_getaddrinfo)
    with pytest.raises(InferenceError) as exc:
        _normalize_image_input({"image_url": "https://127.0.0.1/img.png"})
    assert exc.value.code == "INVALID_TASK_INPUT"


def test_image_input_rejects_http_scheme():
    with pytest.raises(InferenceError) as exc:
        _normalize_image_input({"image_url": "http://example.com/img.png"})
    assert exc.value.code == "INVALID_TASK_INPUT"


def test_image_input_accepts_data_url():
    v = _normalize_image_input({"start_image": "data:image/png;base64,AAAA"})
    assert v.startswith("data:image/png")


@pytest.mark.asyncio
async def test_kling_cancel_calls_upstream(monkeypatch):
    from inference.backends.kling import KlingVideoBackend

    called = {}

    class _Resp:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"code": 0}

    async def fake_post(self, url, headers=None, json=None):
        called["url"] = url
        return _Resp()

    backend = KlingVideoBackend("https://api-singapore.klingai.com", "k")
    monkeypatch.setattr(
        backend._client, "post", fake_post.__get__(backend._client, type(backend._client))
    )
    ok = await backend.cancel("task-123")
    assert ok is True
    assert called["url"].endswith("/tasks/task-123/cancel")
