"""Regression tests for the audit fixes.

Covers: run-record error normalization, stale-slot thresholds that account
for the prepare budget, shared-store hit semantics, task/job HTTP client
pooling, off-loop DNS/media validation, bounded audio/OCR uploads, the
/v1/capabilities contract (new fields, single route), the chat error run
record, and the system-stats endpoint offloading collection to a worker
thread.
"""

from __future__ import annotations

import asyncio
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from inference.errors import InferenceError
from inference.main import app

# --- run record error normalization ---------------------------------------


def test_record_run_normalizes_error_fields() -> None:
    from inference.runs import get_run, record_run

    item = record_run({"request_id": "r1", "error": "TIMEOUT"})
    assert item["error_code"] == "TIMEOUT"
    assert item["error"] == "TIMEOUT"
    assert item["error_message"] is None

    item2 = record_run(
        {
            "request_id": "r2",
            "error_code": "OCR_TIMEOUT",
            "error_message": "OCR timed out",
        }
    )
    assert item2["error_code"] == "OCR_TIMEOUT"
    assert item2["error"] == "OCR_TIMEOUT"
    assert item2["error_message"] == "OCR timed out"

    item3 = record_run({"request_id": "r3"})
    assert item3["error_code"] is None
    assert item3["error"] is None
    assert item3["error_message"] is None

    stored = get_run("r1")
    assert stored is not None
    assert stored["error_code"] == "TIMEOUT"
    assert stored["error"] == "TIMEOUT"


# --- scheduler stale thresholds ------------------------------------------


def test_stale_threshold_accounts_prepare_budget(monkeypatch) -> None:
    import inference.scheduler as sched_mod

    monkeypatch.setattr(sched_mod.settings, "chat_timeout_seconds", 900.0)
    monkeypatch.setattr(sched_mod.settings, "stream_timeout_seconds", 600.0)
    monkeypatch.setattr(sched_mod.settings, "embedding_timeout_seconds", 30.0)

    assert sched_mod.Scheduler._prepare_budget_seconds() == 300.0
    scheduler = sched_mod.Scheduler.__new__(sched_mod.Scheduler)
    # prepare(300) + execution(max(900, 600, 300+30)) = 1200; threshold 1.1x.
    assert scheduler.stale_request_seconds == pytest.approx(1.1 * 1200.0)


def test_stale_threshold_small_chat_uses_prepare_budget_too(monkeypatch) -> None:
    import inference.scheduler as sched_mod

    monkeypatch.setattr(sched_mod.settings, "chat_timeout_seconds", 120.0)
    monkeypatch.setattr(sched_mod.settings, "stream_timeout_seconds", 600.0)
    monkeypatch.setattr(sched_mod.settings, "embedding_timeout_seconds", 30.0)

    scheduler = sched_mod.Scheduler.__new__(sched_mod.Scheduler)
    # prepare = min(120, 300) = 120; execution = max(120, 600, 150) = 600.
    assert scheduler.stale_request_seconds == pytest.approx(1.1 * 720.0)


def _bare_scheduler() -> object:
    import inference.scheduler as sched_mod

    instance = sched_mod.Scheduler.__new__(sched_mod.Scheduler)
    instance._semaphore = asyncio.Semaphore(1)
    instance._active = {}
    instance._provider_active = {}
    instance._leases = {}
    instance._model_active = {}
    return instance


def test_sweep_stale_stream_without_chunks_respects_prepare_budget(monkeypatch) -> None:
    import inference.scheduler as sched_mod

    monkeypatch.setattr(sched_mod.settings, "chat_timeout_seconds", 900.0)
    monkeypatch.setattr(sched_mod.settings, "stream_timeout_seconds", 600.0)
    monkeypatch.setattr(sched_mod.settings, "embedding_timeout_seconds", 30.0)

    instance = _bare_scheduler()
    now = time.perf_counter()
    # No chunks yet: idle limit = prepare(300) + max(stream 600, chat 900) = 1200;
    # threshold 1.1 * 1200 = 1320s. An age of 1100s stays live (the old
    # threshold of 1.1*chat = 990s would have swept it).
    for age, expected in ((1100.0, []), (1400.0, ["r"])):
        instance._active = {
            "r": {
                "request_id": "r",
                "slot_key": "r",
                "model": "m",
                "kind": "stream",
                "started_monotonic": now - age,
                "last_progress_monotonic": now - age,
                "streamed_chunks": 0,
            }
        }
        assert instance.sweep_stale() == expected


# --- shared store hit semantics -----------------------------------------


def test_shared_store_hit_does_not_insert_on_reject(tmp_path) -> None:
    from inference.shared_store import SharedStore

    store = SharedStore(str(tmp_path / "shared.sqlite3"))
    assert store.hit("k", 100.0, 60.0, 1) is True
    # Second hit inside the window must be rejected without inserting.
    assert store.hit("k", 110.0, 60.0, 1) is False
    rows = store._conn.execute("SELECT COUNT(*) FROM hits WHERE key='k'").fetchone()[0]
    assert rows == 1


# --- task job helpers ----------------------------------------------------


def test_task_jobs_supported_kwargs_signature_filter() -> None:
    from inference import task_jobs

    def fn(a, b): ...

    assert task_jobs._supported_kwargs(fn, a=1, b=2, c=3) == {"a": 1, "b": 2}

    def fn2(**kwargs): ...

    assert task_jobs._supported_kwargs(fn2, a=1, c=3) == {"a": 1, "c": 3}


@pytest.mark.asyncio
async def test_task_job_http_client_pooling_and_close() -> None:
    from inference import task_jobs

    client = task_jobs._client()
    assert task_jobs._TASK_HTTP_CLIENT is client
    await task_jobs.close_task_clients()
    assert task_jobs._TASK_HTTP_CLIENT is None
    client2 = task_jobs._client()
    assert client2 is not client


def test_task_jobs_media_url_validation_offloop(monkeypatch) -> None:
    import asyncio

    from inference import task_jobs

    seen: dict = {}

    def fake(value, *, field):
        seen["thread"] = threading.current_thread()
        return value

    monkeypatch.setattr(task_jobs, "_validate_remote_media_url", fake)

    async def run():
        return await task_jobs._validate_remote_media_url_async(
            "http://example.com/a.png", field="image_url"
        )

    asyncio.run(run())
    assert seen["thread"] is not threading.main_thread()


# --- bounded audio / OCR uploads ----------------------------------------


def test_transcription_upload_over_max_is_rejected(monkeypatch) -> None:
    from inference.api import audio as audio_mod

    monkeypatch.setattr(audio_mod, "MAX_AUDIO_UPLOAD_BYTES", 8)
    response = TestClient(app).post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", b"1234567890", "audio/wav")},
    )
    assert response.status_code == 413


def test_ocr_rejects_upload_over_configured_limit(monkeypatch) -> None:
    from inference.api import ocr as ocr_mod

    monkeypatch.setattr(ocr_mod, "settings", SimpleNamespace(ocr_max_upload_mib=1))
    response = TestClient(app).post(
        "/v1/ocr",
        files={"file": ("a.png", b"x" * (1024 * 1024 + 1), "image/png")},
        data={"lang": "eng"},
    )
    assert response.status_code == 413
    assert "OCR_UPLOAD_TOO_LARGE" in response.text


def test_ocr_success_records_run(monkeypatch) -> None:
    from inference.api import ocr as ocr_mod
    from inference.scheduler import scheduler as global_scheduler

    class FakeOCRResponse:
        status_code = 200

        def json(self):
            return {"text": "ok", "language": "eng"}

    class FakeOCRClient:
        def __init__(self):
            self.calls = []

        async def post(self, url, **kwargs):
            self.calls.append((url, kwargs))
            return FakeOCRResponse()

    client = FakeOCRClient()
    captured: list[dict] = []

    async def fake_record(run):
        captured.append(run)

    @asynccontextmanager
    async def admit(**kwargs):
        yield

    monkeypatch.setattr(
        ocr_mod,
        "settings",
        SimpleNamespace(
            ocr_server_url="http://ocr-server:8080",
            ocr_api_key="",
            ocr_timeout_seconds=5.0,
            ocr_max_upload_mib=10,
        ),
    )
    monkeypatch.setattr(ocr_mod, "_client", lambda: client)
    monkeypatch.setattr(ocr_mod, "arecord_run", fake_record)
    monkeypatch.setattr(global_scheduler, "admit_service_task", admit)

    response = TestClient(app).post(
        "/v1/ocr",
        files={"file": ("a.png", b"PNG", "image/png")},
        data={"lang": "eng"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["text"] == "ok"
    assert client.calls, "OCR upstream was not called"
    url, kwargs = client.calls[0]
    assert url.endswith("/ocr")
    assert kwargs["params"] == {"lang": "eng"}
    assert kwargs["timeout"] == 5.0
    assert captured, "OCR run was not recorded"
    run = captured[0]
    assert run["kind"] == "ocr"
    assert run["model"] == "ocr"
    assert run["status"] == "succeeded"
    assert run["error"] is None


# --- chat non-stream error run fields -----------------------------------


def test_chat_error_run_records_error_fields(monkeypatch) -> None:
    from inference.api import chat as chat_mod
    from inference.scheduler import scheduler

    async def boom(body, request_id=None, **kwargs):
        raise InferenceError("BAD", "boom", False, 502)

    captured: list[dict] = []

    async def fake_record(run):
        captured.append(run)

    monkeypatch.setattr(scheduler, "chat", boom)
    monkeypatch.setattr(chat_mod, "arecord_run", fake_record)

    response = TestClient(app).post(
        "/v1/chat/completions",
        json={"model": "qwen3:1.7b", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 502
    assert captured, "chat error run was not recorded"
    run = captured[0]
    assert run["error_code"] == "BAD"
    assert run["error_message"] == "boom"
    assert run["status"] == "error"


# --- /v1/capabilities contract -----------------------------------------


def test_capabilities_contract_and_single_route() -> None:
    response = TestClient(app).get("/v1/capabilities")
    assert response.status_code == 200
    body = response.json()
    for key in ("aliases", "model_roles", "workloads", "routing_policies", "limits"):
        assert key in body, key
    for key in (
        "ocr_timeout_seconds",
        "ocr_max_upload_mib",
        "sd_timeout_seconds",
        "tts_timeout_seconds",
        "whisper_timeout_seconds",
    ):
        assert key in body["limits"], key
    matches = [
        p
        for p in Path("inference/api").glob("*.py")
        if '@router.get("/v1/capabilities"' in p.read_text(encoding="utf-8")
    ]
    assert matches == [Path("inference/api/models.py")]


# --- system stats offloads collection to a thread ----------------------


def test_system_stats_endpoint_offloads_collect(monkeypatch) -> None:
    import inference.api.system_stats as ss

    def fake_collect():
        return {"thread_name": threading.current_thread().name}

    monkeypatch.setattr(ss, "collect_system_stats", fake_collect)
    response = TestClient(app).get("/v1/inference/system-stats")
    assert response.status_code == 200
    assert response.json()["thread_name"] != "MainThread"


# --- acquire slot honors explicit deadline ------------------------------


@pytest.mark.asyncio
async def test_acquire_slot_honors_explicit_deadline() -> None:
    import asyncio

    from inference.scheduler import Scheduler

    instance = Scheduler.__new__(Scheduler)
    sem = asyncio.Semaphore(1)
    await sem.acquire()  # global slot busy
    instance._semaphore = sem
    instance._active = {}
    loop = asyncio.get_running_loop()
    with pytest.raises(InferenceError) as exc:
        await instance._acquire_slot("m", time.perf_counter(), "req", deadline=loop.time() - 1)
    assert exc.value.code == "QUEUE_TIMEOUT"


# --- acquire slot provider wait honors the shared deadline --------------


@pytest.mark.asyncio
async def test_acquire_slot_provider_wait_honors_deadline() -> None:
    import asyncio
    from types import SimpleNamespace

    from inference.scheduler import Scheduler

    instance = Scheduler.__new__(Scheduler)
    provider_sem = asyncio.Semaphore(1)
    await provider_sem.acquire()  # provider slot busy
    instance._semaphore = asyncio.Semaphore(1)
    instance._active = {}
    loop = asyncio.get_running_loop()
    route = SimpleNamespace(semaphore=provider_sem, provider="p")
    with pytest.raises(InferenceError) as exc:
        await instance._acquire_slot(
            "m",
            time.perf_counter(),
            "req",
            route,
            deadline=loop.time() - 1,
        )
    assert exc.value.code == "QUEUE_TIMEOUT"


# --- prepare_stream fallback re-acquire keeps the original deadline -----


def test_prepare_stream_fallback_keeps_queue_deadline() -> None:
    source = Path("inference/scheduler.py").read_text(encoding="utf-8")
    # The fallback re-acquire must reuse queue_deadline, not create a new one.
    assert "deadline=queue_deadline" in source
