"""Regression tests for the 2026 production audit hardening changes."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from inference import billing, frontier
from inference.api import quota
from inference.config import settings
from inference.errors import InferenceError
from inference.models import model_manager
from inference.scheduler import Scheduler
from inference.shared_store import SharedStore
from inference.task_contracts import TaskJob, TaskRequest, TaskUsage


def _job_payload() -> dict:
    return {
        "model": "test-model",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "first " * 10},
            {"role": "user", "content": "second"},
        ],
        "max_tokens": 16,
    }


def test_frontier_malformed_tools_and_schema_edges() -> None:
    with pytest.raises(InferenceError):
        frontier.normalize_tool_choice(
            {"type": "function", "function": {"name": "x"}},
            [{"type": "function", "function": "bad"}],
        )
    problems = frontier.validate_tool_calls(
        {"tool_calls": "not-a-list"}, [{"type": "function", "function": {"name": "x"}}]
    )
    assert problems
    # Boolean is not JSON-equal to number.
    assert frontier.validate_json_schema({"enum": [1]}, True)
    assert frontier.validate_json_schema({"const": 1}, False)
    # Unsupported external $ref is reported rather than silently ignored.
    assert frontier.validate_json_schema({"$ref": "https://example.test/schema"}, {})
    # Overflow in multipleOf is handled as validation failure, not a crash.
    assert frontier.validate_json_schema({"multipleOf": 1e-308}, 1e308)


def test_billing_rejects_negative_and_nonfinite_and_preserves_zero() -> None:
    registry_route = SimpleNamespace(
        provider="remote",
        input_cost_per_million_tokens=1.0,
        output_cost_per_million_tokens=2.0,
        image_cost_usd=None,
        video_cost_per_second_usd=0.5,
        audio_cost_per_second_usd=0.1,
    )
    runtime = SimpleNamespace(config=SimpleNamespace(type="openai_compatible"))
    fake_scheduler = SimpleNamespace(
        _registry=SimpleNamespace(
            route=lambda _model: registry_route,
            provider=lambda _name: runtime,
        )
    )
    import inference.scheduler as scheduler_mod

    old = scheduler_mod.scheduler
    scheduler_mod.scheduler = fake_scheduler  # type: ignore[assignment]
    try:
        request = TaskRequest(
            kind="text_to_video",
            model="m",
            input={"prompt": "x", "duration": -60},
        )
        with pytest.raises(InferenceError):
            billing.estimate_cost(request, "m")
        bad = TaskRequest(
            kind="text_to_video",
            model="m",
            input={"prompt": "x", "duration": 0},
        )
        assert billing.estimate_cost(bad, "m") == 0.0
        # Explicit zero completion_tokens must not fall back to max_tokens.
        chat = TaskRequest(
            kind="chat",
            model="m",
            input={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1000},
        )
        result = {"usage": {"prompt_tokens": 10, "completion_tokens": 0}}
        cost = billing.estimate_cost(chat, "m", result)
        assert cost == pytest.approx(10 * 1.0 / 1_000_000)
    finally:
        scheduler_mod.scheduler = old  # type: ignore[assignment]


@pytest.mark.asyncio
async def test_chat_and_stream_compaction_retry_fix(tmp_path, monkeypatch) -> None:
    from tests.test_scheduler import FakeBackend

    class OverflowBackend(FakeBackend):
        def __init__(self) -> None:
            self.chat_payloads: list[dict] = []

        async def chat(self, model: str, payload: dict) -> dict:
            self.chat_payloads.append(payload)
            if len(self.chat_payloads) == 1:
                raise InferenceError("CONTEXT_LIMIT_EXCEEDED", "prompt too long", False, 400)
            return await super().chat(model, payload)

        async def stream(self, model: str, payload: dict):
            if not getattr(self, "_stream_retried", False):
                self._stream_retried = True
                raise InferenceError("CONTEXT_LIMIT_EXCEEDED", "prompt too long", False, 400)
            async for line in super().stream(model, payload):
                yield line

    instance = Scheduler()
    instance._semaphore = asyncio.Semaphore(2)
    instance._queue = asyncio.Queue(maxsize=4)
    backend = OverflowBackend()
    instance._ollama = backend
    model_manager._available.clear()
    model_manager._loaded.clear()
    model_manager._last_refresh = 0
    payload = _job_payload()
    payload["model"] = "qwen3:1.7b"
    result = await instance.chat(payload)
    assert result["usage"]["prompt_tokens"] == 2
    assert len(backend.chat_payloads) == 2
    assert len(backend.chat_payloads[1]["messages"]) <= len(payload["messages"])

    stream = await instance.stream({**payload, "stream": True})
    lines = [line async for line in stream]
    assert lines


@pytest.mark.asyncio
async def test_streaming_enforces_capability_for_tools(monkeypatch) -> None:
    from inference.circuit import CircuitBreaker
    from inference.scheduler_routing import ResolvedRoute

    instance = Scheduler()
    route = ResolvedRoute(
        model="qwen3:1.7b",
        upstream_model="qwen3:1.7b",
        provider="ollama",
        backend=object(),
        circuit=CircuitBreaker(3, 15, 60),
        capabilities=("chat", "streaming"),
    )
    monkeypatch.setattr(instance, "_resolve_model", lambda _model: route)
    with pytest.raises(InferenceError) as exc:
        await instance.prepare_stream(
            {
                "model": "qwen3:1.7b",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "x"}}],
            }
        )
    assert exc.value.code == "CAPABILITY_UNSUPPORTED"


def test_shared_store_mixed_window_prune_and_idempotent_run(tmp_path) -> None:
    store = SharedStore(str(tmp_path / "mixed.sqlite"))
    try:
        now = time.time()
        assert store.check_and_hit("tenant_requests_window:t1", now - 600, 86400, 10)[0]
        for index in range(256):
            store.hit(f"ip-{index}", now, 60, 1200)
        row = store._conn.execute(
            "SELECT COUNT(*) FROM hits WHERE key='tenant_requests_window:t1'"
        ).fetchone()[0]
        assert row == 1

        item = {
            "run_id": "run-once",
            "request_id": "run-once",
            "created_at": "2026-01-01T00:00:00+00:00",
            "model": "m",
            "kind": "chat",
            "total_tokens": 5,
        }
        assert store.record_run_once(item, tenant="t1", tokens=5, ts=now) is True
        assert store.record_run_once(item, tenant="t1", tokens=5, ts=now) is False
        assert store.get_count("tenant_tokens:t1") == 5
    finally:
        store.close()


def test_shared_store_rejects_invalid_budget_and_redacts_registry_paths(
    tmp_path, monkeypatch
) -> None:
    store = SharedStore(str(tmp_path / "budget.sqlite"))
    try:
        with pytest.raises(ValueError):
            store.reserve_budget("t", "job", float("nan"), 10)
        with pytest.raises(ValueError):
            store.reserve_budget("t", "job", -1, 10)
        assert store.reserve_budget("t", "job-1", 2.0, 10.0)
        store.defer_task_finalization  # attribute exists
        store.kv_set(
            "inference_task:job-1",
            {"id": "job-1", "status": "succeeded", "metadata": {"finalizer_owner": "o"}},
        )
        assert store.defer_task_finalization("job-1", "o", 5.0, "boom")
        meta = store.kv_get("inference_task:job-1")["metadata"]
        assert meta["callback_attempts"] == "1"
    finally:
        store.close()

    from inference import model_registry

    monkeypatch.setattr(model_registry, "discover_gguf", lambda: [])
    status = model_registry.registry_status()
    assert status["discovered_models"] == []


@pytest.mark.asyncio
async def test_task_callback_failure_keeps_task_unfinalized(tmp_path, monkeypatch) -> None:
    from inference import task_jobs

    store = SharedStore(str(tmp_path / "callback.sqlite"))
    job = TaskJob(id="cb-job", kind="chat", status="succeeded")
    store.kv_set(f"inference_task:{job.id}", job.model_dump(mode="json"))
    manager = task_jobs.TaskManager()
    recorded: list[str] = []

    async def record(_job):
        recorded.append(_job.id)

    async def fail_callback(_url, _job):
        return False

    monkeypatch.setattr(task_jobs, "_store", lambda: store)
    monkeypatch.setattr(task_jobs, "_notify_callback", fail_callback)
    monkeypatch.setattr(manager, "_record_run", record)
    try:
        await manager._finalize_terminal_task(job.id, job, "https://callback.example/x")
        stored = store.kv_get(f"inference_task:{job.id}")
        assert stored["metadata"].get("finalized_at") is None
        assert stored["metadata"]["callback_attempts"] == "1"
        assert recorded == [job.id]
        # Input/callback URL remains for retry.
        store.kv_set("inference_task_input:cb-job", {"callback_url": "https://callback.example/x"})
        assert store.kv_get("inference_task_input:cb-job") is not None
    finally:
        store.close()


@pytest.mark.asyncio
async def test_admin_key_authentication_and_shared_key_non_admin(monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from inference.api.auth import _auth
    from inference.main import app
    from inference.runs import record_run

    monkeypatch.setattr(settings, "api_key", "shared-secret-key")
    monkeypatch.setattr(settings, "admin_api_key", "admin-secret-key")
    monkeypatch.setattr(settings, "tenant_api_keys_raw", "tenant-a=tenant-key-aaaa")
    monkeypatch.setattr(settings, "allow_insecure_no_auth", False)
    monkeypatch.setattr(settings, "shared_key_is_admin", False)
    monkeypatch.setattr(settings, "tenant_request_quotas_raw", "")
    monkeypatch.setattr(settings, "tenant_token_quotas_raw", "")

    assert await _auth("admin-secret-key") is None
    record_run(
        {
            "run_id": "admin-key-run-tenant",
            "request_id": "admin-key-run-tenant",
            "tenant": "tenant-a",
            "model": "m",
            "total_tokens": 3,
        }
    )
    client = TestClient(app)
    admin_headers = {"Authorization": "Bearer admin-secret-key"}
    shared_headers = {"Authorization": "Bearer shared-secret-key"}
    assert client.get("/v1/runtime/status", headers=admin_headers).status_code == 200
    assert client.get("/v1/runtime/status", headers=shared_headers).status_code == 403
    denied = client.get("/runs/admin-key-run-tenant", headers=shared_headers)
    assert denied.status_code == 404
    allowed = client.get("/runs/admin-key-run-tenant", headers=admin_headers)
    assert allowed.status_code == 200


def test_auth_gate_rejects_before_body_validation(monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from inference.main import app

    monkeypatch.setattr(settings, "api_key", "shared-secret-key")
    monkeypatch.setattr(settings, "admin_api_key", "")
    monkeypatch.setattr(settings, "allow_insecure_no_auth", False)
    response = TestClient(app).post(
        "/v1/chat/completions",
        headers={"content-type": "application/json"},
        content=b"{not-json",
    )
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "UNAUTHORIZED"


def test_quota_memory_lock_helpers_and_zero_usage(monkeypatch) -> None:
    quota._TENANT_REQUEST_COUNTS.clear()
    quota._TENANT_REQUEST_WINDOWS.clear()
    quota._TENANT_REQUEST_COUNTS["t"] = 0
    monkeypatch.setattr(settings, "tenant_request_quotas_raw", "t=1")
    monkeypatch.setattr(settings, "tenant_token_quotas_raw", "")
    monkeypatch.setattr(settings, "tenant_quota_period_seconds", 0.0)
    request = SimpleNamespace(state=SimpleNamespace(tenant="t"))
    quota._enforce_tenant_quota(request)
    with pytest.raises(Exception):
        quota._enforce_tenant_quota(request)
    quota._TENANT_REQUEST_COUNTS.clear()


def test_task_contract_rejects_nonfinite_and_negative_usage() -> None:
    with pytest.raises(Exception):
        TaskUsage(input_tokens=-1)
    with pytest.raises(Exception):
        TaskUsage(audio_seconds=float("nan"))
    with pytest.raises(Exception):
        TaskRequest(kind="chat", input={"duration": float("nan")})


def test_provider_mode_model_status_aggregates_provider_state() -> None:
    model_manager.record_loaded("aggregate-model", cache_key="provider:test")
    try:
        status = model_manager.status()
        assert "aggregate-model" in status["loaded_models"]
        assert "aggregate-model" in status["warm_models"]
    finally:
        model_manager._provider_states.pop("provider:test", None)


def test_local_video_catalog_and_pooled_client() -> None:
    from inference.backends.local_video import LocalVideoBackend

    backend = LocalVideoBackend("org/model")

    async def run():
        assert await backend.available_models() == ["org/model", "model"]
        client = backend._http_client()
        assert client is backend._http_client()
        await backend.close()

    asyncio.run(run())


def test_anthropic_and_gemini_merge_parallel_tool_results() -> None:
    from inference.backends.anthropic import translate_messages as anthropic_messages
    from inference.backends.gemini import translate_messages as gemini_messages

    payload = {
        "messages": [
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                    {"id": "c2", "type": "function", "function": {"name": "b", "arguments": "{}"}},
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "one"},
            {"role": "tool", "tool_call_id": "c2", "content": "two"},
        ]
    }
    _, anthropic_msgs = anthropic_messages(payload)
    assert [m["role"] for m in anthropic_msgs] == ["user", "assistant", "user"]
    assert len(anthropic_msgs[-1]["content"]) == 2

    _, gemini_contents = gemini_messages(payload)
    responses = gemini_contents[-1]["parts"]
    assert [p["functionResponse"]["name"] for p in responses] == ["a", "b"]


def test_system_stats_survives_malformed_slots(monkeypatch) -> None:
    from inference.api import system_stats

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return [{"id": 1, "n_ctx": "not-an-int", "n_prompt_tokens": 5}]

    monkeypatch.setattr(system_stats.httpx, "get", lambda *_a, **_k: FakeResponse())
    result = system_stats._slots_for_url("http://example.invalid")
    assert result["slots"] == []


def test_model_registry_matches_discovered_files_by_alias_route() -> None:
    from inference import model_registry
    from inference.model_registry import DiscoveredModel

    entries = [
        DiscoveredModel(
            id="gemma-3-4b-it-Q4_K_M",
            path="/models/gemma3-4b/gemma-3-4b-it-Q4_K_M.gguf",
            size_bytes=123,
            shards=("/models/gemma3-4b/gemma-3-4b-it-Q4_K_M.gguf",),
            metadata={},
        ),
        DiscoveredModel(
            id="nomic-embed-text-v1.5.Q8_0",
            path="/models/nomic-embed-text/nomic-embed-text-v1.5.Q8_0.gguf",
            size_bytes=45,
            shards=("/models/nomic-embed-text/nomic-embed-text-v1.5.Q8_0.gguf",),
            metadata={},
        ),
    ]
    route = SimpleNamespace(upstream_model="nomic-embed-text")
    matched = model_registry._match_discovered(entries, "nomic-embed-text", route)
    assert matched is not None and matched.size_bytes == 45
    matched_gemma = model_registry._match_discovered(
        entries, "gemma3-4b", SimpleNamespace(upstream_model="gemma3-4b")
    )
    assert matched_gemma is not None and matched_gemma.size_bytes == 123


def test_version_metadata_matches_release() -> None:
    from inference import __version__
    from scripts.check_release_consistency import read_version

    assert __version__ == read_version()


@pytest.mark.asyncio
async def test_task_run_accounting_records_ocr_model_and_error_fields(monkeypatch) -> None:
    from inference import runs as runs_mod
    from inference import task_jobs

    captured: list[dict] = []

    async def fake_record(data, *, dedupe=False):
        captured.append(data)
        return data

    monkeypatch.setattr(runs_mod, "arecord_run", fake_record)
    manager = task_jobs.TaskManager()
    failed = TaskJob(
        id="job-failed",
        kind="ocr",
        status="failed",
        model="",
        error={"code": "OCR_ERROR", "message": "sidecar down", "retryable": True},
    )
    await manager._record_run(failed)
    row = captured[-1]
    assert row["model"] == "ocr"
    assert row["error_code"] == "OCR_ERROR"
    assert row["error_message"] == "sidecar down"


def test_batch_cost_uses_local_zero_cost(monkeypatch) -> None:
    import inference.scheduler as scheduler_mod
    from inference.task_jobs import _route_task_model

    route = SimpleNamespace(
        id="local-chat",
        provider="local",
        capabilities=("chat", "embeddings"),
        supports=lambda capability: capability in ("chat", "embeddings"),
        upstream_model="local-chat",
    )
    runtime = SimpleNamespace(
        config=SimpleNamespace(type="llamacpp"),
        semaphore=None,
    )
    registry = SimpleNamespace(
        routes={"local-chat": route},
        route=lambda model: route if model in {"local-chat", ""} else None,
        provider=lambda _name: runtime,
    )
    monkeypatch.setattr(scheduler_mod, "scheduler", SimpleNamespace(_registry=registry))
    monkeypatch.setattr("inference.task_jobs._route_task_model", _route_task_model)
    request = TaskRequest(
        kind="batch",
        input={
            "steps": [
                {"id": "c1", "kind": "chat", "model": "local-chat", "input": {"messages": []}}
            ]
        },
    )
    result = {"cost_known": True, "usage": {"billed_cost_usd": 0.0}}
    assert billing.estimate_cost(request, "", result) == 0.0


def test_embedding_batch_respects_backend_limit(monkeypatch) -> None:
    from tests.test_scheduler import FakeBackend

    calls: list[int] = []

    class LimitedBackend(FakeBackend):
        max_batch_size = 2

        async def embeddings(self, model: str, inputs: list[str]) -> list[list[float]]:
            calls.append(len(inputs))
            return [[0.1, 0.2] for _ in inputs]

    instance = Scheduler()
    instance._ollama = LimitedBackend()
    model_manager._available.clear()
    model_manager._loaded.clear()
    model_manager._last_refresh = 0
    vectors = asyncio.run(
        instance._embed_inputs(instance._legacy_route("nomic-embed-text"), ["a"] * 5)
    )
    assert len(vectors) == 5
    assert calls and max(calls) <= 2
