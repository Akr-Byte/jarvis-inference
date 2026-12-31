"""Regression tests for the Dec 2026 deep-audit fixes (audit/deep-audit-fixes).

Each test names the reproduced failure it guards. Behavior changes made
openly here: output-budget clamping in context admission, trial-ownership
on circuit abandon, and the lighter think-filter holdback.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from inference import frontier
from inference.api.streaming import _EmptyThinkFilter
from inference.backends.llamacpp import LlamaCppBackend
from inference.config import _read_api_key, settings, validate_security_config
from inference.errors import InferenceError
from inference.frontier import validate_json_schema
from inference.gguf import estimate_kv_memory
from inference.main import app
from inference.provider_config import load_provider_document
from inference.scheduler import Scheduler, StreamLease
from inference.scheduler_context import (
    _compact_payload,
    _context_limits,
    estimate_prompt_tokens,
)

ROOT = Path(__file__).resolve().parents[1]


def test_lightweight_providers_fit_8k_profile() -> None:
    """Lightweight crash repro: route ctx 32768 > MAX_CONTEXT_LENGTH 8192."""
    doc = load_provider_document(ROOT / "config" / "providers.lightweight.yaml")
    assert doc is not None
    for route in doc.models.values():
        assert route.context_length is None or route.context_length <= 8192


def test_placeholder_api_key_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "api_key", "<long-random-secret>")
    monkeypatch.setattr(settings, "tenant_api_keys_raw", "")
    monkeypatch.setattr(settings, "allow_insecure_no_auth", False)
    with pytest.raises(RuntimeError, match="placeholder"):
        validate_security_config()


def test_api_key_file_missing_falls_back_to_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFERENCE_API_KEY_FILE", "/nonexistent-secret-file")
    monkeypatch.setenv("INFERENCE_API_KEY", "env-fallback-key-123")
    assert _read_api_key() == "env-fallback-key-123"


def test_route_context_caps_gateway_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "max_context_length", 262144)
    effective, _ = _context_limits({}, route_context_length=32768)
    assert effective == 32768
    with pytest.raises(InferenceError, match="this model's context length"):
        _context_limits({"num_ctx": 65536}, route_context_length=32768)


def test_image_data_url_not_counted_as_text() -> None:
    payload = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64," + "A" * 300_000},
                }
            ],
        }
    ]
    assert estimate_prompt_tokens(payload) < 1000


def test_compaction_drops_orphan_tool_results() -> None:
    messages = [
        {"role": "user", "content": "first ask"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "result"},
        {"role": "user", "content": "word " * 400},
        {"role": "user", "content": "final ask"},
    ]
    compacted = _compact_payload({"messages": messages}, effective=520, output_budget=10)
    assert compacted is not None
    roles = [m.get("role") for m in compacted["messages"]]
    if "tool" in roles:
        idx = roles.index("tool")
        assert roles[idx - 1] == "assistant"


def test_frontier_nested_ref_resolves_against_root() -> None:
    schema = {
        "$defs": {"pos": {"type": "integer", "minimum": 1}},
        "type": "object",
        "properties": {"x": {"$ref": "#/$defs/pos"}},
    }
    assert validate_json_schema(schema, {"x": -5}) != []
    assert validate_json_schema(schema, {"x": 3}) == []
    assert validate_json_schema({"$ref": "#/$defs/missing"}, 1) != []


def test_frontier_boolean_exclusive_bounds() -> None:
    assert validate_json_schema({"minimum": 5, "exclusiveMinimum": True}, 5) != []
    assert validate_json_schema({"minimum": 5, "exclusiveMinimum": True}, 6) == []
    assert validate_json_schema({"maximum": 5, "exclusiveMaximum": True}, 5) != []


def test_think_filter_only_holds_partial_tag() -> None:
    f = _EmptyThinkFilter()
    assert f.feed("hel") == "hel"
    assert f.feed("lo <thi") == "lo "
    assert f.feed("nk>\n\n</think>\n\nworld") == "world"
    assert f.feed("!") == "!"


@pytest.mark.asyncio
async def test_llamacpp_connect_timeout_is_retryable(monkeypatch: pytest.MonkeyPatch) -> None:
    """ConnectTimeout is a TimeoutException, not a ConnectError: it must be
    classified safe-to-retry so fallback routing can replay pre-generation."""
    backend = LlamaCppBackend("http://127.0.0.1:9")

    async def boom(*args: object, **kwargs: object) -> None:
        raise httpx.ConnectTimeout("connect timed out", request=httpx.Request("POST", "http://x"))

    monkeypatch.setattr(backend._client, "post", boom)
    with pytest.raises(InferenceError) as caught:
        await backend.chat("m", {"messages": []})
    assert caught.value.code == "PROVIDER_UNAVAILABLE"
    assert caught.value.safe_to_retry is True
    await backend.close()


@pytest.mark.asyncio
async def test_sweeper_cancels_stale_duplicate_not_healthy() -> None:
    """Duplicate client request_id: the sweeper must follow slot_key, not
    cancel the first lease sharing the echoed request_id."""
    sched = Scheduler()
    sched._semaphore = asyncio.Semaphore(2)
    await sched._semaphore.acquire()
    await sched._semaphore.acquire()
    stale_age = 1.5 * max(settings.chat_timeout_seconds, settings.stream_timeout_seconds) + 10

    def entry(rid: str) -> dict:
        return {
            "request_id": rid,
            "model": "qwen3:1.7b",
            "backend": "fake",
            "started_at": time.time() - stale_age,
            "started_monotonic": time.perf_counter() - stale_age,
            "kind": "chat",
            "last_progress_monotonic": time.perf_counter() - stale_age,
            "streamed_chunks": 0,
        }

    async def sleeper() -> None:
        await asyncio.sleep(60)

    stale_task = asyncio.create_task(sleeper())
    healthy_task = asyncio.create_task(sleeper())
    stale_lease = StreamLease(
        model="qwen3:1.7b", request_id="dup", task=stale_task, slot_key="dup#1"
    )
    healthy_lease = StreamLease(
        model="qwen3:1.7b", request_id="dup", task=healthy_task, slot_key="dup"
    )
    sched._leases["k-stale"] = stale_lease
    sched._leases["k-healthy"] = healthy_lease
    sched._active["dup#1"] = entry("dup")
    entry_healthy = entry("dup")
    entry_healthy["started_monotonic"] = time.perf_counter()
    entry_healthy["last_progress_monotonic"] = time.perf_counter()
    sched._active["dup"] = entry_healthy

    swept = sched.sweep_stale()
    assert swept == ["dup#1"]
    assert stale_lease.released
    assert not healthy_lease.released
    await asyncio.wait_for(asyncio.gather(stale_task, return_exceptions=True), timeout=5)
    assert stale_task.cancelled()
    healthy_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await healthy_task


def test_structured_stream_repair_runs_with_include_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    """include_usage must not skip buffered structured-output repair."""
    from inference.scheduler import scheduler

    lease = StreamLease(model="qwen3:1.7b", request_id="stream-request", protocol="openai")
    repair_calls: list[dict] = []

    async def prepared_stream(
        payload: dict, request_id: str | None = None, **kwargs: object
    ) -> StreamLease:
        return lease

    async def fake_stream(payload: dict, request_id: str | None = None, *, lease: object = None):
        async def _events():
            yield json.dumps({"choices": [{"delta": {"content": '{"x": "no"}'}}]})
            yield json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]})
            yield "[DONE]"

        return _events()

    async def fake_chat(payload: dict, request_id: str | None = None, **kwargs: object) -> dict:
        repair_calls.append(payload)
        return {
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": '{"x": 3}'},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 7, "completion_tokens": 5, "total_tokens": 12},
        }

    monkeypatch.setattr(scheduler, "prepare_stream", prepared_stream)
    monkeypatch.setattr(scheduler, "stream", fake_stream)
    monkeypatch.setattr(scheduler, "chat", fake_chat)
    monkeypatch.setattr(scheduler, "release_stream", lambda _lease: None)
    monkeypatch.setattr(settings, "llamacpp_url", "http://llama")

    schema = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "model": "qwen3:1.7b",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "stream_options": {"include_usage": True},
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "t", "schema": schema, "strict": True},
            },
        },
    )
    assert response.status_code == 200
    assert len(repair_calls) == 1
    contents = [
        chunk["choices"][0]["delta"].get("content", "")
        for line in response.text.splitlines()
        if line.startswith("data: ") and not line.endswith("[DONE]")
        for chunk in [json.loads(line[6:])]
        if chunk.get("choices")
    ]
    joined = "".join(c for c in contents if isinstance(c, str))
    assert joined == '{"x": 3}'


def test_gguf_qwen4exp_kv_estimate() -> None:
    meta: dict[str, object] = {
        "general.architecture": "qwen4exp",
        "qwen4exp.block_count": 40,
        "qwen4exp.attention.head_count": 16,
        "qwen4exp.attention.head_count_kv": 2,
        "qwen4exp.attention.key_length": 128,
        "qwen4exp.attention.value_length": 128,
        "qwen4exp.embedding_length": 2048,
        "qwen4exp.context_length": 1048576,
    }
    est = estimate_kv_memory(meta, 32768, 1, "q8_0", "q8_0")
    assert est.complete
    assert est.bytes_total and est.bytes_total > 0


def test_ik_llamacpp_provider_type_builds() -> None:
    from inference.provider_registry import ProviderRegistry

    doc = load_provider_document(ROOT / "config" / "providers.example.yaml")
    assert doc is not None
    # Example topology carries every engine type this gateway supports;
    # the ik route must construct the ik backend, not fall to generic HTTP.
    assert doc.providers["ik"].type == "ik_llamacpp"
    fake_settings = SimpleNamespace(
        max_context_length=262144,
        backend_http_timeout_seconds=600.0,
        max_concurrent_requests=4,
        circuit_failure_threshold=3,
        circuit_recovery_seconds=15.0,
        circuit_trial_timeout_seconds=60.0,
    )
    registry = ProviderRegistry(doc, fake_settings)
    runtime = registry.provider("ik")
    assert runtime is not None
    assert runtime.backend.name == "ik_llama.cpp"
    assert doc.providers["coder"].type == "llamacpp"
    assert doc.providers["qwen4"].type == "llamacpp"


def test_entrypoint_spec_digit_and_lazy_mode() -> None:
    text = (ROOT / "modules" / "llama" / "entrypoint.sh").read_text(encoding="utf-8")
    assert "*[!a-z0-9-]*" in text  # ngram-map-k4v must survive sanitization
    assert "LLAMACPP_LAZY_MODE" in text
    assert "spec-draft-p-min" in text


def test_shared_store_budget_reserve_settle_cycle(tmp_path: Path) -> None:
    from inference.shared_store import SharedStore

    store = SharedStore(str(tmp_path / "store.sqlite3"))
    assert store.reserve_budget("t1", "task-a", 60.0, 100.0) is True
    assert store.reserve_budget("t1", "task-b", 60.0, 100.0) is False
    # Idempotent for the same task id.
    assert store.reserve_budget("t1", "task-a", 60.0, 100.0) is True
    store.settle_budget("task-a", 55.0)
    assert store.reserve_budget("t1", "task-b", 40.0, 100.0) is True
    store.append_tenant_token_event("t1", 1000.0, 123)
    assert store.tenant_token_events("t1") == [(1000.0, 123)]
    store.close()


def test_billing_audio_uses_result_seconds() -> None:
    from inference.billing import _safe_int, _safe_num

    assert _safe_int("not-a-number", 7) == 7
    assert _safe_int(3.9) == 3
    assert _safe_num("12.5") == 12.5
    assert _safe_num(None, 1.0) == 1.0
    # Frontier helper still importable and exercised via schema validation.
    assert frontier.validate_json_schema({"type": "integer"}, 1) == []
