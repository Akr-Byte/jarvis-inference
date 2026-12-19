"""Regression tests for market-readiness gap closure (frontier + scheduler + security)."""

import asyncio
import json

import pytest

from inference.errors import InferenceError
from inference.frontier import validate_json_schema, validate_structured_output
from inference.scheduler import Scheduler, _compact_payload, _context_limits


def test_context_limits_rejects_non_integer_and_nonpositive() -> None:
    for bad in ({"num_ctx": "abc"}, {"num_ctx": -1}, {"num_ctx": 1.5}):
        with pytest.raises(InferenceError):
            _context_limits(bad)
    for bad in ({"max_tokens": 0}, {"max_tokens": -5}, {"max_tokens": "x"}):
        with pytest.raises(InferenceError):
            _context_limits(bad)
    assert _context_limits({})[1] >= 1


def test_compact_payload_keeps_newest_and_system() -> None:
    payload = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "X" * 100000},
            {"role": "user", "content": "newest question"},
        ]
    }
    out = _compact_payload(payload, effective=512, output_budget=16)
    assert out is not None
    texts = [m["content"] for m in out["messages"]]
    assert "newest question" in texts
    assert "sys" in texts
    assert not any("X" * 100000 == t for t in texts)


def test_json_schema_oneOf_exactly_one() -> None:
    schema = {"oneOf": [{"type": "integer"}, {"type": "number"}]}
    assert validate_json_schema(schema, 1)  # matches both -> not exactly one
    assert validate_json_schema(schema, "x")  # matches zero -> not exactly one
    assert not validate_json_schema(schema, 1.5)  # matches number only -> exactly one


def test_json_schema_not_and_sibling_keywords_applied() -> None:
    assert validate_json_schema({"not": {"type": "string"}}, "x")
    assert validate_json_schema({"anyOf": [{"type": "string"}], "minLength": 5}, "abc")
    assert not validate_json_schema({"anyOf": [{"type": "string"}], "minLength": 3}, "abcd")


def test_json_schema_local_ref_and_boolean_schema() -> None:
    schema = {"$ref": "#/$defs/s", "$defs": {"s": {"type": "string"}}}
    assert validate_json_schema(schema, 1)
    assert not validate_json_schema(schema, "ok")
    assert validate_json_schema(False, "x")
    assert not validate_json_schema(True, "x")


def test_json_schema_malformed_keywords_do_not_crash() -> None:
    for schema in (
        {"type": "string", "minLength": "abc"},
        {"type": "number", "minimum": "x"},
        {"type": "number", "multipleOf": 0.1},
        {"type": "array", "minItems": None},
        {"type": "object", "properties": []},
    ):
        assert isinstance(
            validate_json_schema(schema, "x" if schema["type"] != "number" else 1, _path="$"), list
        )


def test_json_schema_rejects_nan_and_inf() -> None:
    assert validate_json_schema({"type": "number"}, float("nan"))
    assert validate_json_schema({"type": "number", "multipleOf": 0.1}, float("nan"))
    assert validate_structured_output({"response_format": {"type": "json_object"}}, "NaN") == [
        "content is not valid JSON"
    ] or validate_structured_output({"response_format": {"type": "json_object"}}, "NaN")


def test_structured_output_fenced_and_think() -> None:
    # frontier validator strips fence; <think> handled at api layer
    assert (
        validate_structured_output(
            {"response_format": {"type": "json_object"}}, '```json\n{"a":1}\n```'
        )
        == []
    )


def test_json_object_rejects_non_object() -> None:
    assert validate_structured_output({"response_format": {"type": "json_object"}}, "[1,2]")
    assert not validate_structured_output({"response_format": {"type": "json_object"}}, '{"a":1}')


def test_json_loads_strict_nan() -> None:
    with pytest.raises(ValueError):
        json.loads("NaN", parse_constant=lambda _v: (_ for _ in ()).throw(ValueError()))


@pytest.mark.asyncio
async def test_duplicate_request_id_does_not_leak() -> None:
    s = Scheduler()
    s._semaphore = asyncio.Semaphore(4)

    class R:
        provider = "x"
        semaphore = None

    k1 = await s._acquire_slot("m", 0.0, "dup", R())
    k2 = await s._acquire_slot("m", 0.0, "dup", R())
    assert (k1, k2) == ("dup", "dup#1")
    assert s._semaphore._value == 2
    # Out-of-order release frees ITS OWN slot (not the first matching id).
    s._release_slot(k2, "m")
    assert s._semaphore._value == 3
    assert "dup" in s._active and "dup#1" not in s._active
    s._release_slot(k1, "m")
    assert s._semaphore._value == 4
    assert s._provider_active == {}
    assert list(s._active) == []


@pytest.mark.asyncio
async def test_swept_streaming_does_not_leak_model_gauge() -> None:
    import time

    from inference.scheduler import StreamLease

    s = Scheduler()
    s._semaphore = asyncio.Semaphore(4)
    s._activate_model("m")
    s._activate_model("m")  # concurrent other request
    lease = StreamLease(
        model="m",
        request_id="A",
        payload={},
        provider="x",
        backend=None,
        upstream_model="m",
        protocol="openai",
        circuit=s.circuit,
        cache_key=None,
    )
    s._leases["A"] = lease
    s._active["A"] = {
        "request_id": "A",
        "model": "m",
        "provider": "x",
        "started_monotonic": time.perf_counter() - 99999,
        "started_at": 0,
        "provider_semaphore": None,
        "slot_key": "A",
    }
    s._active["B"] = {
        "request_id": "B",
        "model": "m",
        "provider": "x",
        "started_monotonic": time.perf_counter(),
        "started_at": 0,
        "provider_semaphore": None,
        "slot_key": "B",
    }
    s.sweep_stale()
    s._deactivate_model("m")  # B finishes
    assert s._model_active == {}


def test_rate_limit_middleware_blocks_excess(monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from inference.config import settings
    from inference.main import app

    monkeypatch.setattr(settings, "rate_limit_requests", 2)
    monkeypatch.setattr(settings, "rate_limit_window_seconds", 60.0)
    monkeypatch.setattr(settings, "allow_insecure_no_auth", True)
    monkeypatch.setattr(settings, "api_key", "")
    client = TestClient(app)
    assert client.get("/v1/models").status_code == 200
    assert client.get("/v1/models").status_code == 200
    blocked = client.get("/v1/models")
    assert blocked.status_code == 429
    assert blocked.json()["error"]["code"] == "RATE_LIMITED"
    assert blocked.headers.get("X-RateLimit-Limit") == "2"
    assert blocked.headers.get("Retry-After")


def test_capability_enforcement() -> None:
    from inference.errors import InferenceError

    # `scheduler._legacy_route` produces full-capability legacy routes.
    from inference.scheduler import (
        _LEGACY_CAPABILITIES,
        ResolvedRoute,
        _enforce_request_capabilities,
        _require_capability,
    )

    legacy = ResolvedRoute(
        model="m",
        upstream_model="m",
        provider="x",
        backend=None,
        circuit=None,
        capabilities=_LEGACY_CAPABILITIES,
    )
    _enforce_request_capabilities(
        legacy, {"tools": [{"x": 1}], "response_format": {"type": "json_object"}}
    )

    bare = ResolvedRoute(
        model="m",
        upstream_model="m",
        provider="x",
        backend=None,
        circuit=None,
        capabilities=("chat",),
    )
    with pytest.raises(InferenceError):
        _require_capability(bare, "streaming", "stream=true")
    with pytest.raises(InferenceError):
        _enforce_request_capabilities(bare, {"tools": [{"x": 1}]})
    with pytest.raises(InferenceError):
        _enforce_request_capabilities(
            bare, {"response_format": {"type": "json_schema", "json_schema": {}}}
        )
    with pytest.raises(InferenceError):
        _enforce_request_capabilities(
            bare,
            {
                "messages": [
                    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}
                ]
            },
        )


def test_per_tenant_request_quota(monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from inference.api import _TENANT_REQUEST_COUNTS
    from inference.config import settings
    from inference.main import app

    monkeypatch.setattr(settings, "tenant_api_keys_raw", "acme=tenant-key-acme")
    monkeypatch.setattr(settings, "api_key", "global-key")
    monkeypatch.setattr(settings, "tenant_request_quotas_raw", "acme=1")
    monkeypatch.setattr(settings, "allow_insecure_no_auth", False)
    monkeypatch.setattr(settings, "admin_api_key", "")
    _TENANT_REQUEST_COUNTS.clear()

    async def fake_chat(payload, request_id=None, tenant=None, actor=None):
        return {"model": payload.get("model", "x"), "choices": [], "usage": {}}

    from inference.scheduler import scheduler as _sched

    monkeypatch.setattr(_sched, "chat", fake_chat)
    client = TestClient(app)
    h = {"Authorization": "Bearer tenant-key-acme", "Content-Type": "application/json"}
    body = {"model": settings.default_model, "messages": [{"role": "user", "content": "hi"}]}
    assert client.post("/v1/chat/completions", headers=h, json=body).status_code == 200
    assert client.post("/v1/chat/completions", headers=h, json=body).status_code == 429


def test_compact_payload_pins_first_user_message() -> None:
    """Long sessions: the ORIGINAL first ask survives compaction alongside
    the newest turn (suffix-only compaction used to drop it silently)."""
    payload = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "ORIGINAL ASK please do X"},
            {"role": "user", "content": "Y" * 20000},
            {"role": "user", "content": "newest question"},
        ]
    }
    out = _compact_payload(payload, effective=512, output_budget=16)
    assert out is not None
    texts = [m["content"] for m in out["messages"]]
    assert texts[0] == "sys"
    assert "ORIGINAL ASK please do X" in texts
    assert "newest question" in texts
    assert not any(t.startswith("YYY") for t in texts)
    # Original ask stays ahead of the newest turn (chronological order).
    assert texts.index("ORIGINAL ASK please do X") < texts.index("newest question")


def test_protocol_header_is_enforced_on_get_endpoints(monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from inference.api._common import INFERENCE_PROTOCOL_HEADER, INFERENCE_PROTOCOL_VERSION
    from inference.config import settings
    from inference.main import app

    monkeypatch.setattr(settings, "allow_insecure_no_auth", True)
    monkeypatch.setattr(settings, "api_key", "")
    client = TestClient(app)
    assert client.get("/v1/providers").status_code == 200
    rejected = client.get(
        "/v1/providers",
        headers={INFERENCE_PROTOCOL_HEADER: str(INFERENCE_PROTOCOL_VERSION + 1)},
    )
    assert rejected.status_code == 426


async def test_sd_client_is_reused_across_timeouts() -> None:
    from inference.api.images import _sd_client, close_sd_clients

    first = _sd_client()
    second = _sd_client()
    try:
        assert first is second
    finally:
        await close_sd_clients()


async def test_rate_limit_shared_store_does_not_block_loop(monkeypatch) -> None:
    import asyncio
    import time

    from inference import main as main_mod

    class SlowStore:
        def hit(self, *args):
            time.sleep(0.2)
            return 1

    monkeypatch.setattr(main_mod, "_shared_rate_store", lambda: SlowStore())
    monkeypatch.setattr(main_mod.settings, "rate_limit_requests", 10)
    monkeypatch.setattr(main_mod.settings, "rate_limit_window_seconds", 60.0)

    async def downstream(scope, receive, send):
        return None

    middleware = main_mod.RateLimitMiddleware(downstream)
    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    scope = {
        "type": "http",
        "path": "/v1/chat/completions",
        "headers": [],
        "client": ("1.2.3.4", 1234),
    }

    async def receive():
        return {"type": "http.request"}

    async def send(message):
        return None

    ticker_task = asyncio.create_task(ticker())
    try:
        await middleware(scope, receive, send)
    finally:
        ticker_task.cancel()
        try:
            await ticker_task
        except asyncio.CancelledError:
            pass
    # The event loop kept running while the store call was blocked in a thread.
    assert ticks >= 5


async def test_auth_keeps_tenant_quota_store_off_the_loop(monkeypatch) -> None:
    import asyncio
    import time

    from starlette.requests import Request

    from inference.api import auth as auth_mod
    from inference.config import settings

    monkeypatch.setattr(settings, "api_key", "")
    monkeypatch.setattr(settings, "allow_insecure_no_auth", True)
    monkeypatch.setattr(settings, "tenant_api_keys_raw", "acme=tenant-key-acme")

    def slow_quota(request) -> None:
        time.sleep(0.2)

    monkeypatch.setattr(auth_mod, "_enforce_tenant_quota", slow_quota)
    request = Request({"type": "http", "headers": [], "state": {}})

    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    ticker_task = asyncio.create_task(ticker())
    try:
        tenant = await auth_mod._auth("tenant-key-acme", request)
    finally:
        ticker_task.cancel()
        try:
            await ticker_task
        except asyncio.CancelledError:
            pass
    assert tenant == "acme"
    assert ticks >= 5
