"""Regression tests for independent-audit fixes."""

from __future__ import annotations

import json

import pytest

from inference import scheduler as sched_mod
from inference.api import _accepts_kwarg
from inference.scheduler import ResolvedRoute, Scheduler, StreamLease


def test_accepts_kwarg() -> None:
    async def a(body, request_id=None, tenant=None, actor=None): ...
    async def b(body, request_id=None): ...
    async def c(body, request_id=None, **kwargs): ...

    assert _accepts_kwarg(a, "tenant")
    assert _accepts_kwarg(a, "actor")
    assert not _accepts_kwarg(b, "tenant")
    assert _accepts_kwarg(c, "tenant")


@pytest.mark.asyncio
async def test_ollama_stream_records_prompt_and_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeBackend:
        name = "ollama"
        protocol = "ollama"

        async def stream(self, model, payload):
            yield json.dumps({"message": {"content": "hi"}})
            yield json.dumps(
                {"done": True, "prompt_eval_count": 7, "eval_count": 11, "done_reason": "stop"}
            )

    class FakeCircuit:
        def success(self): ...
        def abandon_trial(self): ...

    scheduler = Scheduler.__new__(Scheduler)
    route = ResolvedRoute(
        model="m",
        upstream_model="m",
        provider="ollama",
        backend=FakeBackend(),
        circuit=FakeCircuit(),
        cache_key=None,
        protocol="ollama",
    )
    scheduler._resolve_model = lambda _m: route  # type: ignore[attr-defined]
    scheduler._backend_failure = lambda *_a, **_k: None  # type: ignore[attr-defined]
    scheduler._record_circuit = lambda *_a, **_k: None  # type: ignore[attr-defined]
    scheduler._record_loaded = lambda *_a, **_k: None  # type: ignore[attr-defined]
    scheduler.release_stream = lambda _lease: None  # type: ignore[attr-defined]

    recorded: list[dict] = []

    async def fake_record(payload):
        recorded.append(payload)

    monkeypatch.setattr(sched_mod, "arecord_run", fake_record)

    lease = StreamLease(
        model="m",
        request_id="r1",
        upstream_model="m",
        provider="ollama",
        backend=FakeBackend(),
        protocol="ollama",
        circuit=FakeCircuit(),
    )
    async for _line in scheduler._stream_prepared({"model": "m", "messages": []}, lease):
        pass

    assert recorded, "streaming run was not recorded"
    run = recorded[0]
    assert run["prompt_tokens"] == 7
    assert run["completion_tokens"] == 11
    assert run["total_tokens"] == 18


def test_memory_rolling_request_accurate_retry_after_and_no_inflate_on_reject() -> None:
    from inference.api import _TENANT_REQUEST_WINDOWS, _memory_rolling_request

    _TENANT_REQUEST_WINDOWS.clear()
    tenant = "acme"
    period = 60.0
    quota = 1
    now = 1_000.0
    _TENANT_REQUEST_WINDOWS[tenant] = [now - 10.0]  # first in-window hit
    allowed, retry_after = _memory_rolling_request(tenant, period, quota, now)
    assert not allowed
    assert retry_after == 50  # earliest in-window expiry - now
    assert _TENANT_REQUEST_WINDOWS[tenant] == [now - 10.0]  # rejected not appended
    # after oldest expires, rejected hits were not inserted
    allowed2, _ = _memory_rolling_request(tenant, period, quota, now + retry_after + 1)
    assert allowed2


def test_shared_store_check_and_hit_accurate_retry_and_rejected_not_recorded(tmp_path) -> None:
    from inference.shared_store import SharedStore

    store = SharedStore(str(tmp_path / "shared.sqlite3"))
    key = "tenant_requests_window:acme"
    assert store.check_and_hit(key, 100.0, 60.0, 1)[0]
    allowed, retry_after, _count = store.check_and_hit(key, 110.0, 60.0, 1)
    assert not allowed
    assert retry_after == 50
    # rejected at ts=110 wasn't inserted; at ts=161 original expires, no extra rejected hit
    assert store.check_and_hit(key, 161.0, 60.0, 1)[0]


def test_token_quota_retry_after_finds_earliest_sufficient_expiry() -> None:
    import uuid

    import inference.api as api
    from inference.runs import record_run

    tenant = f"acme-retry-{uuid.uuid4().hex[:8]}"
    for created, tokens in ((100.0, 50), (110.0, 50), (105.0, 0)):
        record_run(
            {
                "tenant": tenant,
                "total_tokens": tokens,
                "created_at": created,
                "model": "quota-test-model",
            }
        )
    retry_after = api._token_quota_retry_after(tenant, 50, 60.0, _now=120.0)
    assert retry_after == 50  # need 51 tokens to expire; second run at 110 expires then
    assert (
        sum(tokens for _created, tokens in api._tenant_token_usage(tenant, 60.0, _now=120.0)) == 100
    )


def test_rolling_periodic_request_quota_429_with_accurate_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import HTTPException

    import inference.api as api
    import inference.api.quota as quota

    class Req:
        def __init__(self):
            self.state = type("S", (), {"tenant": "acme"})()

    api._TENANT_REQUEST_WINDOWS.clear()
    monkeypatch.setattr(quota, "_tenant_quota_period_seconds", lambda: 60.0)
    monkeypatch.setattr(quota, "_tenant_request_quota", lambda _t: 1)
    monkeypatch.setattr(quota, "_tenant_token_quota", lambda _t: None)
    monkeypatch.setattr(quota, "_shared_store", lambda: None)

    request = Req()
    api._enforce_tenant_quota(request)  # type: ignore[arg-type]
    with pytest.raises(HTTPException) as ei:
        api._enforce_tenant_quota(request)  # type: ignore[arg-type]
    exc = ei.value
    assert exc.status_code == 429
    retry_after = int((exc.headers or {})["Retry-After"])
    assert 1 <= retry_after <= 60
    # rejected attempts don't inflate; once window elapsed, accepted
    # (simulate by backdating stored hit)
    api._TENANT_REQUEST_WINDOWS["acme"] = [__import__("time").time() - 61.0]
    api._enforce_tenant_quota(request)  # type: ignore[arg-type]


def test_shared_store_prunes_expired_hits_for_unseen_keys(tmp_path) -> None:
    from inference.shared_store import SharedStore

    store = SharedStore(str(tmp_path / "shared.sqlite3"))
    # A one-shot key leaves a row behind.
    assert store.hit("one-shot-key", 100.0, 60.0, 5)
    # Enough unrelated traffic triggers the periodic global prune.
    for index in range(300):
        store.hit(f"busy-{index}", 200.0 + index, 60.0, 5)
    rows = store._conn.execute("SELECT COUNT(*) FROM hits WHERE key='one-shot-key'").fetchone()[0]
    assert rows == 0
