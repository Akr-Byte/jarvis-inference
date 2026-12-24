from __future__ import annotations

from types import SimpleNamespace

import pytest

from inference import billing, task_jobs
from inference.task_contracts import TaskJob, TaskRequest


def _remote_registry():
    route = SimpleNamespace(
        id="remote-chat",
        provider="remote",
        input_cost_per_million_tokens=2.0,
        output_cost_per_million_tokens=4.0,
    )
    runtime = SimpleNamespace(config=SimpleNamespace(type="openai_compatible"))
    return SimpleNamespace(route=lambda _model: route, provider=lambda _name: runtime)


def test_chat_cost_estimate_uses_model_pricing(monkeypatch):
    monkeypatch.setattr(task_jobs.scheduler, "_registry", _remote_registry(), raising=False)
    request = TaskRequest(
        kind="chat", model="remote-chat", input={"messages": [{"role": "user", "content": "hello"}]}
    )
    cost = billing.estimate_cost(
        request, "remote-chat", {"usage": {"prompt_tokens": 10, "completion_tokens": 20}}
    )
    assert cost == pytest.approx(0.0001)


def test_max_cost_requires_configured_price(monkeypatch):
    monkeypatch.setattr(task_jobs.scheduler, "_registry", _remote_registry(), raising=False)
    request = TaskRequest(
        kind="chat", model="remote-chat", input={}, constraints={"max_cost_usd": 0.00001}
    )
    with pytest.raises(Exception, match="Estimated task cost exceeds"):
        billing.reserve(None, "cost-job", request, "remote-chat")


def test_tenant_budget_reserves_and_settles(monkeypatch):
    monkeypatch.setattr(task_jobs.scheduler, "_registry", _remote_registry(), raising=False)
    monkeypatch.setenv("INFERENCE_TENANT_BUDGET_USD", "tenant-cost=0.01")
    monkeypatch.setattr("inference.shared_store.get_shared_store", lambda: None)
    billing._MEMORY_BUDGETS.clear()
    billing._MEMORY_RESERVATIONS.clear()
    request = TaskRequest(kind="chat", model="remote-chat", input={"messages": []})
    estimate = billing.reserve("tenant-cost", "cost-job", request, "remote-chat")
    assert estimate is not None
    billing.settle("tenant-cost", "cost-job", estimate)
    status = billing.budget_status("tenant-cost")
    assert status is not None
    assert status["spent_usd"] == pytest.approx(estimate)
    assert status["reserved_usd"] == 0


@pytest.mark.asyncio
async def test_batch_adapter_executes_dependencies_and_references(monkeypatch):
    async def fake_adapter(request, job_id, tenant):
        return {"echo": request.input}

    async def no_resource_wait(self, request, provider):
        return None

    monkeypatch.setattr(task_jobs, "_route_task_model", lambda request: "local-chat")
    monkeypatch.setattr(
        task_jobs.task_manager, "_admit_resources", no_resource_wait.__get__(task_jobs.task_manager)
    )
    monkeypatch.setitem(task_jobs._ADAPTERS, "chat", fake_adapter)
    request = TaskRequest(
        kind="batch",
        input={
            "steps": [
                {"id": "first", "kind": "chat", "input": {"text": "hello"}},
                {
                    "id": "second",
                    "kind": "chat",
                    "depends_on": ["first"],
                    "input": {"previous": {"$ref": "first"}},
                },
            ]
        },
    )
    result = await task_jobs._batch_adapter(request, "batch-job", None)
    assert result["step_count"] == 2
    assert result["steps"]["second"]["echo"]["previous"]["echo"]["text"] == "hello"


@pytest.mark.asyncio
async def test_callback_rejects_non_https_without_network():
    job = TaskJob(kind="chat")
    await task_jobs._notify_callback("http://127.0.0.1/hook", job)


@pytest.mark.asyncio
async def test_kling_and_runway_missing_keys_are_reported():
    from inference.backends.kling import KlingVideoBackend
    from inference.backends.runway import RunwayVideoBackend

    kling = KlingVideoBackend("https://example.invalid", None)
    runway = RunwayVideoBackend("https://example.invalid", None)
    try:
        assert not await kling.health()
        assert not await runway.health()
        with pytest.raises(Exception, match="API key is not configured"):
            kling._headers()
        with pytest.raises(Exception, match="API key is not configured"):
            runway._headers()
    finally:
        await kling.close()
        await runway.close()
