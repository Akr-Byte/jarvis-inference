from __future__ import annotations

from types import SimpleNamespace

import pytest

from inference import task_jobs
from inference.task_contracts import TaskRequest


class FakeRoute:
    def __init__(self, model_id: str, provider: str, capabilities: tuple[str, ...]):
        self.id = model_id
        self.provider = provider
        self.capabilities = capabilities

    def supports(self, capability: str) -> bool:
        return capability in self.capabilities


class FakeRegistry:
    def __init__(self):
        self.routes = {
            "local-chat": FakeRoute("local-chat", "local", ("chat", "vision")),
            "hosted-chat": FakeRoute("hosted-chat", "remote", ("chat", "vision")),
        }
        self.providers = {
            "local": SimpleNamespace(config=SimpleNamespace(type="llamacpp")),
            "remote": SimpleNamespace(config=SimpleNamespace(type="openai_compatible")),
        }

    def provider(self, name: str):
        return self.providers.get(name)

    def route(self, name: str):
        return self.routes.get(name)


def test_local_only_policy_never_selects_hosted(monkeypatch):
    monkeypatch.setattr(task_jobs.scheduler, "_registry", FakeRegistry(), raising=False)
    request = TaskRequest(
        kind="chat",
        input={"messages": [{"role": "user", "content": "hello"}]},
        constraints={"policy": "local_only"},
    )
    assert task_jobs._route_task_model(request) == "local-chat"


def test_hosted_only_policy_never_selects_local(monkeypatch):
    monkeypatch.setattr(task_jobs.scheduler, "_registry", FakeRegistry(), raising=False)
    request = TaskRequest(
        kind="chat",
        input={"messages": [{"role": "user", "content": "hello"}]},
        constraints={"policy": "hosted_only"},
    )
    assert task_jobs._route_task_model(request) == "hosted-chat"


def test_explicit_model_must_satisfy_privacy_policy(monkeypatch):
    monkeypatch.setattr(task_jobs.scheduler, "_registry", FakeRegistry(), raising=False)
    request = TaskRequest(
        kind="chat",
        model="hosted-chat",
        input={"messages": []},
        constraints={"policy": "local_only"},
    )
    with pytest.raises(Exception, match="No chat route satisfies"):
        task_jobs._route_task_model(request)


def test_batch_reference_resolution_is_recursive():
    result = {"draft": {"text": "hello"}}
    value = {"prompt": {"$ref": "draft"}, "parts": [{"$ref": "draft"}]}
    assert task_jobs._resolve_refs(value, result) == {
        "prompt": {"text": "hello"},
        "parts": [{"text": "hello"}],
    }


def test_batch_reference_rejects_unknown_ids():
    with pytest.raises(Exception, match="Unknown batch reference"):
        task_jobs._resolve_refs({"$ref": "missing"}, {})



def test_shared_store_claim_is_atomic_and_single_use(tmp_path):
    from inference.shared_store import SharedStore

    store = SharedStore(str(tmp_path / "task-claims.sqlite"))
    try:
        store.kv_set("inference_task:job-1", {"status": "queued", "metadata": {}})
        claimed = store.claim_task("job-1", 1234)
        assert claimed is not None
        assert claimed["status"] == "routing"
        assert claimed["metadata"]["worker_pid"] == "1234"
        assert store.claim_task("job-1", 5678) is None
    finally:
        store.close()


def test_shared_store_tenant_budget_reservation_and_settlement(tmp_path):
    from inference.shared_store import SharedStore

    store = SharedStore(str(tmp_path / "task-budget.sqlite"))
    try:
        assert store.reserve_budget("tenant-a", "job-a", 6.0, 10.0)
        assert not store.reserve_budget("tenant-a", "job-b", 5.0, 10.0)
        store.settle_budget("job-a", 4.5)
        state = store.kv_get("budget:tenant-a")
        assert state["reserved"] == 0
        assert state["spent"] == 4.5
        assert store.reserve_budget("tenant-a", "job-b", 5.0, 10.0)
    finally:
        store.close()
