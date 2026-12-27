from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from fastapi.testclient import TestClient

from inference import task_jobs
from inference.api import chat as chat_api
from inference.api import system_stats as system_stats_api
from inference.config import settings
from inference.main import app
from inference.task_contracts import TaskJob


class _DummyRegistry:
    def __init__(self, provider_type: str = "llamacpp"):
        self._provider_type = provider_type

    def route(self, model: str):
        class R:
            provider = "p1"

        return R()

    def provider(self, name: str):
        outer = self

        class Cfg:
            type = outer._provider_type

        class P:
            config = Cfg()

        return P()


def test_chat_rejects_hosted_only_policy_for_local_provider(monkeypatch):
    monkeypatch.setattr(settings, "api_key", "test-key")
    monkeypatch.setattr(chat_api, "_auth", lambda *a, **k: asyncio.sleep(0))
    monkeypatch.setattr(chat_api.scheduler, "_registry", _DummyRegistry("llamacpp"))
    monkeypatch.setattr(chat_api.model_manager, "validate_chat", lambda model: None)

    async def _fake_prepare_stream(*args, **kwargs):
        raise AssertionError("prepare_stream must not be called when policy is violated")

    monkeypatch.setattr(chat_api.scheduler, "prepare_stream", _fake_prepare_stream)

    client = TestClient(app)
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "gemma3-4b",
            "messages": [{"role": "user", "content": "hi"}],
            "routing_policy": "hosted_only",
            "stream": False,
        },
        headers={"Authorization": "Bearer test-key"},
    )
    assert resp.status_code == 403
    body = resp.json()
    assert body["error"]["code"] == "POLICY_VIOLATION"
    assert "hosted_only" in body["error"]["message"]


def test_chat_allows_local_only_policy_for_local_provider(monkeypatch):
    monkeypatch.setattr(settings, "api_key", "test-key")
    monkeypatch.setattr(chat_api, "_auth", lambda *a, **k: asyncio.sleep(0))
    monkeypatch.setattr(chat_api.scheduler, "_registry", _DummyRegistry("llamacpp"))
    monkeypatch.setattr(chat_api.model_manager, "validate_chat", lambda model: None)

    captured = {}

    async def _fake_chat_frontier(payload, **kwargs):
        captured["payload"] = payload
        return {
            "id": "x",
            "object": "chat.completion",
            "created": 1,
            "model": payload["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

    monkeypatch.setattr(chat_api, "_chat_frontier", _fake_chat_frontier)

    client = TestClient(app)
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "gemma3-4b",
            "messages": [{"role": "user", "content": "hi"}],
            "routing_policy": "local_only",
            "stream": False,
        },
        headers={"Authorization": "Bearer test-key"},
    )
    assert resp.status_code == 200
    assert captured["payload"]["model"] == "gemma3-4b"


def test_system_stats_includes_service_metadata(monkeypatch):
    # Avoid real nvidia-smi / slots calls and keep test deterministic.
    monkeypatch.setattr(system_stats_api, "_gpu_stats", lambda: None)
    monkeypatch.setattr(system_stats_api, "_provider_context_slots", lambda: [])
    monkeypatch.setattr(
        system_stats_api,
        "_context_slots",
        lambda: {"available": False, "slots": [], "total_ctx": 0, "used_ctx": 0, "fill_pct": None},
    )

    payload = system_stats_api._collect_system_stats_uncached()
    assert payload["service"]["name"] == "jarvis-inference"
    assert isinstance(payload["service"]["version"], str)
    assert payload["service"]["uptime_seconds"] >= 0
    assert "pid" in payload["service"]
    assert "threads" in payload["process"]


def test_task_jobs_prunes_terminal_memory(monkeypatch):
    monkeypatch.setattr(task_jobs, "_MAX_MEMORY_TERMINAL_JOBS", 2)
    task_jobs._MEMORY.clear()
    task_jobs._INPUTS.clear()

    def _mk(job_id: str, status: str) -> TaskJob:
        return TaskJob(
            id=job_id,
            kind="chat",
            status=status,  # type: ignore[arg-type]
            model="m",
            provider=None,
            created_at=datetime.now(UTC),
        )

    task_jobs._save(_mk("j1", "succeeded"))
    task_jobs._save(_mk("j2", "failed"))
    task_jobs._save(_mk("j3", "cancelled"))
    assert "j1" not in task_jobs._MEMORY
    assert "j2" in task_jobs._MEMORY
    assert "j3" in task_jobs._MEMORY
