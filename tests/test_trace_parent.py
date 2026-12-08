"""W3C trace context is validated and echoed by the inference gateway."""

from __future__ import annotations

from fastapi.testclient import TestClient

from inference.api import safe_traceparent
from inference.main import app
from inference.scheduler import StreamLease, scheduler

TRACEPARENT = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"


def test_safe_traceparent_accepts_canonical_and_canonicalizes_case() -> None:
    assert safe_traceparent(TRACEPARENT) == TRACEPARENT
    assert safe_traceparent(TRACEPARENT.upper().replace("-01", "-01")) == TRACEPARENT


def test_safe_traceparent_rejects_malformed_or_unsafe_values() -> None:
    invalid = [
        None,
        "",
        "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01-extra",
        "ff-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        "00-00000000000000000000000000000000-00f067aa0ba902b7-01",
        "00-4bf92f3577b34da6a3ce929d0e0e4736-0000000000000000-01",
        "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-zz",
        "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01\r\ninjected",
        "zz-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
    ]
    for value in invalid:
        assert safe_traceparent(value) is None


def test_chat_echoes_traceparent_on_success(monkeypatch) -> None:
    async def fake_chat(payload: dict, request_id: str | None = None) -> dict:
        return {"model": payload["model"], "choices": [], "usage": {}}

    monkeypatch.setattr(scheduler, "chat", fake_chat)
    response = TestClient(app).post(
        "/v1/chat/completions",
        headers={"traceparent": TRACEPARENT},
        json={"model": "qwen3:1.7b", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert response.status_code == 200
    assert response.headers["traceparent"] == TRACEPARENT


def test_chat_echoes_traceparent_on_error() -> None:
    response = TestClient(app).post(
        "/v1/chat/completions",
        headers={"traceparent": TRACEPARENT},
        json={"model": "not-a-model", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert response.status_code == 400
    assert response.headers["traceparent"] == TRACEPARENT


def test_chat_drops_unsafe_traceparent(monkeypatch) -> None:
    async def fake_chat(payload: dict, request_id: str | None = None) -> dict:
        return {"model": payload["model"], "choices": [], "usage": {}}

    monkeypatch.setattr(scheduler, "chat", fake_chat)
    response = TestClient(app).post(
        "/v1/chat/completions",
        headers={"traceparent": "00-abc-00f067aa0ba902b7-01"},
        json={"model": "qwen3:1.7b", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert response.status_code == 200
    assert "traceparent" not in response.headers


def test_embeddings_echo_traceparent(monkeypatch) -> None:
    async def fake_embeddings(
        model: str, inputs: list[str], *, request_id: str | None = None
    ) -> list[list[float]]:
        return [[0.1, 0.2] for _ in inputs]

    monkeypatch.setattr(scheduler, "embeddings", fake_embeddings)
    response = TestClient(app).post(
        "/v1/embeddings",
        headers={"traceparent": TRACEPARENT},
        json={"model": "qwen3:1.7b", "input": ["hello"]},
    )

    assert response.status_code == 200
    assert response.headers["traceparent"] == TRACEPARENT


def test_stream_echoes_traceparent(monkeypatch) -> None:
    lease = StreamLease(model="qwen3:1.7b", request_id="stream-request")

    async def fake_prepare(
        body: dict, *, request_id: str | None = None, tenant=None, actor=None
    ) -> StreamLease:
        return lease

    async def fake_stream(
        payload: dict, request_id: str | None = None, *, lease=None, tenant=None, actor=None
    ):
        async def _events():
            yield "[DONE]"

        return _events()

    monkeypatch.setattr(scheduler, "prepare_stream", fake_prepare)
    monkeypatch.setattr(scheduler, "stream", fake_stream)
    monkeypatch.setattr(scheduler, "release_stream", lambda _lease: None)
    response = TestClient(app).post(
        "/v1/chat/completions",
        headers={"traceparent": TRACEPARENT},
        json={
            "model": "qwen3:1.7b",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    )

    assert response.status_code == 200
    assert response.headers["traceparent"] == TRACEPARENT
