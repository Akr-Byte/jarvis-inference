from fastapi.testclient import TestClient

from inference.config import settings
from inference.main import app


def test_ready_returns_backend_state(monkeypatch) -> None:
    async def healthy() -> bool:
        return True

    monkeypatch.setattr("inference.api.scheduler.readiness", healthy)
    response = TestClient(app).get("/ready")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"


def test_ready_reports_not_ready(monkeypatch) -> None:
    async def unhealthy() -> bool:
        return False

    monkeypatch.setattr("inference.api.scheduler.readiness", unhealthy)
    response = TestClient(app).get("/ready")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"


def test_metrics_endpoint() -> None:
    response = TestClient(app).get("/metrics")

    assert response.status_code == 200
    assert "inference_requests_total" in response.text


def test_inference_status() -> None:
    response = TestClient(app).get("/v1/inference/status")

    assert response.status_code == 200
    assert "runtime" in response.json()
    assert "resources" in response.json()


def test_management_endpoints_require_existing_auth(monkeypatch) -> None:
    from inference.config import settings

    monkeypatch.setattr(settings, "api_key", "management-secret")
    monkeypatch.setattr(settings, "allow_insecure_no_auth", False)
    client = TestClient(app)

    assert client.get("/v1/runtime/status").status_code == 401
    assert (
        client.get(
            "/v1/runtime/status", headers={"Authorization": "Bearer management-secret"}
        ).status_code
        == 200
    )
    assert (
        client.get(
            "/v1/runtime/capabilities", headers={"Authorization": "Bearer management-secret"}
        ).status_code
        == 200
    )
    assert client.get("/v1/model-registry").status_code == 401
    assert (
        client.get(
            "/v1/model-registry", headers={"Authorization": "Bearer management-secret"}
        ).status_code
        == 200
    )


def test_request_id_is_preserved(monkeypatch) -> None:
    captured: dict = {}

    async def fake_chat(payload, request_id=None):
        captured["request_id"] = request_id
        return {"model": payload["model"], "choices": [], "usage": {}}

    monkeypatch.setattr("inference.api.scheduler.chat", fake_chat)
    response = TestClient(app).post(
        "/v1/chat/completions",
        headers={"X-Request-ID": "test-request-123"},
        json={"model": "qwen3:1.7b", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "test-request-123"
    assert response.json()["id"] == "test-request-123"
    assert captured["request_id"] == "test-request-123"


def test_default_model_is_used(monkeypatch) -> None:
    async def fake_chat(payload, request_id=None):
        assert payload["model"]
        assert request_id
        return {"choices": [], "usage": {}}

    monkeypatch.setattr("inference.api.scheduler.chat", fake_chat)
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}]},
    )

    assert response.status_code == 200


def test_invalid_request_is_rejected() -> None:
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={"model": "qwen3:1.7b", "messages": []},
    )

    assert response.status_code == 422


def test_backend_error_is_returned_as_openai_error(monkeypatch) -> None:
    from inference.errors import InferenceError

    async def fail(payload, request_id=None):
        raise InferenceError("BACKEND_ERROR", "backend unavailable", True, 503)

    monkeypatch.setattr("inference.api.scheduler.chat", fail)
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={"model": "qwen3:1.7b", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "BACKEND_ERROR"


def test_models_endpoint_contains_concrete_ids() -> None:
    response = TestClient(app).get("/v1/models")

    assert response.status_code == 200
    ids = [item["id"] for item in response.json()["data"]]
    assert ids
    assert settings.default_model in ids


def test_ready_is_cached_briefly(monkeypatch) -> None:
    from inference.api import health

    calls = {"count": 0}

    async def readiness() -> dict:
        calls["count"] += 1
        return {"ready": True, "missing_models": []}

    monkeypatch.setattr("inference.api.scheduler.readiness", readiness)
    monkeypatch.setattr(health.settings, "ready_cache_seconds", 60.0)
    client = TestClient(app)
    assert client.get("/ready").status_code == 200
    assert client.get("/ready").status_code == 200
    assert calls["count"] == 1
