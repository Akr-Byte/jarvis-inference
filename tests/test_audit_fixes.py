def test_run_detail_and_stats_scoped_to_caller_tenant(monkeypatch) -> None:
    import uuid

    from fastapi.testclient import TestClient

    from inference.config import settings
    from inference.main import app
    from inference.runs import record_run

    tenant = f"scope-{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(settings, "tenant_api_keys_raw", f"{tenant}=tenant-key-scope")
    monkeypatch.setattr(settings, "api_key", "global-key")
    monkeypatch.setattr(settings, "allow_insecure_no_auth", False)
    monkeypatch.setattr(settings, "admin_api_key", "")
    record_run(
        {
            "run_id": f"{tenant}-mine",
            "request_id": f"{tenant}-mine",
            "tenant": tenant,
            "source": "scope-src",
            "model": "scope-model",
            "total_tokens": 10,
        }
    )
    record_run(
        {
            "run_id": f"{tenant}-other",
            "request_id": f"{tenant}-other",
            "tenant": "someone-else",
            "source": "scope-src",
            "model": "scope-model",
            "total_tokens": 10,
        }
    )
    client = TestClient(app)
    h = {"Authorization": "Bearer tenant-key-scope"}
    assert client.get(f"/runs/{tenant}-mine", headers=h).status_code == 200
    assert client.get(f"/runs/{tenant}-other", headers=h).status_code == 404
    stats = client.get("/stats", headers=h).json()
    assert stats["runs"] == 1
    assert stats["by_source"][0]["source"] == "scope-src"
