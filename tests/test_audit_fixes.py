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


def test_sd_status_and_passthrough_record_image_run(monkeypatch) -> None:
    import uuid

    from fastapi.testclient import TestClient

    import inference.api.images as images_mod
    from inference.config import settings
    from inference.main import app
    from inference.runs import list_runs

    async def fake_get(path: str) -> dict:
        if path.endswith("/options"):
            return {"samples_format": "png", "sd_model_checkpoint": "sdxl_turbo-q4_0"}
        return {
            "progress": 0.5,
            "eta_relative": 12.0,
            "current_image": "should-not-be-forwarded",
            "state": {
                "job": "txt2img",
                "job_count": 1,
                "sampling_step": 2,
                "sampling_steps": 4,
                "interrupted": False,
            },
        }

    async def fake_post(payload: dict):
        return 200, {"images": ["AAAA"], "info": "{}"}

    monkeypatch.setattr(images_mod, "_sd_get_json", fake_get)
    monkeypatch.setattr(images_mod, "_sd_post_txt2img", fake_post)
    monkeypatch.setattr(settings, "api_key", "global-key")
    monkeypatch.setattr(settings, "allow_insecure_no_auth", False)
    monkeypatch.setattr(settings, "admin_api_key", "")
    monkeypatch.setattr(settings, "tenant_api_keys_raw", "")

    client = TestClient(app)
    h = {"Authorization": "Bearer global-key"}
    st = client.get("/v1/inference/sd-status", headers=h)
    assert st.status_code == 200
    body = st.json()
    assert body["available"] is True
    assert body["generating"] is True
    assert body["progress"] == 0.5
    assert body["model"] == "sdxl_turbo-q4_0"
    assert "should-not-be-forwarded" not in str(body)

    marker = f"sdprobe-{uuid.uuid4().hex[:8]}"
    resp = client.post(
        "/sdapi/v1/txt2img",
        headers=h,
        json={"prompt": marker, "width": 1024, "height": 576, "steps": 4},
    )
    assert resp.status_code == 200
    assert resp.json()["images"] == ["AAAA"]
    imgs = [
        r
        for r in list_runs(limit=50, kind="images")
        if (r.get("timing") or {}).get("width") == 1024
    ]
    assert imgs and imgs[0]["status"] == "succeeded"


def test_sd_headers_present_allowlisted_origin_and_host(monkeypatch) -> None:
    import inference.api.images as images_mod
    from inference.config import settings

    monkeypatch.setattr(settings, "sd_cors_origin", "http://host.docker.internal:8095")
    monkeypatch.setattr(settings, "sd_server_api_key", "secret-key")
    headers = images_mod._sd_headers()
    assert headers["Origin"] == "http://host.docker.internal:8095"
    assert headers["Host"] == "host.docker.internal:8095"
    assert headers["Authorization"] == "Bearer secret-key"
