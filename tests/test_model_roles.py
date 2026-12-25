from __future__ import annotations

from fastapi.testclient import TestClient

from inference.config import settings
from inference.main import app
from inference.routing import resolve_model_for_request


def test_legacy_default_model_role_resolution_preserved(monkeypatch):
    monkeypatch.setattr(settings, "default_model", "gemma3-4b")
    monkeypatch.setattr(settings, "providers_config_file", None)
    # no explicit role/model -> legacy default
    model, policy, role, workload = resolve_model_for_request(
        model=None, role=None, workload=None, policy=None
    )
    assert model is None
    assert policy == "local_first"
    assert role is None
    roles = settings.model_roles
    assert roles["smaller"] == "gemma3-4b"
    assert roles["coding"] == "gemma3-4b"
    assert roles["remote"] is None


def test_scheduled_workload_defaults_to_smaller_local_only(monkeypatch):
    monkeypatch.setattr(settings, "default_model", "gemma3-4b")
    monkeypatch.setattr(settings, "providers_config_file", None)
    model, policy, role, workload = resolve_model_for_request(
        model=None, role=None, workload="scheduled_automation", policy=None
    )
    assert model == "gemma3-4b"
    assert policy == "local_only"
    assert role == "smaller"
    assert workload == "scheduled_automation"


def test_explicit_role_remote_unconfigured_errors(monkeypatch):
    monkeypatch.setattr(settings, "default_model", "gemma3-4b")
    monkeypatch.setattr(settings, "providers_config_file", None)
    import pytest

    from inference.errors import InferenceError

    with pytest.raises(InferenceError) as exc:
        resolve_model_for_request(model=None, role="remote", workload=None, policy=None)
    assert exc.value.code == "ROLE_UNCONFIGURED"


def test_model_roles_endpoint_exposes_three_categories(monkeypatch):
    monkeypatch.setattr(settings, "api_key", "test-key")
    monkeypatch.setattr(settings, "admin_api_key", None)
    monkeypatch.setattr(settings, "providers_config_file", None)
    client = TestClient(app)
    r = client.get("/v1/model-roles", headers={"Authorization": "Bearer test-key"})
    assert r.status_code == 200
    body = r.json()
    assert set(body["roles"].keys()) == {"smaller", "coding", "remote"}
    assert body["workloads"]["scheduled_automation"]["policy"] == "local_only"
    assert "free_first" in body["policies"]


def test_routing_resolve_endpoint(monkeypatch):
    monkeypatch.setattr(settings, "api_key", "test-key")
    monkeypatch.setattr(settings, "admin_api_key", None)
    monkeypatch.setattr(settings, "providers_config_file", None)
    monkeypatch.setattr(settings, "default_model", "gemma3-4b")
    client = TestClient(app)
    r = client.post(
        "/v1/routing/resolve",
        headers={"Authorization": "Bearer test-key"},
        json={"workload": "scheduled_automation"},
    )
    assert r.status_code == 200
    decision = r.json()["decision"]
    assert decision["selected_model"] == "gemma3-4b"
    assert decision["policy"] == "local_only"
    assert decision["local"] is True


def test_provider_config_accepts_new_hosted_types_and_roles(tmp_path):
    from inference.provider_config import load_provider_document

    p = tmp_path / "providers.yaml"
    p.write_text(
        """
providers:
  local:
    type: llamacpp
    base_url: http://llama-small-server:8080
  groq:
    type: groq
    base_url: https://api.groq.com/openai/v1
    api_key_env: GROQ_API_KEY
    required: false
models:
  local-chat:
    provider: local
    upstream_model: gemma3-4b
    capabilities: [chat, streaming]
  groq-chat:
    provider: groq
    upstream_model: llama-3.1-8b-instant
    capabilities: [chat, streaming, tools]
model_roles:
  smaller: local-chat
  coding: local-chat
  remote: groq-chat
workloads:
  scheduled_automation: {role: smaller, policy: local_only}
""",
        encoding="utf-8",
    )
    doc = load_provider_document(p)
    assert doc is not None
    assert doc.providers["groq"].type == "openai_compatible"
    assert doc.providers["groq"].kind == "groq"
    assert doc.model_roles["smaller"] == "local-chat"
    assert doc.workloads["scheduled_automation"]["policy"] == "local_only"


def test_normal_coding_workload_defaults_to_coding_local_first(monkeypatch):
    monkeypatch.setattr(settings, "default_model", "gemma3-4b")
    monkeypatch.setattr(settings, "providers_config_file", None)
    model, policy, role, workload = resolve_model_for_request(
        model=None, role=None, workload="normal_coding", policy=None
    )
    assert role == "coding"
    assert policy == "local_first"
    # with no configured coding alias/role, falls back to default (local) model
    assert model == "gemma3-4b"
