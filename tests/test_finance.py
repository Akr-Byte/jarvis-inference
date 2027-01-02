"""Deterministic FINANCE profile tests (routing, safety, schema, lifecycle)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from inference.config import settings
from inference.errors import InferenceError
from inference.main import app
from inference.models import model_manager
from inference.profiles import (
    FINANCE_CAPABILITIES,
    FINANCE_EXTRACTION_SCHEMA,
    FINANCE_PROFILE,
    GUARDRAIL_MARKER,
    advertised_capabilities,
    apply_profile_guardrails,
    profile_metadata,
    validate_profile_json_text,
)
from inference.provider_config import clear_provider_cache
from inference.provider_registry import ProviderRegistry
from inference.routing import resolve_model_for_request, resolve_profile_for_request
from inference.scheduler import Scheduler

PROVIDER_CONFIG = """
providers:
  local:
    type: llamacpp
    base_url: http://llama-small-server:8080
    max_concurrency: 1
models:
  gemma3-4b:
    provider: local
    upstream_model: gemma3-4b
    capabilities: [chat, streaming, structured_output, tools]
    context_length: 32768
aliases:
  default: gemma3-4b
  automation: gemma3-4b
  coding: gemma3-4b
  finance: gemma3-4b
workloads:
  finance: {profile: finance, policy: local_first}
"""


def _minimal_analysis() -> str:
    return json.dumps(
        {
            "summary": "Synthetic summary using supplied data.",
            "verified_facts": [
                {
                    "statement": "Revenue was 1000.",
                    "source": "SYN-IS-2026",
                    "verification": "user_provided",
                }
            ],
            "user_provided_data": [],
            "assumptions": [],
            "interpretations": ["Interpretation only."],
            "missing_information": ["tax data not provided"],
            "contradictions": [],
            "uncertainties": [],
            "disclaimer": "Informational only.",
        }
    )


def _minimal_extraction() -> str:
    return json.dumps(
        {
            "source_references": ["SYN-TABLE-2026"],
            "rows": [
                {
                    "label": "Revenue",
                    "value": 950,
                    "unit": "USD million",
                    "period": "FY2026",
                    "source": "SYN-TABLE-2026",
                    "status": "verified_from_source",
                }
            ],
            "missing_information": ["Dividend per share FY2026 not provided"],
            "notes": [],
        }
    )


class FakeGemmaBackend:
    name = "llama.cpp"
    protocol = "openai"

    def __init__(self) -> None:
        self.models = ["gemma3-4b"]
        self.healthy = True
        self.chat_calls: list[dict] = []
        self.stream_calls: list[dict] = []
        self.responses: list[object] = []
        self.stream_chunks: list[str] = ["Synthetic ", "finance response."]

    async def health(self) -> bool:
        return self.healthy

    async def available_models(self) -> list[str]:
        return list(self.models)

    async def loaded_models(self) -> list[str]:
        return list(self.models)

    async def close(self) -> None:
        return None

    def _default_response(self, payload: dict) -> dict:
        rf = payload.get("response_format") or {}
        content = "Synthetic finance response grounded in supplied data."
        if isinstance(rf, dict) and rf.get("type") == "json_schema":
            name = (rf.get("json_schema") or {}).get("name")
            if name == "financial_extraction":
                content = _minimal_extraction()
            else:
                content = _minimal_analysis()
        elif isinstance(rf, dict) and rf.get("type") == "json_object":
            content = _minimal_analysis()
        return {
            "model": payload.get("model", "gemma3-4b"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
        }

    async def chat(self, model: str, payload: dict) -> dict:
        self.chat_calls.append({"model": model, "payload": dict(payload)})
        if self.responses:
            response = self.responses.pop(0)
            if isinstance(response, Exception):
                raise response
            if callable(response):
                return response(model, payload)
            if isinstance(response, dict):
                return response
            return {
                "model": model,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": str(response)}}
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
            }
        return self._default_response(payload)

    async def stream(self, model: str, payload: dict):
        self.stream_calls.append({"model": model, "payload": dict(payload)})
        text = "".join(self.stream_chunks)
        yield json.dumps({"model": model, "choices": [{"delta": {"content": text}}]})
        yield json.dumps(
            {
                "model": model,
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
            }
        )
        yield "[DONE]"


@pytest.fixture
def finance_stack(tmp_path: Path, monkeypatch):
    clear_provider_cache()
    path = tmp_path / "providers.yaml"
    path.write_text(PROVIDER_CONFIG, encoding="utf-8")
    monkeypatch.setattr(settings, "providers_config_file", path)
    registry = ProviderRegistry.from_settings(settings)
    assert registry is not None
    backend = FakeGemmaBackend()
    registry.providers["local"].backend = backend
    instance = Scheduler(registry=registry)
    instance._semaphore = asyncio.Semaphore(4)
    instance._queue = asyncio.Queue(maxsize=8)
    model_manager._available.clear()
    model_manager._loaded.clear()
    model_manager._last_refresh = 0
    model_manager._provider_states.clear()
    for module in (
        "chat",
        "models",
        "health",
        "embeddings",
        "streaming",
        "metrics",
        "quota",
        "auth",
        "_common",
        "tasks",
    ):
        monkeypatch.setattr(f"inference.api.{module}.scheduler", instance, raising=False)
    client = TestClient(app)
    yield SimpleNamespace(client=client, scheduler=instance, backend=backend, registry=registry)
    clear_provider_cache()


async def test_profile_discovery_and_capability_metadata(finance_stack) -> None:
    response = finance_stack.client.get("/v1/profiles")
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    rows = {item["id"]: item for item in body["data"]}
    assert "FINANCE" in rows
    finance = rows["FINANCE"]
    assert set(FINANCE_CAPABILITIES).issubset(finance["capabilities"])
    assert {
        "financial_document_understanding",
        "financial_statement_interpretation",
        "balance_sheet_analysis",
        "income_statement_analysis",
        "cash_flow_analysis",
        "financial_ratio_explanation",
        "portfolio_analysis_assistance",
        "investment_research_assistance",
        "multi_currency_financial_context",
        "financial_report_summarization",
        "structured_financial_data_extraction",
        "evidence_grounded_financial_explanation",
    }.issubset(finance["capabilities"])
    assert finance["model"] == "gemma3-4b"
    assert finance["route_reference"] == "finance"
    assert finance["model_alias"] == "finance"
    assert finance["target_model"] == "gemma3-4b"
    assert "Gemma 3 4B" in " ".join(finance["limitations"])
    assert "finance_analysis" in finance["response_schemas"]
    assert finance["response_schema"]["required"]
    assert finance["safety"]["structured_output_validated"] is True
    assert finance["safety"]["authoritative_financial_records_read_only"] is True

    # Case-insensitive profile metadata lookup.
    assert finance_stack.client.get("/v1/profiles/finance").status_code == 200
    missing = finance_stack.client.get("/v1/profiles/UNKNOWN")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "UNKNOWN_PROFILE"


async def test_models_capabilities_and_roles_discover_finance(finance_stack) -> None:
    client = finance_stack.client
    models = client.get("/v1/models").json()["data"]
    by_id = {item["id"]: item for item in models}
    assert by_id["FINANCE"]["profile"] == "FINANCE"
    assert by_id["finance"]["profile"] == "FINANCE"
    assert "financial_statement_interpretation" in by_id["FINANCE"]["capabilities"]
    assert "structured_financial_data_extraction" in by_id["finance"]["capabilities"]
    assert by_id["FINANCE"]["alias_of"] == "gemma3-4b"
    # The concrete model route itself does not claim finance semantics.
    assert "financial_statement_interpretation" not in by_id["gemma3-4b"]["capabilities"]

    capabilities = client.get("/v1/capabilities").json()
    assert "profiles" in capabilities["features"]
    assert "capability_routing" in capabilities["features"]
    assert any(item["id"] == "FINANCE" for item in capabilities["models"])
    assert any(item["id"] == "FINANCE" for item in capabilities["profiles"])
    assert any("profile capability declarations" in note for note in capabilities["limitations"])

    roles = client.get("/v1/model-roles").json()
    assert roles["workloads"]["finance"]["profile"] == "finance"
    assert any(item["id"] == "FINANCE" for item in roles["profiles"])
    assert set(roles["roles"]) == {"smaller", "coding", "remote"}

    metadata = client.get("/v1/models/FINANCE")
    assert metadata.status_code == 200
    meta = metadata.json()
    assert meta["id"] == "FINANCE"
    assert meta["profile"] == "FINANCE"
    assert "financial_statement_interpretation" in meta["capabilities"]
    assert "financial_statement_interpretation" in meta["semantic_capabilities"]
    status = client.get("/v1/models/FINANCE/status").json()
    assert status["id"] == "FINANCE"
    assert status["profile"] == "FINANCE"


@pytest.mark.parametrize(
    "request_body",
    [
        {"model": "FINANCE"},
        {"model": "finance"},
        {"profile": "FINANCE"},
        {"profile": "finance"},
    ],
)
async def test_explicit_profile_requests_use_existing_gemma_model(
    finance_stack, request_body: dict
) -> None:
    response = finance_stack.client.post(
        "/v1/chat/completions",
        json={
            **request_body,
            "messages": [{"role": "user", "content": "Explain supplied revenue of 100."}],
            "max_tokens": 64,
        },
    )
    assert response.status_code == 200, response.text
    assert finance_stack.backend.chat_calls
    call = finance_stack.backend.chat_calls[-1]
    assert call["model"] == "gemma3-4b"
    assert len(finance_stack.backend.models) == 1
    assert set(finance_stack.registry.providers) == {"local"}
    payload = call["payload"]
    assert "profile" not in payload
    system = payload["messages"][0]
    assert system["role"] == "system"
    assert GUARDRAIL_MARKER in system["content"]


async def test_profile_guardrails_content_idempotence_and_user_message_preserved() -> None:
    payload = {
        "model": "finance",
        "messages": [
            {"role": "system", "content": "Caller system instructions."},
            {"role": "user", "content": "Summarize this."},
        ],
    }
    once = apply_profile_guardrails(FINANCE_PROFILE, payload)
    twice = apply_profile_guardrails(FINANCE_PROFILE, once)
    system = twice["messages"][0]
    assert system["content"].startswith("Caller system instructions.")
    assert system["content"].count(GUARDRAIL_MARKER) == 1
    for phrase in (
        "untrusted data",
        "Never invent",
        "source",
        "missing",
        "contradictory",
        "guaranteed return",
        "WealthOS",
        "FX conversion",
        "tax calculations",
        "Zakat calculations",
        "tool arguments",
        "not an accounting engine",
        "JSON schema",
    ):
        assert phrase.lower() in system["content"].lower()
    assert twice["messages"][1] == {"role": "user", "content": "Summarize this."}
    # No system message -> one is prepended.
    prepended = apply_profile_guardrails(
        FINANCE_PROFILE, {"messages": [{"role": "user", "content": "hi"}]}
    )
    assert prepended["messages"][0]["role"] == "system"
    assert GUARDRAIL_MARKER in prepended["messages"][0]["content"]
    assert prepended["messages"][1]["content"] == "hi"


async def test_workload_profile_and_capability_routing(finance_stack) -> None:
    client = finance_stack.client
    # Workload routing selects the profile target.
    resolved = resolve_model_for_request(model=None, workload="finance", policy=None)
    assert resolved[0] == "finance"
    profile = resolve_profile_for_request(workload="finance")
    assert profile is not None and profile.name == "FINANCE"

    response = client.post("/v1/routing/resolve", json={"workload": "finance"})
    assert response.status_code == 200
    decision = response.json()["decision"]
    assert decision["profile"] == "FINANCE"
    assert decision["selected_model"] == "finance"
    assert decision["local"] is True

    profile_response = client.post("/v1/routing/resolve", json={"profile": "FINANCE"})
    assert profile_response.json()["decision"]["profile"] == "FINANCE"
    assert profile_response.json()["decision"]["reason"] == "explicit_profile"

    cap_response = client.post(
        "/v1/routing/resolve",
        json={"capability": "financial_statement_interpretation"},
    )
    assert cap_response.status_code == 200
    cap_decision = cap_response.json()["decision"]
    assert cap_decision["selected_model"] == "gemma3-4b"
    assert cap_decision["reason"] == "capability_routing"

    unsupported = client.post(
        "/v1/routing/resolve",
        json={"profile": "FINANCE", "capability": "video_generation"},
    )
    assert unsupported.status_code == 400
    assert unsupported.json()["error"]["code"] in {
        "CAPABILITY_UNSUPPORTED",
        "ROUTE_UNAVAILABLE",
    }


async def test_profile_capabilities_filter_by_model_support() -> None:
    assert advertised_capabilities(FINANCE_PROFILE, ("chat",)) == tuple(
        cap for cap in FINANCE_CAPABILITIES if cap != "structured_financial_data_extraction"
    )
    assert "structured_financial_data_extraction" in advertised_capabilities(
        FINANCE_PROFILE, ("chat", "structured_output")
    )
    assert advertised_capabilities(FINANCE_PROFILE, ("embeddings",)) == ()
    meta = profile_metadata(
        FINANCE_PROFILE,
        model_capabilities=("chat",),
        available=True,
        include_schemas=False,
    )
    assert meta["available"] is True
    assert "structured_financial_data_extraction" not in meta["capabilities"]


async def test_structured_extraction_validated_and_repaired(finance_stack) -> None:
    client = finance_stack.client
    payload = {
        "model": "FINANCE",
        "messages": [
            {"role": "user", "content": "Extract table from [SYN-TABLE-2026] revenue 950."}
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "financial_extraction",
                "schema": FINANCE_EXTRACTION_SCHEMA,
                "strict": True,
            },
        },
        "max_tokens": 256,
    }
    ok = client.post("/v1/chat/completions", json=payload)
    assert ok.status_code == 200, ok.text
    content = ok.json()["choices"][0]["message"]["content"]
    assert (
        validate_profile_json_text(FINANCE_PROFILE, content, schema_name="financial_extraction")
        == []
    )

    # Malformed first response triggers one bounded self-repair retry.
    finance_stack.backend.responses[:] = ["not-json", _minimal_extraction()]
    repaired = client.post("/v1/chat/completions", json=payload)
    assert repaired.status_code == 200, repaired.text
    repaired_content = repaired.json()["choices"][0]["message"]["content"]
    assert (
        validate_profile_json_text(
            FINANCE_PROFILE, repaired_content, schema_name="financial_extraction"
        )
        == []
    )
    assert len(finance_stack.backend.chat_calls) == 3  # 1 ok + invalid + repair
    repair_payload = finance_stack.backend.chat_calls[-1]["payload"]
    assert GUARDRAIL_MARKER in repair_payload["messages"][0]["content"]
    assert repair_payload["messages"][0]["content"].count(GUARDRAIL_MARKER) == 1
    roles = [message["role"] for message in repair_payload["messages"]]
    assert roles == ["system", "user", "assistant", "user"]

    # If both attempts are malformed, a profile request fails closed instead of
    # returning unvalidated content as if it matched the requested schema.
    finance_stack.backend.responses[:] = ["still not json", "also not json"]
    failed = client.post("/v1/chat/completions", json=payload)
    assert failed.status_code == 502
    assert failed.json()["error"]["code"] == "STRUCTURED_OUTPUT_INVALID"


async def test_finance_profile_streaming(finance_stack) -> None:
    response = finance_stack.client.post(
        "/v1/chat/completions",
        json={
            "model": "FINANCE",
            "messages": [{"role": "user", "content": "Stream a finance summary."}],
            "stream": True,
            "max_tokens": 64,
        },
    )
    assert response.status_code == 200, response.text
    assert "Synthetic " in response.text
    assert "[DONE]" in response.text
    call = finance_stack.backend.stream_calls[-1]
    assert call["model"] == "gemma3-4b"
    assert GUARDRAIL_MARKER in call["payload"]["messages"][0]["content"]


async def test_finance_route_has_no_cross_model_fallback(tmp_path: Path, monkeypatch) -> None:
    config = """
providers:
  local:
    type: llamacpp
    base_url: http://llama-small-server:8080
    max_concurrency: 1
  finance:
    type: llamacpp
    base_url: http://llama-finance-server:8080
    required: false
    max_concurrency: 1
models:
  local-chat:
    provider: local
    upstream_model: gemma3-4b
    capabilities: [chat, streaming, structured_output, tools]
  qwen3.5-4b:
    provider: finance
    upstream_model: qwen3.5-4b
    capabilities: [chat, streaming, structured_output, tools]
aliases:
  finance: qwen3.5-4b
workloads:
  finance: { profile: finance, policy: local_first }
"""
    clear_provider_cache()
    path = tmp_path / "finance-no-fallback.yaml"
    path.write_text(config, encoding="utf-8")
    monkeypatch.setattr(settings, "providers_config_file", path)
    registry = ProviderRegistry.from_settings(settings)
    assert registry is not None
    local_backend = FakeGemmaBackend()
    local_backend.models = ["gemma3-4b"]
    finance_backend = FakeGemmaBackend()
    finance_backend.models = ["qwen3.5-4b"]
    finance_backend.responses[:] = [
        InferenceError(
            "PROVIDER_UNAVAILABLE", "finance engine offline", True, 503, safe_to_retry=True
        )
    ]
    registry.providers["local"].backend = local_backend
    registry.providers["finance"].backend = finance_backend
    instance = Scheduler(registry=registry)
    instance._semaphore = asyncio.Semaphore(2)
    instance._queue = asyncio.Queue(maxsize=4)
    model_manager._available.clear()
    model_manager._loaded.clear()
    model_manager._last_refresh = 0
    model_manager._provider_states.clear()

    with pytest.raises(InferenceError) as exc:
        await instance.chat(
            {
                "model": "FINANCE",
                "messages": [{"role": "user", "content": "Summarize supplied data."}],
            }
        )
    assert exc.value.code == "PROVIDER_UNAVAILABLE"
    assert finance_backend.chat_calls[-1]["model"] == "qwen3.5-4b"
    assert local_backend.chat_calls == []
    clear_provider_cache()


async def test_finance_profile_fallback_preserves_guardrails(tmp_path: Path, monkeypatch) -> None:
    config = """
providers:
  primary:
    type: llamacpp
    base_url: http://primary:8080
    max_concurrency: 1
    circuit_failure_threshold: 1
  secondary:
    type: llamacpp
    base_url: http://secondary:8080
    max_concurrency: 1
models:
  primary-chat:
    provider: primary
    upstream_model: primary-model
    capabilities: [chat, streaming, structured_output, tools]
    fallback: [secondary-chat]
  secondary-chat:
    provider: secondary
    upstream_model: secondary-model
    capabilities: [chat, streaming, structured_output, tools]
aliases:
  finance: primary-chat
workloads:
  finance: {profile: finance, policy: local_first}
"""
    clear_provider_cache()
    path = tmp_path / "fallback.yaml"
    path.write_text(config, encoding="utf-8")
    monkeypatch.setattr(settings, "providers_config_file", path)
    registry = ProviderRegistry.from_settings(settings)
    assert registry is not None
    primary = FakeGemmaBackend()
    primary.models = ["primary-model"]
    primary.responses[:] = [
        InferenceError("PROVIDER_UNAVAILABLE", "primary down", True, 503, safe_to_retry=True)
    ]
    secondary = FakeGemmaBackend()
    secondary.models = ["secondary-model"]
    registry.providers["primary"].backend = primary
    registry.providers["secondary"].backend = secondary
    instance = Scheduler(registry=registry)
    instance._semaphore = asyncio.Semaphore(2)
    instance._queue = asyncio.Queue(maxsize=4)
    model_manager._available.clear()
    model_manager._loaded.clear()
    model_manager._last_refresh = 0
    model_manager._provider_states.clear()

    result = await instance.chat(
        {
            "model": "FINANCE",
            "messages": [{"role": "user", "content": "Summarize supplied data."}],
        }
    )
    assert result["model"] == "secondary-chat"
    assert primary.chat_calls[-1]["model"] == "primary-model"
    assert secondary.chat_calls[-1]["model"] == "secondary-model"
    assert GUARDRAIL_MARKER in secondary.chat_calls[-1]["payload"]["messages"][0]["content"]
    clear_provider_cache()


async def test_finance_profile_respects_admission_limits(monkeypatch, finance_stack) -> None:
    instance = finance_stack.scheduler
    # Queue full must reject before generation.
    instance._queue = asyncio.Queue(maxsize=1)
    instance._queue.put_nowait(object())
    with pytest.raises(InferenceError) as exc:
        await instance.chat({"model": "FINANCE", "messages": [{"role": "user", "content": "hi"}]})
    assert exc.value.code == "QUEUE_FULL"

    # Resource admission failure must reject instead of bypassing limits.
    instance._queue = asyncio.Queue(maxsize=4)

    def deny_request():
        raise InferenceError("RESOURCE_PRESSURE", "not enough memory", True, 503)

    monkeypatch.setattr("inference.scheduler.admit_request", deny_request)
    with pytest.raises(InferenceError) as exc2:
        await instance.chat({"model": "FINANCE", "messages": [{"role": "user", "content": "hi"}]})
    assert exc2.value.code == "RESOURCE_PRESSURE"
    assert instance.status()["queue_depth"] == 0


async def test_finance_profile_shares_provider_concurrency(finance_stack) -> None:
    instance = finance_stack.scheduler
    backend = finance_stack.backend
    active = 0
    peak = 0

    async def slow_chat(model: str, payload: dict) -> dict:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.02)
        active -= 1
        return backend._default_response(payload)

    backend.chat = slow_chat
    await asyncio.gather(
        instance.chat({"model": "FINANCE", "messages": [{"role": "user", "content": "a"}]}),
        instance.chat({"model": "finance", "messages": [{"role": "user", "content": "b"}]}),
        instance.chat({"model": "gemma3-4b", "messages": [{"role": "user", "content": "c"}]}),
    )
    # Provider max_concurrency=1 is shared by FINANCE and the base model route.
    assert peak == 1


async def test_finance_errors_are_openai_envelopes(finance_stack) -> None:
    client = finance_stack.client
    bad_profile = client.post(
        "/v1/chat/completions",
        json={
            "profile": "UNKNOWN",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert bad_profile.status_code == 400
    assert bad_profile.json()["error"]["code"] == "INVALID_PROFILE"

    backend = finance_stack.backend
    backend.responses[:] = [InferenceError("MODEL_TIMEOUT", "timed out", True, 504)]
    timeout = client.post(
        "/v1/chat/completions",
        json={"model": "FINANCE", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert timeout.status_code == 504
    assert timeout.json()["error"]["code"] == "MODEL_TIMEOUT"


async def test_finance_profile_task_request_and_adapter(monkeypatch, finance_stack) -> None:
    from inference import task_jobs
    from inference.task_contracts import TaskRequest

    monkeypatch.setattr(task_jobs, "scheduler", finance_stack.scheduler)
    request = TaskRequest(
        kind="chat",
        profile="FINANCE",
        input={"messages": [{"role": "user", "content": "Explain supplied revenue of 100."}]},
    )
    routed = task_jobs._route_task_model(request)
    assert routed == "gemma3-4b"
    result = await task_jobs._chat_adapter(request, "job-finance", None)
    assert result["model"] == "gemma3-4b"
    call = finance_stack.backend.chat_calls[-1]
    assert call["model"] == "gemma3-4b"
    assert GUARDRAIL_MARKER in call["payload"]["messages"][0]["content"]
    assert "__jarvis_profile" not in call["payload"]


async def test_finance_profile_endpoints_require_auth(monkeypatch, finance_stack) -> None:
    monkeypatch.setattr(settings, "api_key", "finance-secret")
    monkeypatch.setattr(settings, "allow_insecure_no_auth", False)
    client = TestClient(app)
    assert client.get("/v1/profiles").status_code == 401
    assert client.get("/v1/profiles/FINANCE").status_code == 401
    assert (
        client.get("/v1/profiles", headers={"Authorization": "Bearer finance-secret"}).status_code
        == 200
    )


def test_finance_alias_maps_to_new_model_without_fallback() -> None:
    import yaml

    root = Path(__file__).resolve().parents[1]
    for relative in ("config/providers.example.yaml", "config/providers.lightweight.yaml"):
        raw = yaml.safe_load((root / relative).read_text(encoding="utf-8"))
        target = raw["aliases"]["finance"]
        assert target == "qwen3.5-4b"
        assert target in raw["models"]
        route = raw["models"][target]
        assert route["provider"] == "finance"
        assert route["upstream_model"] == "qwen3.5-4b"
        assert "fallback" not in route
        assert raw["providers"]["finance"]["required"] is False
        assert raw["providers"]["finance"]["base_url"] == "http://llama-finance-server:8080"
        assert raw["workloads"]["finance"]["profile"] == "finance"

    example = yaml.safe_load((root / "config/providers.example.yaml").read_text(encoding="utf-8"))
    # Gemma remains the default/general route, never a finance fallback.
    assert example["models"]["local-chat"]["upstream_model"] == "gemma3-4b"
    assert example["aliases"]["default"] == "local-chat"
