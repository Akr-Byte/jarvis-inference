import json

from fastapi.testclient import TestClient

from inference.config import settings
from inference.errors import InferenceError
from inference.main import app
from inference.scheduler import StreamLease, scheduler


def test_openapi_reports_package_version() -> None:
    from importlib.metadata import version

    response = TestClient(app).get("/openapi.json")
    assert response.status_code == 200
    # The gateway must report the installed package version, never a
    # hardcoded constant that drifts from pyproject.toml (GW-9).
    assert response.json()["info"]["version"] == version("jarvis-inference")


def test_health() -> None:
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_unknown_model() -> None:
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={"model": "not-a-model", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "UNKNOWN_MODEL"


def test_models() -> None:
    response = TestClient(app).get("/v1/models")
    assert response.status_code == 200
    ids = [item["id"] for item in response.json()["data"]]
    assert ids
    assert all(item["object"] == "model" for item in response.json()["data"])
    assert settings.default_model in ids
    # Model entries advertise availability from live model state.
    assert all(isinstance(item.get("available"), bool) for item in response.json()["data"])


def test_success_preserves_request_id(monkeypatch) -> None:
    captured: dict = {}

    async def fake_chat(payload: dict, request_id: str | None = None) -> dict:
        captured["request_id"] = request_id
        return {
            "model": payload["model"],
            "choices": [],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }

    monkeypatch.setattr(scheduler, "chat", fake_chat)
    response = TestClient(app).post(
        "/v1/chat/completions",
        headers={"X-Request-ID": "req-test-123"},
        json={"model": "qwen3:1.7b", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "req-test-123"
    assert response.json()["id"] == "req-test-123"
    assert captured["request_id"] == "req-test-123"


def test_chat_echoes_safe_correlation_id(monkeypatch) -> None:
    """Trace context from the caller survives a chat completion."""

    async def fake_chat(payload: dict, request_id: str | None = None) -> dict:
        return {"model": payload["model"], "choices": [], "usage": {}}

    monkeypatch.setattr(scheduler, "chat", fake_chat)
    response = TestClient(app).post(
        "/v1/chat/completions",
        headers={"X-Request-ID": "req-trace-1", "X-Correlation-ID": "task-42"},
        json={"model": "qwen3:1.7b", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "req-trace-1"
    assert response.headers["X-Correlation-ID"] == "task-42"


def test_chat_strips_only_empty_think_wrappers(monkeypatch) -> None:
    async def fake_chat(payload: dict, request_id: str | None = None) -> dict:
        content = payload["messages"][0]["content"]
        return {
            "model": payload["model"],
            "choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": {},
        }

    monkeypatch.setattr(scheduler, "chat", fake_chat)
    client = TestClient(app)
    request = {
        "model": "qwen3:1.7b",
        "messages": [{"role": "user", "content": "<think>\n\n</think>\n\nEMPTY-WRAPPER-OK"}],
    }
    response = client.post("/v1/chat/completions", json=request)
    assert response.json()["choices"][0]["message"]["content"] == "EMPTY-WRAPPER-OK"

    request["messages"][0]["content"] = "<think>real thoughts</think>\n\nKEEP-REASONING"
    response = client.post("/v1/chat/completions", json=request)
    assert (
        response.json()["choices"][0]["message"]["content"]
        == "<think>real thoughts</think>\n\nKEEP-REASONING"
    )


def test_chat_error_echoes_correlation_id() -> None:
    response = TestClient(app).post(
        "/v1/chat/completions",
        headers={"X-Correlation-ID": "task-error-7"},
        json={"model": "not-a-model", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert response.status_code == 400
    assert response.headers["X-Correlation-ID"] == "task-error-7"
    assert response.json()["error"]["correlation_id"] == "task-error-7"


def test_chat_drops_unsafe_correlation_id(monkeypatch) -> None:
    async def fake_chat(payload: dict, request_id: str | None = None) -> dict:
        return {"model": payload["model"], "choices": [], "usage": {}}

    monkeypatch.setattr(scheduler, "chat", fake_chat)
    response = TestClient(app).post(
        "/v1/chat/completions",
        headers={"X-Correlation-ID": "bad id\nwith control chars" + "x" * 200},
        json={"model": "qwen3:1.7b", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert response.status_code == 200
    assert "X-Correlation-ID" not in response.headers


def test_chat_echoes_sanitized_attribution(monkeypatch) -> None:
    """Tenant/actor attribution survives a chat round-trip, without control chars."""

    async def fake_chat(payload: dict, request_id: str | None = None) -> dict:
        return {"model": payload["model"], "choices": [], "usage": {}}

    monkeypatch.setattr(scheduler, "chat", fake_chat)
    response = TestClient(app).post(
        "/v1/chat/completions",
        headers={
            "X-Jarvis-Tenant-ID": "tenant-acme",
            "X-Jarvis-Actor-ID": "user-alice",
        },
        json={"model": "qwen3:1.7b", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert response.status_code == 200
    assert response.headers["X-Jarvis-Tenant-ID"] == "tenant-acme"
    assert response.headers["X-Jarvis-Actor-ID"] == "user-alice"


def test_attribution_strips_control_characters(monkeypatch) -> None:
    async def fake_chat(payload: dict, request_id: str | None = None) -> dict:
        return {"model": payload["model"], "choices": [], "usage": {}}

    monkeypatch.setattr(scheduler, "chat", fake_chat)
    response = TestClient(app).post(
        "/v1/chat/completions",
        headers={"X-Jarvis-Tenant-ID": "acme\r\ninjected: header"},
        json={"model": "qwen3:1.7b", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert response.status_code == 200
    assert response.headers["X-Jarvis-Tenant-ID"] == "acmeinjected: header"
    assert "injected" not in response.headers.get("X-Jarvis-Actor-ID", "")


def test_chat_error_echoes_attribution() -> None:
    response = TestClient(app).post(
        "/v1/chat/completions",
        headers={"X-Jarvis-Tenant-ID": "tenant-acme", "X-Jarvis-Actor-ID": "user-alice"},
        json={"model": "not-a-model", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert response.status_code == 400
    assert response.headers["X-Jarvis-Tenant-ID"] == "tenant-acme"
    assert response.headers["X-Jarvis-Actor-ID"] == "user-alice"


def test_capabilities_advertise_protocol_and_models() -> None:
    response = TestClient(app).get("/v1/capabilities")
    assert response.status_code == 200
    body = response.json()
    assert body["protocol"]["current"] == 1
    assert "chat" in body["features"]
    assert {
        "id": "nomic-embed-text",
        "capabilities": ["embeddings"],
    } in body["models"]
    assert body["limits"]["queue_timeout_seconds"] > 0


def test_metrics_requires_auth_when_configured(monkeypatch) -> None:
    monkeypatch.setattr("inference.api.settings.api_key", "secret")
    response = TestClient(app).get("/metrics")
    assert response.status_code == 401


def test_readiness_shape(monkeypatch) -> None:
    async def fake_readiness() -> dict:
        return {"ready": True, "missing_models": []}

    monkeypatch.setattr(scheduler, "readiness", fake_readiness)
    response = TestClient(app).get("/ready")
    assert response.status_code == 200
    assert response.json()["status"] == "ready"


def test_readiness_returns_503_when_backend_not_ready(monkeypatch) -> None:
    async def fake_readiness() -> dict:
        return {"ready": False, "reason": "backend_unhealthy"}

    monkeypatch.setattr(scheduler, "readiness", fake_readiness)
    response = TestClient(app).get("/ready")
    assert response.status_code == 503
    assert response.json()["reason"] == "backend_unhealthy"


def test_embeddings(monkeypatch) -> None:
    captured: dict = {}

    async def fake_embeddings(
        model: str, inputs: list[str], request_id: str | None = None
    ) -> list[list[float]]:
        captured["request_id"] = request_id
        assert model == "nomic-embed-text"
        assert inputs == ["hello", "world"]
        return [[0.1, 0.2], [0.3, 0.4]]

    monkeypatch.setattr(scheduler, "embeddings", fake_embeddings)
    response = TestClient(app).post(
        "/v1/embeddings",
        headers={"X-Request-ID": "embed-test-123"},
        json={"model": "nomic-embed-text", "input": ["hello", "world"]},
    )

    assert response.status_code == 200
    assert response.json()["data"][1]["embedding"] == [0.3, 0.4]
    assert captured["request_id"] == "embed-test-123"


def test_embedding_model_is_rejected_for_chat() -> None:
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "model": "nomic-embed-text",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "UNKNOWN_MODEL"


def test_invalid_stream_model_is_rejected_before_streaming() -> None:
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "model": "not-a-model",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "UNKNOWN_MODEL"


def test_embeddings_support_base64_encoding(monkeypatch) -> None:
    async def fake_embeddings(
        model: str, inputs: list[str], request_id: str | None = None
    ) -> list[list[float]]:
        return [[1.0, -2.5]]

    monkeypatch.setattr(scheduler, "embeddings", fake_embeddings)
    response = TestClient(app).post(
        "/v1/embeddings",
        json={
            "model": "nomic-embed-text",
            "input": "hello",
            "encoding_format": "base64",
        },
    )

    assert response.status_code == 200
    assert response.json()["data"][0]["embedding"] == "AACAPwAAIMA="


def test_queue_timeout_returns_retry_after(monkeypatch) -> None:
    async def timed_out_chat(payload: dict, request_id: str | None = None) -> dict:
        raise InferenceError("QUEUE_TIMEOUT", "queue wait expired", True, 429)

    monkeypatch.setattr(scheduler, "chat", timed_out_chat)
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={"model": "qwen3:1.7b", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert response.status_code == 429
    assert response.headers["Retry-After"] == "5"
    assert response.json()["error"]["code"] == "QUEUE_TIMEOUT"


def test_stream_queue_timeout_returns_retry_after(monkeypatch) -> None:
    async def timed_out_stream(
        payload: dict, request_id: str | None = None, *, tenant=None, actor=None
    ):
        raise InferenceError("QUEUE_TIMEOUT", "queue wait expired", True, 429)

    monkeypatch.setattr(scheduler, "prepare_stream", timed_out_stream)
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "model": "qwen3:1.7b",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    )

    assert response.status_code == 429
    assert response.headers["Retry-After"] == "5"
    assert response.json()["error"]["code"] == "QUEUE_TIMEOUT"


def test_stream_backend_error_is_emitted_as_sse_event(monkeypatch) -> None:
    lease = StreamLease(model="qwen3:1.7b", request_id="stream-request")

    async def prepared_stream(
        payload: dict, request_id: str | None = None, *, tenant=None, actor=None
    ) -> StreamLease:
        return lease

    async def failing_stream(
        payload: dict,
        request_id: str | None = None,
        *,
        lease: StreamLease | None = None,
    ):
        async def events():
            raise InferenceError("MODEL_TIMEOUT", "generation timed out", True, 504)
            yield ""

        return events()

    monkeypatch.setattr(scheduler, "prepare_stream", prepared_stream)
    monkeypatch.setattr(scheduler, "stream", failing_stream)
    monkeypatch.setattr(scheduler, "release_stream", lambda _lease: None)
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "model": "qwen3:1.7b",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    )

    assert response.status_code == 200
    assert '"code": "MODEL_TIMEOUT"' in response.text
    assert "data: [DONE]" in response.text


def test_frontier_parameters_are_not_rejected_as_unsupported(monkeypatch) -> None:
    """n/logprobs/logit_bias/presence/frequency are implemented + forwarded."""

    async def fake_chat(body, request_id=None):  # noqa: ANN001
        return {
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {},
        }

    monkeypatch.setattr("inference.api.scheduler.chat", fake_chat)
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "model": "qwen3:1.7b",
            "messages": [{"role": "user", "content": "hi"}],
            "logprobs": True,
            "n": 1,
            "logit_bias": {"1": 1.0},
            "presence_penalty": 0.5,
            "frequency_penalty": 0.5,
        },
    )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "ok"


def _prepare_stream_stub(monkeypatch, events: list[str]) -> StreamLease:
    lease = StreamLease(model="qwen3:1.7b", request_id="stream-request")

    async def prepared_stream(
        payload: dict, request_id: str | None = None, *, tenant=None, actor=None
    ) -> StreamLease:
        return lease

    async def fake_stream(payload: dict, request_id: str | None = None, *, lease=None):
        async def _events():
            for event in events:
                yield event

        return _events()

    monkeypatch.setattr(scheduler, "prepare_stream", prepared_stream)
    monkeypatch.setattr(scheduler, "stream", fake_stream)
    monkeypatch.setattr(scheduler, "release_stream", lambda _lease: None)
    return lease


_DONE_EVENT = {
    "message": {"role": "assistant", "content": ""},
    "done": True,
    "done_reason": "stop",
    "eval_count": 5,
    "prompt_eval_count": 7,
}


def test_stream_skips_malformed_backend_lines(monkeypatch) -> None:
    """GW-4a: one malformed backend line must not abort a healthy stream."""
    events = [
        '{"message": {"role": "assistant", "content": "hel"}, "done": false}',
        "not-json-at-all",
        '{"message": {"role": "assistant", "content": "lo"}, "done": false}',
        json.dumps(_DONE_EVENT),
    ]
    _prepare_stream_stub(monkeypatch, events)
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "model": "qwen3:1.7b",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    )

    assert response.status_code == 200
    assert "data: [DONE]" in response.text
    chunks = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ") and not line.endswith("[DONE]")
    ]
    contents = [chunk["choices"][0]["delta"]["content"] for chunk in chunks]
    assert "hel" in contents
    assert "lo" in contents
    finals = [
        chunk["choices"][0]["finish_reason"]
        for chunk in chunks
        if chunk["choices"][0]["finish_reason"]
    ]
    assert finals == ["stop"]


def test_stream_maps_tool_calls_finish_reason(monkeypatch) -> None:
    done = dict(_DONE_EVENT)
    done["done_reason"] = "stop"
    done["message"] = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": "weather", "arguments": "{}"}}],
    }
    _prepare_stream_stub(monkeypatch, [json.dumps(done)])
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "model": "qwen3:1.7b",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    )

    assert response.status_code == 200
    chunks = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ") and not line.endswith("[DONE]")
    ]
    finals = [
        chunk["choices"][0]["finish_reason"]
        for chunk in chunks
        if chunk["choices"][0]["finish_reason"]
    ]
    assert finals == ["tool_calls"]


def test_stream_include_usage_emits_usage_only_chunk(monkeypatch) -> None:
    """GW-4a: include_usage ships usage in a final empty-choices chunk."""
    _prepare_stream_stub(monkeypatch, [json.dumps(_DONE_EVENT)])
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "model": "qwen3:1.7b",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )

    assert response.status_code == 200
    chunks = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ") and not line.endswith("[DONE]")
    ]
    content_chunks = [chunk for chunk in chunks if chunk["choices"]]
    usage_chunks = [chunk for chunk in chunks if not chunk["choices"]]
    assert len(content_chunks) == 1
    assert "usage" not in content_chunks[0]
    assert len(usage_chunks) == 1
    assert usage_chunks[0]["usage"]["prompt_tokens"] == 7
    assert usage_chunks[0]["usage"]["total_tokens"] == 12


def test_stream_strips_empty_think_wrapper_split_across_chunks(monkeypatch) -> None:
    """Qwen3's empty think wrapper must not leak through llama.cpp SSE."""
    lease = _prepare_stream_stub(
        monkeypatch,
        [
            json.dumps({"choices": [{"delta": {"content": "<think>\n\n</th"}}]}),
            json.dumps({"choices": [{"delta": {"content": "ink>\n\nA"}}]}),
            json.dumps({"choices": [{"delta": {"content": "-OK"}}]}),
            "[DONE]",
        ],
    )
    lease.protocol = "openai"
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "model": "qwen3:1.7b",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )

    assert response.status_code == 200
    chunks = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ") and not line.endswith("[DONE]")
    ]
    contents = [chunk["choices"][0]["delta"]["content"] for chunk in chunks if chunk.get("choices")]
    assert "".join(contents) == "A-OK"
    assert "<think>" not in response.text


def test_stream_flushes_think_tail_before_finish_reason(monkeypatch) -> None:
    """Buffered filter tail must precede finish_reason; ids must be stable.

    Regression: _EmptyThinkFilter holds back up to 5 trailing chars (a
    possible partial `<think>`); the held tail was previously flushed on
    `[DONE]` *after* the terminal finish_reason chunk, and upstream chunk
    ids leaked through. Both break strict OpenAI stream parsers.
    """
    backend_id = "backend-specific-id"
    lease = _prepare_stream_stub(
        monkeypatch,
        [
            json.dumps(
                {
                    "id": backend_id,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": None}}],
                }
            ),
            json.dumps(
                {
                    "id": backend_id,
                    "choices": [{"index": 0, "delta": {"content": "<think>\n\n</think>\n\nHi"}}],
                }
            ),
            json.dumps(
                {"id": backend_id, "choices": [{"index": 0, "delta": {"content": " there!"}}]}
            ),
            json.dumps({"id": backend_id, "choices": [{"index": 0, "delta": {"content": " How"}}]}),
            json.dumps({"id": backend_id, "choices": [{"index": 0, "delta": {"content": " can"}}]}),
            json.dumps({"id": backend_id, "choices": [{"index": 0, "delta": {"content": " I"}}]}),
            json.dumps(
                {
                    "id": backend_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                }
            ),
            json.dumps(
                {
                    "id": backend_id,
                    "choices": [],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
            ),
            "[DONE]",
        ],
    )
    lease.protocol = "openai"
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "model": "qwen3:1.7b",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    )

    assert response.status_code == 200
    chunks = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ") and not line.endswith("[DONE]")
    ]

    # Single stable id across every chunk; upstream backend id never leaks.
    ids = {chunk.get("id") for chunk in chunks if "id" in chunk}
    assert len(ids) == 1
    assert backend_id not in ids
    assert backend_id not in response.text

    # Full content preserved, ordered before finish_reason.
    content_chunks = [
        c for c in chunks if c.get("choices") and c["choices"][0].get("delta", {}).get("content")
    ]
    assert (
        "".join(c["choices"][0]["delta"]["content"] for c in content_chunks)
        == "Hi there! How can I"
    )
    assert "<think>" not in response.text

    finish_indices = [
        i
        for i, c in enumerate(chunks)
        if c.get("choices") and c["choices"][0].get("finish_reason") is not None
    ]
    assert len(finish_indices) == 1
    fin = finish_indices[0]
    assert chunks[fin]["choices"][0]["finish_reason"] == "length"
    # No content-bearing chunk after finish_reason.
    assert all(
        not (c.get("choices") and c["choices"][0].get("delta", {}).get("content"))
        for c in chunks[fin + 1 :]
    )
    # Last content chunk precedes finish_reason.
    assert max(i for i, c in enumerate(chunks) if c in content_chunks) < fin


def test_stream_defaults_keep_inline_usage_chunk(monkeypatch) -> None:
    """Without include_usage the tracked usage chunk behavior is unchanged."""
    _prepare_stream_stub(monkeypatch, [json.dumps(_DONE_EVENT)])
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "model": "qwen3:1.7b",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    )

    assert response.status_code == 200
    chunks = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ") and not line.endswith("[DONE]")
    ]
    final_chunk = chunks[-1]
    assert final_chunk["choices"][0]["finish_reason"] == "stop"
    assert final_chunk["usage"]["total_tokens"] == 12


def test_context_limit_is_enforced_for_oversized_prompts(monkeypatch) -> None:
    """GW-6: oversized prompts must be rejected, not silently truncated."""
    monkeypatch.setattr("inference.scheduler.settings.max_context_length", 64)
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "model": "qwen3:1.7b",
            "messages": [
                {"role": "user", "content": "filler " * 200},
            ],
        },
    )

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "CONTEXT_LIMIT_EXCEEDED"
    assert "context window" in error["message"]


def test_request_body_limit_returns_413(monkeypatch) -> None:
    """GW-5: oversized POST bodies are rejected before validation."""
    monkeypatch.setattr("inference.main.settings.max_request_body_mib", 0.05)
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "model": "qwen3:1.7b",
            "messages": [{"role": "user", "content": "x" * 200_000}],
        },
    )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "REQUEST_TOO_LARGE"


def test_llamacpp_stream_does_not_duplicate_done_sentinel(monkeypatch) -> None:
    """GW-21: llama.cpp already sends [DONE]; the gateway must not add another."""
    from inference.config import settings

    _prepare_stream_stub(
        monkeypatch,
        ['{"choices":[{"delta":{"content":"hi"}}]}', "[DONE]"],
    )
    monkeypatch.setattr(settings, "llamacpp_url", "http://llama")
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "model": "qwen3:1.7b",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    )

    assert response.status_code == 200
    assert response.text.count("data: [DONE]") == 1


_USAGE_ONLY_CHUNK = json.dumps(
    {
        "choices": [],
        "usage": {"prompt_tokens": 7, "completion_tokens": 5, "total_tokens": 12},
    }
)


def test_llamacpp_stream_suppresses_usage_chunk_client_did_not_request(monkeypatch) -> None:
    """The engine always reports usage for metering; clients opt in to seeing it."""
    from inference.config import settings

    _prepare_stream_stub(
        monkeypatch,
        ['{"choices":[{"delta":{"content":"hi"}}]}', _USAGE_ONLY_CHUNK, "[DONE]"],
    )
    monkeypatch.setattr(settings, "llamacpp_url", "http://llama")
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "model": "qwen3:1.7b",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    )

    assert response.status_code == 200
    assert '"usage"' not in response.text
    assert "hi" in response.text
    assert response.text.count("data: [DONE]") == 1


def test_llamacpp_stream_forwards_usage_chunk_when_requested(monkeypatch) -> None:
    from inference.config import settings

    _prepare_stream_stub(
        monkeypatch,
        ['{"choices":[{"delta":{"content":"hi"}}]}', _USAGE_ONLY_CHUNK, "[DONE]"],
    )
    monkeypatch.setattr(settings, "llamacpp_url", "http://llama")
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "model": "qwen3:1.7b",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )

    assert response.status_code == 200
    assert '"usage"' in response.text
    assert response.text.count("data: [DONE]") == 1


def test_stream_echoes_correlation_id(monkeypatch) -> None:
    _prepare_stream_stub(monkeypatch, ['{"choices":[{"delta":{"content":"hi"}}]}', "[DONE]"])
    response = TestClient(app).post(
        "/v1/chat/completions",
        headers={"X-Request-ID": "req-stream-1", "X-Correlation-ID": "task-stream-9"},
        json={
            "model": "qwen3:1.7b",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    )

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "req-stream-1"
    assert response.headers["X-Correlation-ID"] == "task-stream-9"


def test_invalid_request_id_is_replaced(monkeypatch) -> None:
    """GW-13: echoed request ids must be bounded and header-safe."""

    async def fake_chat(payload: dict, request_id: str | None = None) -> dict:
        return {"model": payload["model"], "choices": [], "usage": {}}

    monkeypatch.setattr(scheduler, "chat", fake_chat)
    response = TestClient(app).post(
        "/v1/chat/completions",
        headers={"X-Request-ID": "bad id\nwith control chars" + "x" * 200},
        json={"model": "qwen3:1.7b", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert response.status_code == 200
    returned = response.headers["X-Request-ID"]
    assert returned.startswith("chatcmpl-")
    assert len(returned) <= 128


def test_tool_choice_none_strips_tools(monkeypatch) -> None:
    captured: dict = {}

    async def fake_chat(payload: dict, request_id: str | None = None) -> dict:
        captured.update(payload)
        return {"model": payload["model"], "choices": [], "usage": {}}

    monkeypatch.setattr(scheduler, "chat", fake_chat)
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "model": "qwen3:1.7b",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "x"}}],
            "tool_choice": "none",
        },
    )

    assert response.status_code == 200
    assert "tools" not in captured
    assert "tool_choice" not in captured


def test_embeddings_report_an_estimated_token_count(monkeypatch) -> None:
    async def fake_embeddings(
        model: str, inputs: list[str], request_id: str | None = None
    ) -> list[list[float]]:
        return [[0.1, 0.2] for _ in inputs]

    monkeypatch.setattr(scheduler, "embeddings", fake_embeddings)
    response = TestClient(app).post(
        "/v1/embeddings",
        json={"model": "nomic-embed-text", "input": ["hello world", "second"]},
    )

    assert response.status_code == 200
    assert response.json()["usage"]["prompt_tokens"] > 0
    assert response.json()["usage"]["prompt_tokens_estimated"] is True


def test_chunked_request_without_length_is_rejected() -> None:
    """GW-5: chunked bodies would bypass the content-length cap."""
    import asyncio

    from inference.main import BodyLimitMiddleware

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": [(b"transfer-encoding", b"chunked")],
        "query_string": b"",
    }

    async def app(scope, receive, send):
        raise AssertionError("the request must be rejected before routing")

    async def run() -> int:
        sent: list[dict] = []

        async def send(message):
            sent.append(message)

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        await BodyLimitMiddleware(app)(scope, receive, send)
        return next(
            message["status"] for message in sent if message["type"] == "http.response.start"
        )

    assert asyncio.run(run()) == 411


def test_dashboard_ui_served_at_root_and_ui() -> None:
    """Live dashboard shell at / and /ui (data itself requires the API key)."""
    client = TestClient(app)
    for path in ("/", "/ui"):
        response = client.get(path)
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "Running tasks" in response.text
        assert "auto-refresh" in response.text
        assert "Recent runs" in response.text


def test_source_from_user_agent() -> None:
    from inference.api._common import _source_from_user_agent

    assert _source_from_user_agent("jarvis-agent-cli/0.13.0") == "jarvis-cli"
    assert _source_from_user_agent("ai-stack-server") == "ai-stack"
    assert _source_from_user_agent("forge/3.10.0") == "forge"
    assert _source_from_user_agent("newsroom") == "newsroom"
    assert _source_from_user_agent("newsroom-validator") == "newsroom-validator"
    assert _source_from_user_agent("opencode/1.2.3") == "opencode"
    assert _source_from_user_agent("lumora/0.1.0") == "lumora"
    assert _source_from_user_agent("python-httpx/0.28") == "python-httpx"
    assert _source_from_user_agent("") == "unknown"
    assert _source_from_user_agent(None) == "unknown"
    assert _source_from_user_agent("weird\x00agent/1.0") == "other"


def test_stats_weighted_decode_and_source_breakdown(monkeypatch) -> None:
    """Decode tok/s is token-weighted (queue waits excluded via real
    generation_seconds); embeddings never pollute chat rates."""
    from inference import runs as runs_mod

    rows = [
        {
            "model": "m",
            "kind": "chat",
            "source": "newsroom",
            "runs": 0,
            "prompt_tokens": 1000,
            "completion_tokens": 100,
            "total_tokens": 1100,
            "latency_ms": 10000,
            "generation_seconds": 10.0,
            "time_to_first_token_seconds": 10.0,
            "tokens_per_second": 10.0,
        },
        {
            "model": "m",
            "kind": "chat",
            "source": "newsroom",
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "total_tokens": 12,
            "latency_ms": 117000,
            "generation_seconds": 100.0,
            "time_to_first_token_seconds": 100.0,
            "tokens_per_second": 0.02,
        },
        {
            "model": "embed",
            "kind": "embeddings",
            "source": "forge",
            "prompt_tokens": 500,
            "completion_tokens": 0,
            "total_tokens": 500,
            "latency_ms": 50,
            "generation_seconds": None,
            "time_to_first_token_seconds": None,
            "tokens_per_second": None,
        },
    ]
    monkeypatch.setattr(runs_mod, "list_runs", lambda limit=1000, tenant=None: rows)
    out = runs_mod.stats()
    # Weighted: (100+2) / (10+100) — NOT the mean of ratios (10+0.02)/2=5.01.
    assert out["decode_tokens_per_second"] == round(102 / 110, 3)
    assert out["tokens_per_second"] == out["decode_tokens_per_second"]
    # Prefill: (1000+10) / (10+100)
    assert out["prefill_tokens_per_second"] == round(1010 / 110, 3)
    by_source = {s["source"]: s for s in out["by_source"]}
    assert by_source["newsroom"]["runs"] == 2
    assert by_source["newsroom"]["tokens_per_second"] == round(102 / 110, 3)
    assert by_source["forge"]["tokens_per_second"] is None
    assert out["by_kind"]["embeddings"]["runs"] == 1
    models = {m["model"]: m for m in out["models"]}
    assert models["m"]["tokens_per_second"] == round(102 / 110, 3)
    assert models["embed"]["tokens_per_second"] is None


def test_record_run_preserves_source() -> None:
    from inference.runs import record_run

    item = record_run(
        {
            "run_id": "src-probe-1",
            "model": "unit-model",
            "status": "succeeded",
            "source": "newsroom",
            "prompt_tokens": 3,
            "completion_tokens": 4,
            "total_tokens": 7,
        }
    )
    assert item["source"] == "newsroom"
