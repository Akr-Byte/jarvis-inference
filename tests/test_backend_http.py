import httpx
import pytest

from inference.backends.llamacpp import LlamaCppBackend
from inference.backends.ollama import OllamaBackend
from inference.errors import InferenceError


class FakeResponse:
    def __init__(self, data=None, status_code=200, text="") -> None:
        self._data = data or {}
        self.status_code = status_code
        self.text = text
        self.request = httpx.Request("POST", "http://test")

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            response = httpx.Response(
                self.status_code,
                request=self.request,
                text=self.text,
            )
            raise httpx.HTTPStatusError(
                "backend error",
                request=self.request,
                response=response,
            )

    def json(self) -> dict:
        return self._data

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    async def aiter_lines(self):
        for line in (
            '{"message":{"role":"assistant","content":"hello"}}',
            '{"done":true}',
        ):
            yield line


class FakeClient:
    def __init__(self, *args, **kwargs) -> None:
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    async def get(self, url, **kwargs):
        return FakeResponse({"models": []})

    async def post(self, url, json):
        return FakeResponse(
            {
                "message": {"role": "assistant", "content": "ok"},
                "prompt_eval_count": 1,
                "eval_count": 2,
            }
        )

    def stream(self, method, url, json):
        return FakeResponse()


@pytest.mark.asyncio
async def test_ollama_health_and_chat(monkeypatch) -> None:
    monkeypatch.setattr("inference.backends.ollama.httpx.AsyncClient", FakeClient)
    backend = OllamaBackend()

    assert await backend.health() is True
    result = await backend.chat("qwen3:1.7b", {"messages": []})
    assert result["usage"]["total_tokens"] == 3


@pytest.mark.asyncio
async def test_ollama_stream(monkeypatch) -> None:
    monkeypatch.setattr("inference.backends.ollama.httpx.AsyncClient", FakeClient)

    lines = [line async for line in OllamaBackend().stream("qwen3:1.7b", {"messages": []})]

    assert len(lines) == 2


@pytest.mark.asyncio
async def test_ollama_timeout_maps_to_inference_error(monkeypatch) -> None:
    class TimeoutClient(FakeClient):
        async def post(self, url, json):
            raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr("inference.backends.ollama.httpx.AsyncClient", TimeoutClient)

    with pytest.raises(InferenceError) as exc:
        await OllamaBackend().chat("qwen3:1.7b", {"messages": []})

    assert exc.value.code == "MODEL_TIMEOUT"


@pytest.mark.asyncio
async def test_ollama_connect_error_is_marked_fallback_safe(monkeypatch) -> None:
    """A refused connection provably happened before generation: fallback may run."""

    class ErrorClient(FakeClient):
        async def post(self, url, json):
            raise httpx.ConnectError("connection failed")

    monkeypatch.setattr("inference.backends.ollama.httpx.AsyncClient", ErrorClient)

    with pytest.raises(InferenceError) as exc:
        await OllamaBackend().chat("qwen3:1.7b", {"messages": []})

    assert exc.value.code == "PROVIDER_UNAVAILABLE"
    assert exc.value.safe_to_retry is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend_factory",
    [
        lambda: OllamaBackend(base_url="http://ollama:11434", api_key="sk-upstream-secret"),
        lambda: LlamaCppBackend(base_url="http://llama:8080", api_key="sk-upstream-secret"),
    ],
)
async def test_backend_http_errors_redact_api_key(monkeypatch, backend_factory) -> None:
    class ErrorBodyClient(FakeClient):
        async def post(self, url, json):
            return FakeResponse(
                status_code=500,
                text="upstream rejected Bearer sk-upstream-secret",
            )

    monkeypatch.setattr("inference.backends.ollama.httpx.AsyncClient", ErrorBodyClient)
    monkeypatch.setattr("inference.backends.llamacpp.httpx.AsyncClient", ErrorBodyClient)
    backend = backend_factory()

    with pytest.raises(InferenceError) as exc:
        await backend.chat("model", {"messages": []})

    assert "sk-upstream-secret" not in exc.value.message
    assert "[redacted]" in exc.value.message


@pytest.mark.asyncio
async def test_llamacpp_unconfigured_chat_and_stream() -> None:
    backend = LlamaCppBackend()

    with pytest.raises(InferenceError) as chat_exc:
        await backend.chat("qwen3:1.7b", {"messages": []})
    assert chat_exc.value.code == "BACKEND_NOT_CONFIGURED"

    with pytest.raises(InferenceError) as stream_exc:
        async for _ in backend.stream("qwen3:1.7b", {"messages": []}):
            pass
    assert stream_exc.value.code == "BACKEND_NOT_CONFIGURED"
