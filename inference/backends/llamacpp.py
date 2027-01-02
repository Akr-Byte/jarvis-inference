from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from inference.config import settings
from inference.errors import InferenceError, safe_text


async def _response_text(response: httpx.Response) -> str:
    """Read an error body safely; streaming responses may not be read yet."""
    try:
        await response.aread()
    except Exception:
        pass
    try:
        return response.text
    except Exception:
        return ""


def _safe_exc(exc: BaseException) -> str:
    try:
        return str(exc)[:500]
    except Exception:
        return exc.__class__.__name__


class LlamaCppBackend:
    name = "llama.cpp"
    protocol = "openai"
    reuse_model_catalog = True

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout_seconds: float | None = None,
        max_connections: int | None = None,
        api_key: str | None = None,
        connect_timeout_seconds: float | None = None,
        max_batch_size: int | None = None,
    ) -> None:
        self.max_batch_size = max_batch_size or 32
        self._token_count_route_supported: bool | None = None
        self._token_count_unavailable_until: float = 0.0
        # Preserve dynamic legacy settings lookups when no explicit URL was
        # supplied by the provider registry.
        self._explicit_base_url = base_url.rstrip("/") if base_url else None
        timeout_value = timeout_seconds or settings.backend_http_timeout_seconds
        concurrency = max_connections or settings.max_concurrent_requests
        connect = connect_timeout_seconds or min(10.0, timeout_value)
        timeout = httpx.Timeout(
            timeout_value,
            connect=connect,
        )
        limits = httpx.Limits(
            # Permit one connection per llama.cpp slot plus a short-headroom
            # spare, so gateway-level concurrency is never serialized inside
            # the HTTP pool.
            max_connections=max(4, concurrency + 2),
            max_keepalive_connections=max(2, concurrency),
            keepalive_expiry=30.0,
        )
        self._api_key = api_key or ""
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else None
        self._client = httpx.AsyncClient(
            timeout=timeout, limits=limits, trust_env=False, headers=headers
        )

    def _safe_text(self, text: str) -> str:
        return safe_text(text, [self._api_key])  # redact before truncating

    @staticmethod
    def _engine_chat_body(payload: dict[str, Any]) -> dict[str, Any]:
        body = dict(payload)
        body.pop("num_ctx", None)  # Runtime context is configured at process launch.
        # llama.cpp's OpenAI-compatible server samples a single completion per
        # request (its `n` parameter is capped at 1); clamp larger values instead
        # of forwarding a parameter the engine would reject mid-generation.
        requested_n = body.get("n")
        if isinstance(requested_n, bool):
            body.pop("n", None)
        elif isinstance(requested_n, int) and requested_n > 1:
            body["n"] = 1
        return body

    @property
    def base_url(self) -> str:
        return getattr(self, "_explicit_base_url", None) or settings.llamacpp_base_url

    async def close(self) -> None:
        await self._client.aclose()

    async def health(self) -> bool:
        if not self.base_url:
            return False
        try:
            response = await self._client.get(f"{self.base_url}/health", timeout=3)
            if 200 <= response.status_code < 300:
                return True
            if response.status_code != 404:
                return False
            # Some OpenAI-compatible servers behind this backend (e.g.
            # stable-diffusion.cpp) have no /health route; fall back to
            # the model catalog, which they do serve.
            response = await self._client.get(f"{self.base_url}/v1/models", timeout=3)
            if 200 <= response.status_code < 300:
                return True
            # stable-diffusion.cpp exposes an A1111-style options endpoint.
            response = await self._client.get(f"{self.base_url}/sdapi/v1/options", timeout=3)
            return 200 <= response.status_code < 300
        except httpx.HTTPError:
            return False

    async def available_models(self) -> list[str]:
        if not self.base_url:
            return []
        try:
            response = await self._client.get(f"{self.base_url}/v1/models", timeout=3)
            response.raise_for_status()
        except httpx.HTTPError:
            # An unreachable backend must degrade to an empty catalog (the
            # same contract as health()), not leak a raw httpx exception
            # through the scheduler readiness path.
            return []
        try:
            body = response.json()
        except ValueError:
            return []
        # OpenAI-compatible llama-server may return `data`; this stack's llama-server returns `models`.
        items = body.get("data") or body.get("models") or []
        out = []
        for item in items:
            if isinstance(item, str):
                out.append(item)
                continue
            mid = item.get("id") or item.get("name") or item.get("model")
            if mid:
                out.append(str(mid))
        return out

    async def loaded_models(self) -> list[str]:
        # llama-server serves exactly one model. Its OpenAI model catalog is
        # the authoritative loaded model identity (including configured alias).
        return await self.available_models()

    async def count_chat_tokens(self, model: str, payload: dict[str, Any]) -> int | None:
        """Ask llama-server to count its rendered chat prompt, when supported."""
        if not self.base_url:
            return None
        if self._token_count_route_supported is False:
            return None
        if time.monotonic() < self._token_count_unavailable_until:
            return None
        body = dict(payload)
        body.pop("num_ctx", None)
        body["model"] = model
        try:
            response = await self._client.post(
                f"{self.base_url}/v1/chat/completions/input_tokens",
                json=body,
                timeout=3,
            )
            response.raise_for_status()
            data = response.json()
            count = data.get("tokens", data.get("prompt_tokens"))
            self._token_count_route_supported = True
            return int(count) if isinstance(count, int) and count >= 0 else None
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in {404, 405, 501}:
                self._token_count_route_supported = False
            else:
                # Transient server errors: negative-cache briefly instead of
                # re-paying a 3s tokenizer timeout on every large request.
                self._token_count_unavailable_until = time.monotonic() + 60.0
            return None
        except (httpx.HTTPError, ValueError, TypeError):
            # Older llama-server versions do not expose this route. Fall back
            # to the explicitly estimated admission path without failing chat.
            # Negative-cache transport failures briefly (see above).
            self._token_count_unavailable_until = time.monotonic() + 60.0
            return None

    async def embeddings(self, model: str, inputs: list[str]) -> list[list[float]]:
        if not self.base_url:
            raise InferenceError(
                "BACKEND_NOT_CONFIGURED", "llama.cpp is not configured", False, 503
            )
        if not inputs:
            return []
        try:
            response = await self._client.post(
                f"{self.base_url}/v1/embeddings",
                json={"model": model, "input": inputs},
            )
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            if isinstance(exc, (httpx.ConnectTimeout, httpx.PoolTimeout)):
                # Connect/pool timeouts happen before generation starts:
                # safe to replay on a fallback route.
                raise InferenceError(
                    "PROVIDER_UNAVAILABLE",
                    "backend connection timed out",
                    True,
                    503,
                    safe_to_retry=True,
                ) from exc
            raise InferenceError(
                "EMBEDDING_TIMEOUT", "Embedding request timed out", True, 504
            ) from exc
        except httpx.HTTPStatusError as exc:
            retryable = exc.response.status_code >= 500
            raise InferenceError(
                "BACKEND_ERROR",
                f"llama.cpp returned HTTP {exc.response.status_code}: {self._safe_text(await _response_text(exc.response))}",
                retryable,
                503 if retryable else 400,
            ) from exc
        except httpx.ConnectError as exc:
            raise InferenceError(
                "PROVIDER_UNAVAILABLE", str(exc), True, 503, safe_to_retry=True
            ) from exc
        except httpx.HTTPError as exc:
            raise InferenceError("BACKEND_UNAVAILABLE", _safe_exc(exc), True, 503) from exc
        try:
            data = response.json()
            items = data.get("data", []) if isinstance(data, dict) else []
            ordered = sorted(items, key=lambda item: item.get("index", 0))
            vectors = [list(map(float, item["embedding"])) for item in ordered]
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise InferenceError(
                "BACKEND_ERROR", f"malformed embeddings response: {exc}", False, 400
            ) from exc
        if len(vectors) != len(inputs) or any(not v for v in vectors):
            raise InferenceError("BACKEND_ERROR", "embeddings count/content mismatch", False, 400)
        return vectors

    @staticmethod
    def _inference_from_timings(timings: Any) -> dict[str, Any]:
        """llama.cpp reports real prefill/decode durations; surface them so
        run records get true generation_seconds (tok/s) instead of
        wall-clock fallbacks diluted by queue waits."""
        if not isinstance(timings, dict):
            return {}
        inference: dict[str, Any] = {}
        try:
            predicted_ms = float(timings.get("predicted_ms") or 0)
            if predicted_ms > 0 and predicted_ms < 1e15:
                inference["generation_seconds"] = predicted_ms / 1000.0
            prompt_ms = float(timings.get("prompt_ms") or 0)
            if prompt_ms > 0 and prompt_ms < 1e15:
                inference["prompt_seconds"] = prompt_ms / 1000.0
        except (TypeError, ValueError, OverflowError):
            return {}
        return inference

    async def chat(self, model: str, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.base_url:
            raise InferenceError(
                "BACKEND_NOT_CONFIGURED", "llama.cpp is not configured", False, 503
            )
        body = self._engine_chat_body(payload)
        body["model"] = model
        body["stream"] = False  # /chat (non-streaming) must never request SSE
        body.pop("stream_options", None)
        try:
            response = await self._client.post(f"{self.base_url}/v1/chat/completions", json=body)
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            if isinstance(exc, (httpx.ConnectTimeout, httpx.PoolTimeout)):
                # Connect/pool timeouts happen before generation starts:
                # safe to replay on a fallback route.
                raise InferenceError(
                    "PROVIDER_UNAVAILABLE",
                    "backend connection timed out",
                    True,
                    503,
                    safe_to_retry=True,
                ) from exc
            raise InferenceError("MODEL_TIMEOUT", "Inference request timed out", True, 504) from exc
        except httpx.HTTPStatusError as exc:
            await exc.response.aread()
            body_text = self._safe_text(exc.response.text)
            lower = body_text.lower()
            if exc.response.status_code == 400 and (
                "exceeds the available context size" in lower
                or "context size" in lower
                and "exceed" in lower
                or "too many tokens" in lower
            ):
                raise InferenceError(
                    "CONTEXT_LIMIT_EXCEEDED",
                    f"llama.cpp rejected prompt: {body_text}",
                    False,
                    400,
                ) from exc
            retryable = exc.response.status_code >= 500
            raise InferenceError(
                "BACKEND_ERROR",
                f"llama.cpp returned HTTP {exc.response.status_code}: {body_text}",
                retryable,
                503 if retryable else 400,
            ) from exc
        except httpx.ConnectError as exc:
            raise InferenceError(
                "PROVIDER_UNAVAILABLE", str(exc), True, 503, safe_to_retry=True
            ) from exc
        except httpx.HTTPError as exc:
            raise InferenceError("BACKEND_UNAVAILABLE", str(exc), True, 503) from exc
        try:
            result = response.json()
        except ValueError as exc:
            raise InferenceError(
                "BACKEND_ERROR", "llama.cpp returned malformed JSON", True, 503
            ) from exc
        if not isinstance(result, dict):
            raise InferenceError(
                "BACKEND_ERROR", "llama.cpp returned a non-object response", True, 503
            )
        inference = self._inference_from_timings(
            result.get("timings") if isinstance(result, dict) else None
        )
        if inference:
            result["_inference"] = inference
        return result

    async def stream(self, model: str, payload: dict[str, Any]) -> AsyncIterator[str]:
        if not self.base_url:
            raise InferenceError(
                "BACKEND_NOT_CONFIGURED", "llama.cpp is not configured", False, 503
            )
        body = self._engine_chat_body(payload)
        body["model"] = model
        body["stream"] = True
        stream_options = dict(body.get("stream_options") or {})
        # Request a terminal usage chunk unconditionally: the gateway needs
        # token accounting even when the client did not ask for usage. The API
        # layer suppresses the usage-only chunk for clients that did not opt in.
        stream_options["include_usage"] = True
        body["stream_options"] = stream_options
        try:
            async with self._client.stream(
                "POST", f"{self.base_url}/v1/chat/completions", json=body
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    stripped = line.strip()
                    if stripped.startswith("data:"):
                        yield stripped[5:].strip()
                    elif stripped.startswith("{"):
                        # Some OpenAI-compatible builds stream bare-JSON
                        # lines instead of SSE frames; dropping them yielded
                        # an empty stream (STREAM_INCOMPLETE) downstream.
                        yield stripped
        except httpx.TimeoutException as exc:
            if isinstance(exc, (httpx.ConnectTimeout, httpx.PoolTimeout)):
                # Connect/pool timeouts happen before generation starts:
                # safe to replay on a fallback route.
                raise InferenceError(
                    "PROVIDER_UNAVAILABLE",
                    "backend connection timed out",
                    True,
                    503,
                    safe_to_retry=True,
                ) from exc
            raise InferenceError("MODEL_TIMEOUT", "Inference request timed out", True, 504) from exc
        except httpx.HTTPStatusError as exc:
            await exc.response.aread()
            body_text = self._safe_text(exc.response.text)
            lower = body_text.lower()
            if exc.response.status_code == 400 and (
                "exceeds the available context size" in lower
                or "context size" in lower
                and "exceed" in lower
                or "too many tokens" in lower
            ):
                raise InferenceError(
                    "CONTEXT_LIMIT_EXCEEDED",
                    f"llama.cpp rejected prompt: {body_text}",
                    False,
                    400,
                ) from exc
            retryable = exc.response.status_code >= 500
            raise InferenceError(
                "BACKEND_ERROR",
                f"llama.cpp returned HTTP {exc.response.status_code}: {body_text}",
                retryable,
                503 if retryable else 400,
            ) from exc
        except httpx.ConnectError as exc:
            raise InferenceError(
                "PROVIDER_UNAVAILABLE", str(exc), True, 503, safe_to_retry=True
            ) from exc
        except httpx.HTTPError as exc:
            raise InferenceError("BACKEND_UNAVAILABLE", str(exc), True, 503) from exc
