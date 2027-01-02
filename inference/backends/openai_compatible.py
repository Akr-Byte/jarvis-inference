"""Generic OpenAI-compatible HTTP provider.

This adapter covers hosted APIs and local servers that expose the OpenAI
``/chat/completions``, ``/embeddings`` and ``/models`` routes.  TLS
verification stays enabled; credentials are only sent in the Authorization
header and are scrubbed from error messages before they reach the gateway API.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from inference.errors import InferenceError, safe_text


def redact_secrets(text: str, secrets: list[str] | tuple[str, ...]) -> str:
    """Remove known credentials from text that may be surfaced to clients."""
    return safe_text(text, secrets, limit=None)


class OpenAICompatibleBackend:
    name = "openai-compatible"
    protocol = "openai"
    reuse_model_catalog = True

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout_seconds: float = 600.0,
        connect_timeout_seconds: float | None = None,
        max_connections: int = 4,
        name: str = "openai-compatible",
        max_batch_size: int | None = None,
    ) -> None:
        self.name = name
        self.max_batch_size = max_batch_size or 32
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key or ""
        timeout = httpx.Timeout(
            max(1.0, timeout_seconds),
            connect=connect_timeout_seconds or min(10.0, max(1.0, timeout_seconds)),
        )
        limits = httpx.Limits(
            max_connections=max(4, max_connections + 2),
            max_keepalive_connections=max(2, max_connections),
            keepalive_expiry=30.0,
        )
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else None
        # trust_env=False keeps ambient proxy variables from silently routing
        # credentials or prompts to an unexpected network endpoint.
        self._client = httpx.AsyncClient(
            timeout=timeout, limits=limits, trust_env=False, headers=headers
        )

    @property
    def base_url(self) -> str:
        return self._base_url

    def _url(self, path: str) -> str:
        return f"{self._base_url}/{path.lstrip('/')}"

    def _safe_text(self, text: str) -> str:
        return safe_text(text, [self._api_key])  # redact before truncating

    async def close(self) -> None:
        await self._client.aclose()

    async def health(self) -> bool:
        try:
            response = await self._client.get(self._url("/models"), timeout=3)
            return 200 <= response.status_code < 300
        except httpx.HTTPError:
            return False

    async def available_models(self) -> list[str]:
        try:
            response = await self._client.get(self._url("/models"), timeout=3)
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError, TypeError):
            # An unreachable or malformed remote catalog must not leak raw
            # transport errors through readiness.
            return []
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list):
            return []
        return [
            str(item["id"])
            for item in data
            if isinstance(item, dict) and item.get("id") is not None
        ]

    async def loaded_models(self) -> list[str]:
        # Remote providers do not expose model residency; the catalog is the
        # only authoritative identity they publish.
        return await self.available_models()

    async def embeddings(self, model: str, inputs: list[str]) -> list[list[float]]:
        if not inputs:
            return []
        try:
            response = await self._client.post(
                self._url("/embeddings"),
                json={"model": model, "input": inputs},
            )
            response.raise_for_status()
            payload = response.json()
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
        except httpx.ConnectError as exc:
            raise InferenceError(
                "PROVIDER_UNAVAILABLE",
                "Unable to connect to the embedding provider",
                True,
                503,
                safe_to_retry=True,
            ) from exc
        except httpx.HTTPStatusError as exc:
            await exc.response.aread()
            retryable = exc.response.status_code >= 500
            raise InferenceError(
                "BACKEND_ERROR",
                f"provider returned HTTP {exc.response.status_code}: "
                f"{self._safe_text(exc.response.text)}",
                retryable,
                503 if retryable else 400,
            ) from exc
        except (httpx.HTTPError, ValueError, TypeError) as exc:
            raise InferenceError(
                "BACKEND_UNAVAILABLE", "Embedding provider request failed", True, 503
            ) from exc
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list) or len(data) != len(inputs):
            raise InferenceError(
                "BACKEND_ERROR",
                "provider returned an incomplete embedding batch",
                True,
                503,
            )
        try:
            ordered = sorted(data, key=lambda item: int(item.get("index", 0)))
            vectors = [list(map(float, item["embedding"])) for item in ordered]
        except (KeyError, TypeError, ValueError) as exc:
            raise InferenceError(
                "BACKEND_ERROR", "provider returned malformed embeddings", True, 503
            ) from exc
        if any(not vector for vector in vectors):
            raise InferenceError(
                "BACKEND_ERROR",
                "provider returned an empty embedding vector",
                True,
                503,
            )
        return vectors

    async def chat(self, model: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = dict(payload)
        body.pop("num_ctx", None)  # gateway/Ollama-only param; strict providers 400 on it
        body.pop("stream_options", None)  # only valid alongside stream=true
        for key in [key for key in body if str(key).startswith("__")]:
            body.pop(key, None)
        body["model"] = model
        body["stream"] = False
        try:
            response = await self._client.post(self._url("/chat/completions"), json=body)
            response.raise_for_status()
            result = response.json()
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
        except httpx.ConnectError as exc:
            raise InferenceError(
                "PROVIDER_UNAVAILABLE",
                "Unable to connect to the inference provider",
                True,
                503,
                safe_to_retry=True,
            ) from exc
        except httpx.HTTPStatusError as exc:
            await exc.response.aread()
            retryable = exc.response.status_code >= 500
            raise InferenceError(
                "BACKEND_ERROR",
                f"provider returned HTTP {exc.response.status_code}: "
                f"{self._safe_text(exc.response.text)}",
                retryable,
                503 if retryable else 400,
            ) from exc
        except (httpx.HTTPError, ValueError, TypeError) as exc:
            raise InferenceError(
                "BACKEND_UNAVAILABLE", "Inference provider request failed", True, 503
            ) from exc
        if not isinstance(result, dict):
            raise InferenceError(
                "BACKEND_ERROR", "provider returned a non-object response", True, 503
            )
        return result

    async def stream(self, model: str, payload: dict[str, Any]) -> AsyncIterator[str]:
        body = dict(payload)
        body.pop("num_ctx", None)  # gateway/Ollama-only param; strict providers 400 on it
        body["model"] = model
        body["stream"] = True
        stream_options = dict(body.get("stream_options") or {})
        # The gateway meters tokens even when the client did not request usage.
        stream_options["include_usage"] = True
        body["stream_options"] = stream_options
        try:
            async with self._client.stream(
                "POST", self._url("/chat/completions"), json=body
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    stripped = line.strip()
                    if not stripped or stripped.startswith(":") or stripped.startswith("event:"):
                        # SSE keepalive comments / event-name lines are not
                        # chunks; yielding them produced invalid frames.
                        continue
                    if stripped.startswith("data:"):
                        stripped = stripped[5:].strip()
                    if stripped:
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
        except httpx.ConnectError as exc:
            raise InferenceError(
                "PROVIDER_UNAVAILABLE",
                "Unable to connect to the inference provider",
                True,
                503,
                safe_to_retry=True,
            ) from exc
        except httpx.HTTPStatusError as exc:
            await exc.response.aread()
            retryable = exc.response.status_code >= 500
            raise InferenceError(
                "BACKEND_ERROR",
                f"provider returned HTTP {exc.response.status_code}: "
                f"{self._safe_text(exc.response.text)}",
                retryable,
                503 if retryable else 400,
            ) from exc
        except httpx.HTTPError as exc:
            raise InferenceError(
                "BACKEND_UNAVAILABLE", "Inference provider stream failed", True, 503
            ) from exc

    @staticmethod
    def parse_sse(line: str) -> dict[str, Any] | None:
        try:
            value = json.loads(line)
        except (TypeError, ValueError):
            return None
        return value if isinstance(value, dict) else None
