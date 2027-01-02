"""Shared plumbing for native (non-OpenAI-compatible) remote providers.

Both adapters speak the gateway's OpenAI-shaped payload on the way in and
return OpenAI-shaped responses/chunks on the way out, so the scheduler and HTTP
API need no provider-specific branches. Credentials are sent only in the
provider's designated header and are redacted from every surfaced error.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from inference.errors import InferenceError, safe_text


class NativeRemoteBackend:
    """HTTP client, error classification and redaction for native providers."""

    name = "native"
    protocol = "native"
    reuse_model_catalog = True

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout_seconds: float = 600.0,
        connect_timeout_seconds: float | None = None,
        max_connections: int = 4,
        name: str = "native",
        key_header: str = "x-api-key",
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
        # trust_env=False prevents ambient proxy configuration from diverting
        # provider credentials or prompts to an unexpected endpoint.
        self._client = httpx.AsyncClient(
            timeout=timeout,
            limits=limits,
            trust_env=False,
            headers={key_header: self._api_key} if self._api_key else None,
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

    async def _post(
        self,
        path: str,
        body: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        try:
            response = await self._client.post(self._url(path), json=body, headers=headers)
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
            self._raise_status(exc)
        except (httpx.HTTPError, ValueError, TypeError) as exc:
            raise InferenceError(
                "BACKEND_UNAVAILABLE", "Inference provider request failed", True, 503
            ) from exc
        if not isinstance(payload, dict):
            raise InferenceError(
                "BACKEND_ERROR", "provider returned a non-object response", True, 503
            )
        return payload

    def _raise_status(self, exc: httpx.HTTPStatusError) -> None:
        retryable = exc.response.status_code >= 500
        raise InferenceError(
            "BACKEND_ERROR",
            f"provider returned HTTP {exc.response.status_code}: "
            f"{self._safe_text(exc.response.text)}",
            retryable,
            503 if retryable else 400,
        ) from exc

    async def _stream_lines(
        self,
        path: str,
        body: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
    ) -> AsyncIterator[str]:
        """Yield non-empty SSE data payloads from a provider stream."""
        try:
            async with self._client.stream(
                "POST", self._url(path), json=body, headers=headers
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    stripped = line.strip()
                    if not stripped or stripped.startswith(":"):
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
            self._raise_status(exc)
        except httpx.HTTPError as exc:
            raise InferenceError(
                "BACKEND_UNAVAILABLE", "Inference provider stream failed", True, 503
            ) from exc


def openai_chunk(
    model: str,
    delta: dict[str, Any],
    *,
    finish_reason: str | None = None,
    usage: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Build an OpenAI-shaped streaming chunk for the gateway's SSE surface."""
    chunk: dict[str, Any] = {
        "id": f"chatcmpl-{model}",
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if usage is not None:
        chunk["usage"] = usage
    return chunk


def emit(chunk: dict[str, Any]) -> str:
    """Serialize a chunk in the form the scheduler expects from backends."""
    return json.dumps(chunk, separators=(",", ":"))


def usage_chunk(model: str, prompt: int, completion: int) -> str:
    return emit(
        openai_chunk(
            model,
            {},
            usage={
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
            },
        )
    )
