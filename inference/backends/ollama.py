from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from inference.config import settings
from inference.errors import InferenceError, safe_text
from inference.models import supports_thinking


class OllamaBackend:
    name = "ollama"
    protocol = "ollama"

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
        # Keep the legacy environment lookup dynamic when no explicit URL was
        # supplied: existing tests and operators change OLLAMA_URL at runtime.
        self._explicit_base_url = base_url.rstrip("/") if base_url else None
        timeout_value = timeout_seconds or settings.backend_http_timeout_seconds
        concurrency = max_connections or settings.max_concurrent_requests
        connect = connect_timeout_seconds or min(10.0, timeout_value)
        timeout = httpx.Timeout(
            timeout_value,
            connect=connect,
        )
        limits = httpx.Limits(
            # Permit one connection per backend slot plus a short-headroom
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

    @property
    def base_url(self) -> str:
        return getattr(self, "_explicit_base_url", None) or settings.ollama_url

    async def close(self) -> None:
        await self._client.aclose()

    async def health(self) -> bool:
        try:
            response = await self._client.get(f"{self.base_url}/api/tags", timeout=3)
            response.raise_for_status()
            return True
        except httpx.HTTPError:
            return False

    @staticmethod
    def _canonical_model_name(name: str) -> str:
        """Normalize Ollama's implicit :latest tag to the API model ID."""
        return name[: -len(":latest")] if name.endswith(":latest") else name

    async def available_models(self) -> list[str]:
        response = await self._client.get(f"{self.base_url}/api/tags", timeout=3)
        response.raise_for_status()
        return [
            self._canonical_model_name(str(item["name"]))
            for item in response.json().get("models", [])
            if isinstance(item, dict) and item.get("name")
        ]

    async def loaded_models(self) -> list[str]:
        response = await self._client.get(f"{self.base_url}/api/ps", timeout=3)
        response.raise_for_status()
        return [
            self._canonical_model_name(str(item["name"]))
            for item in response.json().get("models", [])
            if isinstance(item, dict) and item.get("name")
        ]

    async def embeddings(self, model: str, inputs: list[str]) -> list[list[float]]:
        if not inputs:
            return []
        try:
            # Ollama accepts a list of input strings. Batch one gateway request
            # instead of paying HTTP/setup overhead once per string, while
            # preserving response order for callers such as Qdrant upserts.
            response = await self._client.post(
                f"{self.base_url}/api/embed",
                json={"model": model, "input": inputs},
            )
            response.raise_for_status()
            embeddings = response.json().get("embeddings") or []
            if len(embeddings) != len(inputs) or any(not vector for vector in embeddings):
                raise InferenceError(
                    "BACKEND_ERROR",
                    "Ollama returned an incomplete embedding batch",
                    True,
                    503,
                )
            return [[float(value) for value in vector] for vector in embeddings]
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
            await exc.response.aread()
            retryable = exc.response.status_code >= 500
            raise InferenceError(
                "BACKEND_ERROR",
                f"Ollama returned HTTP {exc.response.status_code}: {self._safe_text(exc.response.text)}",
                retryable,
                503 if retryable else 400,
            ) from exc
        except InferenceError:
            raise
        except httpx.ConnectError as exc:
            raise InferenceError(
                "PROVIDER_UNAVAILABLE", str(exc), True, 503, safe_to_retry=True
            ) from exc
        except httpx.HTTPError as exc:
            raise InferenceError("BACKEND_UNAVAILABLE", str(exc), True, 503) from exc

    async def chat(self, model: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await self._client.post(
                f"{self.base_url}/api/chat",
                json=self._body(model, payload, False),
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
            raise InferenceError("MODEL_TIMEOUT", "Inference request timed out", True, 504) from exc
        except httpx.HTTPStatusError as exc:
            await exc.response.aread()
            retryable = exc.response.status_code >= 500
            raise InferenceError(
                "BACKEND_ERROR",
                f"Ollama returned HTTP {exc.response.status_code}: {self._safe_text(exc.response.text)}",
                retryable,
                503 if retryable else 400,
            ) from exc
        except httpx.ConnectError as exc:
            raise InferenceError(
                "PROVIDER_UNAVAILABLE", str(exc), True, 503, safe_to_retry=True
            ) from exc
        except httpx.HTTPError as exc:
            raise InferenceError("BACKEND_UNAVAILABLE", str(exc), True, 503) from exc
        return self._normalize(model, response.json())

    async def stream(self, model: str, payload: dict[str, Any]) -> AsyncIterator[str]:
        try:
            async with self._client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json=self._body(model, payload, True),
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line:
                        yield line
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
            retryable = exc.response.status_code >= 500
            raise InferenceError(
                "BACKEND_ERROR",
                f"Ollama returned HTTP {exc.response.status_code}: {self._safe_text(exc.response.text)}",
                retryable,
                503 if retryable else 400,
            ) from exc
        except httpx.ConnectError as exc:
            raise InferenceError(
                "PROVIDER_UNAVAILABLE", str(exc), True, 503, safe_to_retry=True
            ) from exc
        except httpx.HTTPError as exc:
            raise InferenceError("BACKEND_UNAVAILABLE", str(exc), True, 503) from exc

    @staticmethod
    def _body(model: str, payload: dict[str, Any], stream: bool) -> dict[str, Any]:
        options: dict[str, Any] = {}
        mapping = {
            "max_tokens": "num_predict",
            "temperature": "temperature",
            "top_p": "top_p",
            "top_k": "top_k",
            "seed": "seed",
            "num_ctx": "num_ctx",
            "repeat_penalty": "repeat_penalty",
            "min_p": "min_p",
        }
        for source, target in mapping.items():
            if payload.get(source) is not None:
                options[target] = payload[source]
        body: dict[str, Any] = {
            "model": model,
            "messages": payload.get("messages", []),
            "stream": stream,
            # A falsy keep_alive (e.g. 0 = unload immediately) must not fall
            # back to the configured residency default (GW-19).
            "keep_alive": (
                payload["keep_alive"] if "keep_alive" in payload else settings.ollama_keep_alive
            ),
            "options": options,
        }
        # Ollama rejects `think` for model families that do not support it
        # (GW-10): only send the flag to thinking-capable models.
        if supports_thinking(model):
            think = payload.get("think")
            body["think"] = bool(think) if think is not None else settings.ollama_think_default
        if payload.get("stop") is not None:
            options["stop"] = payload["stop"]
        if payload.get("tools") is not None:
            body["tools"] = payload["tools"]
        if payload.get("tool_choice") is not None:
            body["tool_choice"] = payload["tool_choice"]
        response_format = payload.get("response_format")
        if response_format:
            if response_format.get("type") == "json_object":
                body["format"] = "json"
            elif response_format.get("type") == "json_schema":
                body["format"] = response_format.get("json_schema", {}).get("schema")
        return body

    @staticmethod
    def _normalize(model: str, data: dict[str, Any]) -> dict[str, Any]:
        message = data.get("message") or {}
        prompt = int(data.get("prompt_eval_count") or 0)
        completion = int(data.get("eval_count") or 0)
        normalized_message: dict[str, Any] = {
            "role": message.get("role", "assistant"),
            "content": message.get("content", ""),
        }
        if message.get("thinking"):
            normalized_message["reasoning_content"] = message["thinking"]
        if message.get("tool_calls"):
            normalized_message["tool_calls"] = message["tool_calls"]
        inference = {
            "load_seconds": (data.get("load_duration") or 0) / 1e9,
            "generation_seconds": (data.get("eval_duration") or 0) / 1e9,
            "total_seconds": (data.get("total_duration") or 0) / 1e9,
        }
        return {
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": normalized_message,
                    "finish_reason": (
                        "tool_calls"
                        if message.get("tool_calls")
                        else data.get("done_reason", "stop")
                    ),
                }
            ],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
            },
            "_inference": inference,
        }

    @staticmethod
    def sse_data(line: str) -> dict[str, Any]:
        return json.loads(line)
