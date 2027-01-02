"""Native Google Gemini generateContent adapter.

As with the Anthropic adapter, the gateway keeps its OpenAI-shaped contract and
this module translates to/from Gemini's ``generateContent`` protocol. Keys are
read by the provider registry from env/secret files and sent in the
``x-goog-api-key`` header (never in the URL, where they would land in logs).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from inference.errors import InferenceError

from .native_remote import (
    NativeRemoteBackend,
    emit,
    openai_chunk,
    usage_chunk,
)

_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_FINISH_REASONS = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
}


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _parts(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        return [{"text": value}] if value else []
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    return []


def translate_messages(payload: dict[str, Any]) -> tuple[str | None, list[dict[str, Any]]]:
    """Return ``(system_instruction, gemini_contents)`` from an OpenAI payload."""
    system_parts: list[str] = []
    contents: list[dict[str, Any]] = []
    tool_names: dict[str, str] = {}

    def append_content(role: str, parts: list[dict[str, Any]]) -> None:
        if contents and contents[-1].get("role") == role:
            contents[-1]["parts"].extend(parts)
        else:
            contents.append({"role": role, "parts": parts})

    for message in payload.get("messages") or []:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "user")
        if role == "system":
            for part in _parts(message.get("content")):
                if isinstance(part.get("text"), str):
                    system_parts.append(part["text"])
            continue
        if role == "tool":
            call_id = str(message.get("tool_call_id") or "")
            name = str(message.get("name") or tool_names.get(call_id) or "")
            append_content(
                "user",
                [
                    {
                        "functionResponse": {
                            "name": name,
                            "response": {"content": _parts_text(message.get("content"))},
                        }
                    }
                ],
            )
            continue
        parts: list[dict[str, Any]] = []
        for part in _parts(message.get("content")):
            if isinstance(part.get("text"), str):
                parts.append({"text": part["text"]})
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            function = _mapping(call.get("function"))
            name = str(function.get("name") or "")
            call_id = str(call.get("id") or "")
            if call_id and name:
                tool_names[call_id] = name
            parts.append(
                {
                    "functionCall": {
                        "name": name,
                        "args": _parse_arguments(function.get("arguments")),
                    }
                }
            )
        append_content("model" if role == "assistant" else "user", parts)
    return ("\n\n".join(system_parts) or None), contents


def _parts_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(
            item if isinstance(item, str) else str(item.get("text") or "")
            for item in value
            if isinstance(item, (str, dict))
        )
    return ""


def _parse_arguments(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def translate_tools(payload: dict[str, Any]) -> list[dict[str, Any]]:
    declarations: list[dict[str, Any]] = []
    for tool in payload.get("tools") or []:
        if not isinstance(tool, dict):
            continue
        function = _mapping(tool.get("function")) or _mapping(tool)
        name = function.get("name")
        if not isinstance(name, str) or not name:
            continue
        declarations.append(
            {
                "name": name,
                "description": str(function.get("description") or ""),
                "parameters": function.get("parameters")
                if isinstance(function.get("parameters"), dict)
                else {"type": "OBJECT", "properties": {}},
            }
        )
    return [{"functionDeclarations": declarations}] if declarations else []


def _suggested_parts(candidate: dict[str, Any]) -> list[dict[str, Any]]:
    content = _mapping(candidate.get("content"))
    parts = content.get("parts")
    return [item for item in parts if isinstance(item, dict)] if isinstance(parts, list) else []


def translate_response(model: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Convert a Gemini response to OpenAI chat shape."""
    candidates = payload.get("candidates")
    candidate = candidates[0] if isinstance(candidates, list) and candidates else {}
    if not isinstance(candidate, dict):
        candidate = {}
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for index, part in enumerate(_suggested_parts(candidate)):
        if isinstance(part.get("text"), str):
            text_parts.append(part["text"])
        if isinstance(part.get("functionCall"), dict):
            function = _mapping(part.get("functionCall"))
            tool_calls.append(
                {
                    "index": index,
                    "id": f"tool-{index}",
                    "type": "function",
                    "function": {
                        "name": str(function.get("name") or ""),
                        "arguments": json.dumps(function.get("args") or {}),
                    },
                }
            )
    usage = _mapping(payload.get("usageMetadata"))
    prompt = int(str(usage.get("promptTokenCount") or 0))
    completion = int(str(usage.get("candidatesTokenCount") or 0))
    return {
        "id": str(payload.get("responseId") or f"chatcmpl-{model}"),
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "".join(text_parts) or None,
                    "tool_calls": tool_calls or None,
                },
                "finish_reason": _FINISH_REASONS.get(
                    str(candidate.get("finishReason") or ""), "stop"
                ),
            }
        ],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": int(str(usage.get("totalTokenCount") or prompt + completion)),
        },
    }


class GeminiBackend(NativeRemoteBackend):
    name = "gemini"
    protocol = "gemini"

    def __init__(
        self,
        base_url: str | None = None,
        *,
        api_key: str | None = None,
        timeout_seconds: float = 600.0,
        connect_timeout_seconds: float | None = None,
        max_connections: int = 4,
        name: str = "gemini",
        max_batch_size: int | None = None,
    ) -> None:
        super().__init__(
            base_url or _DEFAULT_BASE_URL,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            connect_timeout_seconds=connect_timeout_seconds,
            max_connections=max_connections,
            name=name,
            key_header="x-goog-api-key",
            max_batch_size=max_batch_size,
        )

    def _request_body(self, model: str, payload: dict[str, Any]) -> dict[str, Any]:
        system, contents = translate_messages(payload)
        config: dict[str, Any] = {}
        if payload.get("max_tokens") or payload.get("max_completion_tokens"):
            max_output_tokens = payload.get("max_tokens") or payload.get("max_completion_tokens")
            if max_output_tokens is not None:
                config["maxOutputTokens"] = int(str(max_output_tokens))
        if "temperature" in payload:
            config["temperature"] = payload["temperature"]
        if "top_p" in payload:
            config["topP"] = payload["top_p"]
        body: dict[str, Any] = {"contents": contents}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if config:
            body["generationConfig"] = config
        tools = translate_tools(payload)
        if tools:
            body["tools"] = tools
        return body

    async def available_models(self) -> list[str]:
        try:
            response = await self._client.get(self._url("/models"), timeout=3)
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError, TypeError):
            return []
        data = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(data, list):
            return []
        return [
            str(item["name"]).removeprefix("models/")
            for item in data
            if isinstance(item, dict) and item.get("name") is not None
        ]

    async def loaded_models(self) -> list[str]:
        return await self.available_models()

    async def chat(self, model: str, payload: dict[str, Any]) -> dict[str, Any]:
        response = await self._post(
            f"/models/{model}:generateContent", self._request_body(model, payload)
        )
        return translate_response(model, response)

    async def stream(self, model: str, payload: dict[str, Any]) -> AsyncIterator[str]:
        body = self._request_body(model, payload)
        prompt_tokens = 0
        completion_tokens = 0
        usage_emitted = False
        saw_finish = False
        async for data in self._stream_lines(
            f"/models/{model}:streamGenerateContent?alt=sse", body
        ):
            try:
                event = json.loads(data)
            except (TypeError, ValueError):
                continue
            if not isinstance(event, dict):
                continue
            if event.get("error"):
                raise InferenceError(
                    "BACKEND_ERROR",
                    f"provider stream error: {str(event['error'])[:300]}",
                    False,
                    502,
                )
            candidates = event.get("candidates")
            candidate = candidates[0] if isinstance(candidates, list) and candidates else {}
            if isinstance(candidate, dict):
                finish = _FINISH_REASONS.get(str(candidate.get("finishReason") or ""), "stop")
                saw_finish = saw_finish or bool(candidate.get("finishReason"))
                for part in _suggested_parts(candidate):
                    if isinstance(part.get("text"), str):
                        yield emit(openai_chunk(model, {"content": part["text"]}))
                    if isinstance(part.get("functionCall"), dict):
                        function = part["functionCall"]
                        yield emit(
                            openai_chunk(
                                model,
                                {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "tool-0",
                                            "type": "function",
                                            "function": {
                                                "name": str(function.get("name") or ""),
                                                "arguments": json.dumps(function.get("args") or {}),
                                            },
                                        }
                                    ]
                                },
                            )
                        )
                if saw_finish:
                    yield emit(openai_chunk(model, {}, finish_reason=finish))
            metadata = (
                event.get("usageMetadata") if isinstance(event.get("usageMetadata"), dict) else {}
            )
            if metadata:
                prompt_tokens = int(metadata.get("promptTokenCount") or prompt_tokens)
                completion_tokens = int(metadata.get("candidatesTokenCount") or completion_tokens)
                if not usage_emitted:
                    yield usage_chunk(model, prompt_tokens, completion_tokens)
                    usage_emitted = True
        if not usage_emitted and (saw_finish or prompt_tokens or completion_tokens):
            yield usage_chunk(model, prompt_tokens, completion_tokens)
            usage_emitted = True
        if saw_finish or usage_emitted:
            yield "[DONE]"
