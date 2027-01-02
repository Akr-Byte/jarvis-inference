"""Native Anthropic Messages API adapter.

The gateway presents an OpenAI-shaped surface; this adapter translates that
contract to Anthropic's ``/v1/messages`` protocol, including tool calls and
server-sent streaming. Credentials are read from env/secret files by the
provider registry and sent only in the ``x-api-key`` header.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
from jarvis_core import normalize_usage

from .native_remote import (
    NativeRemoteBackend,
    emit,
    openai_chunk,
    usage_chunk,
)

_ANTHROPIC_VERSION = "2023-06-01"
_DEFAULT_BASE_URL = "https://api.anthropic.com/v1"
_STOP_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "tool_use": "tool_calls",
    "max_tokens": "length",
}


def _text_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return ""


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def translate_messages(payload: dict[str, Any]) -> tuple[str | None, list[dict[str, Any]]]:
    """Return ``(system_prompt, anthropic_messages)`` from an OpenAI payload."""
    system_parts: list[str] = []
    messages: list[dict[str, Any]] = []

    def append_message(role: str, content: Any) -> None:
        blocks = (
            content
            if isinstance(content, list)
            else (
                [{"type": "text", "text": content}] if isinstance(content, str) and content else []
            )
        )
        if messages and messages[-1].get("role") == role:
            previous = messages[-1].get("content")
            prev_blocks = (
                previous
                if isinstance(previous, list)
                else (
                    [{"type": "text", "text": previous}]
                    if isinstance(previous, str) and previous
                    else []
                )
            )
            messages[-1]["content"] = [*prev_blocks, *blocks]
        else:
            messages.append({"role": role, "content": content})

    for message in payload.get("messages") or []:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "user")
        if role == "system":
            system_parts.append(_text_content(message.get("content")))
            continue
        if role == "tool":
            append_message(
                "user",
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": str(message.get("tool_call_id") or ""),
                        "content": _text_content(message.get("content")),
                    }
                ],
            )
            continue
        content: list[dict[str, Any]] = []
        text = _text_content(message.get("content"))
        if text:
            content.append({"type": "text", "text": text})
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            function = _mapping(call.get("function"))
            content.append(
                {
                    "type": "tool_use",
                    "id": str(call.get("id") or ""),
                    "name": str(function.get("name") or ""),
                    "input": _parse_arguments(function.get("arguments")),
                }
            )
        append_message(
            "assistant" if role == "assistant" else "user",
            content or _text_content(message.get("content")),
        )
    return ("\n\n".join(system_parts) or None), messages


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
    tools: list[dict[str, Any]] = []
    for tool in payload.get("tools") or []:
        if not isinstance(tool, dict):
            continue
        function = _mapping(tool.get("function")) or _mapping(tool)
        name = function.get("name")
        if not isinstance(name, str) or not name:
            continue
        tools.append(
            {
                "name": name,
                "description": str(function.get("description") or ""),
                "input_schema": function.get("parameters")
                if isinstance(function.get("parameters"), dict)
                else {"type": "object", "properties": {}},
            }
        )
    return tools


def translate_response(model: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Convert an Anthropic message response to OpenAI chat shape."""
    content_blocks = payload.get("content")
    if not isinstance(content_blocks, list):
        content_blocks = []
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for index, block in enumerate(content_blocks):
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text" and isinstance(block.get("text"), str):
            text_parts.append(block["text"])
        elif block.get("type") == "tool_use":
            tool_calls.append(
                {
                    "index": index,
                    "id": str(block.get("id") or f"tool-{index}"),
                    "type": "function",
                    "function": {
                        "name": str(block.get("name") or ""),
                        "arguments": json.dumps(block.get("input") or {}),
                    },
                }
            )
    usage = _mapping(payload.get("usage"))
    return {
        "id": str(payload.get("id") or f"chatcmpl-{model}"),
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
                "finish_reason": _STOP_REASONS.get(str(payload.get("stop_reason") or ""), "stop"),
            }
        ],
        "usage": _anthropic_usage(usage),
    }


def _anthropic_usage(usage: Any) -> dict[str, int]:
    """Normalize Anthropic ``input_tokens``/``output_tokens`` usage via Core."""
    normalized = normalize_usage(usage if isinstance(usage, dict) else {})
    return {
        "prompt_tokens": normalized.input_tokens,
        "completion_tokens": normalized.output_tokens,
        "total_tokens": normalized.total_tokens,
    }


class AnthropicBackend(NativeRemoteBackend):
    name = "anthropic"
    protocol = "anthropic"

    def __init__(
        self,
        base_url: str | None = None,
        *,
        api_key: str | None = None,
        timeout_seconds: float = 600.0,
        connect_timeout_seconds: float | None = None,
        max_connections: int = 4,
        name: str = "anthropic",
        max_batch_size: int | None = None,
    ) -> None:
        super().__init__(
            base_url or _DEFAULT_BASE_URL,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            connect_timeout_seconds=connect_timeout_seconds,
            max_connections=max_connections,
            name=name,
            key_header="x-api-key",
            max_batch_size=max_batch_size,
        )

    def _request_body(self, model: str, payload: dict[str, Any], *, stream: bool) -> dict[str, Any]:
        system, messages = translate_messages(payload)
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": int(
                payload.get("max_tokens") or payload.get("max_completion_tokens") or 1024
            ),
            "stream": stream,
        }
        if system:
            body["system"] = system
        if "temperature" in payload:
            body["temperature"] = payload["temperature"]
        if "top_p" in payload:
            body["top_p"] = payload["top_p"]
        tools = translate_tools(payload)
        if tools:
            body["tools"] = tools
        return body

    async def available_models(self) -> list[str]:
        try:
            response = await self._client.get(
                self._url("/models"),
                timeout=3,
                headers={"anthropic-version": _ANTHROPIC_VERSION},
            )
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError, TypeError):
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
        return await self.available_models()

    async def chat(self, model: str, payload: dict[str, Any]) -> dict[str, Any]:
        response = await self._post(
            "/messages",
            self._request_body(model, payload, stream=False),
            headers={"anthropic-version": _ANTHROPIC_VERSION},
        )
        return translate_response(model, response)

    async def stream(self, model: str, payload: dict[str, Any]) -> AsyncIterator[str]:
        body = self._request_body(model, payload, stream=True)
        prompt_tokens = 0
        completion_tokens = 0
        usage_emitted = False
        tool_index = 0
        async for data in self._stream_lines(
            "/messages", body, headers={"anthropic-version": _ANTHROPIC_VERSION}
        ):
            try:
                event = json.loads(data)
            except (TypeError, ValueError):
                continue
            if not isinstance(event, dict):
                continue
            kind = str(event.get("type") or "")
            if kind == "message_start":
                message = _mapping(event.get("message"))
                usage = _mapping(message.get("usage"))
                prompt_tokens = int(usage.get("input_tokens") or 0)
                completion_tokens = int(usage.get("output_tokens") or 0)
                yield emit(openai_chunk(model, {"role": "assistant", "content": ""}))
            elif kind == "content_block_start":
                block = _mapping(event.get("content_block"))
                if block.get("type") == "tool_use":
                    yield emit(
                        openai_chunk(
                            model,
                            {
                                "tool_calls": [
                                    {
                                        "index": tool_index,
                                        "id": str(block.get("id") or f"tool-{tool_index}"),
                                        "type": "function",
                                        "function": {
                                            "name": str(block.get("name") or ""),
                                            "arguments": "",
                                        },
                                    }
                                ]
                            },
                        )
                    )
                    tool_index += 1
            elif kind == "content_block_delta":
                delta = _mapping(event.get("delta"))
                delta_type = str(delta.get("type") or "")
                if delta_type == "text_delta":
                    yield emit(openai_chunk(model, {"content": str(delta.get("text") or "")}))
                elif delta_type == "input_json_delta":
                    yield emit(
                        openai_chunk(
                            model,
                            {
                                "tool_calls": [
                                    {
                                        "index": max(0, tool_index - 1),
                                        "function": {
                                            "arguments": str(delta.get("partial_json") or "")
                                        },
                                    }
                                ]
                            },
                        )
                    )
            elif kind == "message_delta":
                delta = _mapping(event.get("delta"))
                stop = _STOP_REASONS.get(str(delta.get("stop_reason") or ""), "stop")
                yield emit(openai_chunk(model, {}, finish_reason=stop))
                usage = _mapping(event.get("usage"))
                completion_tokens = int(usage.get("output_tokens") or completion_tokens)
            elif kind == "message_stop":
                if not usage_emitted:
                    yield usage_chunk(model, prompt_tokens, completion_tokens)
                    usage_emitted = True
                yield "[DONE]"
