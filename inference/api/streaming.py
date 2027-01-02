from __future__ import annotations

import re
import time
from typing import Any

from inference import frontier

# Protocol v1 is required by the pinned Core release; these aliases keep the
from inference.api._common import _THINK_CLOSE, _THINK_OPEN, _accepts_kwarg
from inference.errors import InferenceError
from inference.scheduler import scheduler


def _ends_with_partial(text: str, token: str) -> bool:
    return any(text.endswith(token[:size]) for size in range(1, len(token)))


class _EmptyThinkFilter:
    """Remove only empty think wrappers, even when split across SSE chunks."""

    def __init__(self) -> None:
        self._buffer = ""
        self._in_think = False

    def feed(self, text: str) -> str:
        if not isinstance(text, str):
            return text
        self._buffer += text
        emitted: list[str] = []
        while self._buffer:
            if not self._in_think:
                index = self._buffer.find(_THINK_OPEN)
                if index < 0:
                    # Keep only a trailing partial opening tag (a suffix
                    # that is a prefix of `<think>`) for the next chunk;
                    # holding a fixed tail delayed every chunk by 6 chars.
                    hold = 0
                    for k in range(min(len(_THINK_OPEN) - 1, len(self._buffer)), 0, -1):
                        if self._buffer.endswith(_THINK_OPEN[:k]):
                            hold = k
                            break
                    safe = len(self._buffer) - hold
                    if safe > 0:
                        emitted.append(self._buffer[:safe])
                        self._buffer = self._buffer[safe:]
                    break
                if index:
                    emitted.append(self._buffer[:index])
                    self._buffer = self._buffer[index:]
                self._in_think = True
            close = self._buffer.find(_THINK_CLOSE, len(_THINK_OPEN))
            if close >= 0:
                inner = self._buffer[len(_THINK_OPEN) : close]
                if not inner.strip():
                    self._buffer = self._buffer[close + len(_THINK_CLOSE) :].lstrip()
                    self._in_think = False
                    continue
                # Non-empty reasoning is real output; preserve it verbatim.
                emitted.append(self._buffer)
                self._buffer = ""
                self._in_think = False
                break
            inner = self._buffer[len(_THINK_OPEN) :]
            if inner.strip() and not _ends_with_partial(inner, _THINK_CLOSE):
                emitted.append(self._buffer)
                self._buffer = ""
                self._in_think = False
                break
            break
        return "".join(emitted)

    def flush(self) -> str:
        value = self._buffer
        self._buffer = ""
        self._in_think = False
        return value


def _strip_empty_think(text: str) -> str:
    filter_ = _EmptyThinkFilter()
    return filter_.feed(text) + filter_.flush()


def _stream_content_chunk(request_id: str, model: str, content: str) -> dict:
    return {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
    }


_THINK_BLOCK_RE = re.compile(r"(?is)<think\b[^>]*>.*?</think\s*>")
_FENCE_OPEN_RE = re.compile(r"^```(?:json)?\s*")
_FENCE_CLOSE_RE = re.compile(r"\s*```\s*$")


def _strip_think_blocks(text: str) -> str:
    return _THINK_BLOCK_RE.sub("", text).strip()


def _unfence_json(text: str) -> str:
    if text.startswith("```"):
        text = _FENCE_OPEN_RE.sub("", text)
        text = _FENCE_CLOSE_RE.sub("", text)
    return text.strip()


def _sanitize_structured_output(body: dict[str, object], result: dict[str, object]) -> None:
    """Remove reasoning markup / markdown fences from structured-output content."""
    if not _has_structured_output(body):
        return
    choices_obj = result.get("choices") or []
    choices = choices_obj if isinstance(choices_obj, list) else []
    for choice in choices:
        message = choice.get("message") if isinstance(choice, dict) else None
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            content_raw = message.get("content")
            content = _strip_think_blocks(content_raw if isinstance(content_raw, str) else "")
            message["content"] = _unfence_json(content)


def _apply_think_strip(result: dict[str, object]) -> None:
    choices_obj = result.get("choices") or []
    choices = choices_obj if isinstance(choices_obj, list) else []
    for choice in choices:
        message = choice.get("message") if isinstance(choice, dict) else None
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            content = message.get("content")
            message["content"] = _strip_empty_think(content if isinstance(content, str) else "")


async def _chat_frontier(
    body: dict[str, object],
    *,
    request_id: str,
    tenant: str | None = None,
    actor: str | None = None,
    source: str | None = None,
    allow_fallback: bool = True,
) -> dict[str, object]:
    """Scheduler chat + frontier structured-output/tool-call validation + one repair retry."""
    chat_fn = scheduler.chat
    kwargs: dict[str, object] = {"request_id": request_id}
    if _accepts_kwarg(chat_fn, "allow_fallback"):
        kwargs["allow_fallback"] = allow_fallback
    if _accepts_kwarg(chat_fn, "tenant"):
        kwargs["tenant"] = tenant
    if _accepts_kwarg(chat_fn, "actor"):
        kwargs["actor"] = actor
    if _accepts_kwarg(chat_fn, "source"):
        kwargs["source"] = source
    # Never `except TypeError` + replay: a TypeError raised *inside* inference
    # must not trigger a second full generation. Signature-compatible
    # schedulers/stubs get tenant/actor only when they accept them.
    result = await chat_fn(body, **kwargs)  # type: ignore[arg-type]
    _apply_think_strip(result)
    _sanitize_structured_output(body, result)
    problems = _frontier_output_problems(body, result)
    if not problems:
        return result
    # Single self-repair retry for structured output (non-streaming only).
    repair_body = dict(body)
    msgs_obj = repair_body.get("messages") or []
    msgs = list(msgs_obj) if isinstance(msgs_obj, (list, tuple)) else []
    instruction = None
    if _has_structured_output(body):
        instruction = frontier.structured_output_repair_instruction(body, problems)  # type: ignore[arg-type]
    elif any(p.startswith("tool_calls") or p.startswith("tool_choice") for p in problems):
        instruction = (
            "Your previous response did not satisfy the tool-calling requirements. "
            + "; ".join(problems[:8])
            + ". If calling a tool, emit valid tool_calls with JSON arguments matching "
            "the function schema; honor tool_choice."
        )
    if instruction:
        msgs.append({"role": "user", "content": instruction})
        repair_body["messages"] = msgs
        repair_body.pop("request_id", None)
        repair_body.pop("stream_options", None)
        repair_body["stream"] = False
        try:
            _repair_kwargs: dict[str, Any] = {}
            if _accepts_kwarg(scheduler.chat, "source"):
                _repair_kwargs["source"] = source
            if _accepts_kwarg(scheduler.chat, "tenant"):
                _repair_kwargs["tenant"] = tenant
            if _accepts_kwarg(scheduler.chat, "actor"):
                _repair_kwargs["actor"] = actor
            if _accepts_kwarg(scheduler.chat, "allow_fallback"):
                _repair_kwargs["allow_fallback"] = allow_fallback
            retried = await scheduler.chat(
                repair_body,
                request_id=f"{request_id}-repair",
                **_repair_kwargs,
            )
            _apply_think_strip(retried)
            _sanitize_structured_output(body, retried)
            # Re-validate the self-repair; only return it if it's actually clean.
            retried_problems = _frontier_output_problems(body, retried)
            return (
                retried if not retried_problems or len(retried_problems) < len(problems) else result
            )
        except InferenceError:
            return result
    return result


def _has_structured_output(body: dict[str, object]) -> bool:
    rf = body.get("response_format")
    return isinstance(rf, dict) and rf.get("type") in {"json_object", "json_schema"}


def _frontier_output_problems(body: dict[str, object], result: dict[str, object]) -> list[str]:
    problems: list[str] = []
    choices = result.get("choices") or []
    if not isinstance(choices, list):
        return problems
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message") or {}
        if not isinstance(message, dict):
            continue
        if _has_structured_output(body):
            content = message.get("content")
            if isinstance(content, str):
                content = _unfence_json(_strip_think_blocks(content))
            try:
                problems += frontier.validate_structured_output(body, content)  # type: ignore[arg-type]
            except (ValueError, TypeError, InferenceError, RecursionError) as exc:
                problems.append(f"structured output invalid: {exc}")
        tool_choice = body.get("tool_choice")
        forced_function = (
            isinstance(tool_choice, dict) and (tool_choice.get("type") or "").lower() == "function"
        )
        # `tool_choice=none` forbids any tool call being emitted.
        if (tool_choice == "none" or body.get("__jarvis_tool_choice_none") is True) and message.get(
            "tool_calls"
        ):
            problems.append("tool_choice=none but a tool call was emitted")
        if message.get("tool_calls") or tool_choice == "required" or forced_function:
            try:
                problems += frontier.validate_tool_calls(message, body.get("tools"))
            except (ValueError, TypeError, InferenceError, RecursionError) as exc:
                problems.append(f"tool calls invalid: {exc}")
        if frontier.tool_choice_required_unmet(body, message):  # type: ignore[arg-type]
            problems.append("tool_choice requires a tool call but none was emitted")
    return problems
