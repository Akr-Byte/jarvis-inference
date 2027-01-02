"""Context-window admission, compaction, and prompt-token estimation."""

from __future__ import annotations

import re
from typing import Any

from inference.config import settings
from inference.errors import InferenceError
from inference.metrics import CONTEXT_USAGE

# Keys that do not belong to the rendered prompt. Kept in one place so the
# heuristic estimate and the exact tokenizer count agree on the payload.
_NON_PROMPT_KEYS = frozenset(
    {
        "max_tokens",
        "max_completion_tokens",
        "num_ctx",
        "stream",
        "stream_options",
        "temperature",
        "top_p",
        "top_k",
        "seed",
        "stop",
        "presence_penalty",
        "frequency_penalty",
        "logit_bias",
        "logprobs",
        "top_logprobs",
        "n",
        "num_keep",
        "parallel_tool_calls",
        "reasoning_effort",
        "enable_thinking",
        "think",
        "keep_alive",
        "response_format",
        "grammar",
        "tool_choice",
        "max_completion_tokens",
        "min_p",
        "repeat_penalty",
    }
)
# Below this fraction of the context window an exact tokenizer count cannot
# change admission, so the extra engine round-trip is skipped.
TOKENIZER_ADMISSION_RATIO = 0.8


def _as_int_limit(value: Any, name: str) -> int:
    """Coerce a caller limit to a positive int, or raise a clean 400.

    Never leak a raw ValueError/TypeError; reject non-integer, non-finite and
    non-positive values instead of forwarding nonsense to admission.
    """
    if isinstance(value, bool) or value is None:
        raise InferenceError("CONTEXT_LIMIT_EXCEEDED", f"{name} must be an integer", False, 400)
    try:
        if isinstance(value, float):
            if value != int(value):
                raise ValueError
            number = int(value)
        elif isinstance(value, int):
            number = value
        else:
            number = int(str(value).strip())
    except (ValueError, TypeError, OverflowError) as exc:
        raise InferenceError(
            "CONTEXT_LIMIT_EXCEEDED", f"{name} must be an integer, got {value!r}", False, 400
        ) from exc
    return number


def _context_limits(
    payload: dict[str, Any], route_context_length: int | None = None
) -> tuple[int, int]:
    """Return the effective context window and the reserved output budget.

    The window is the minimum of the gateway cap and (when the model route
    declares one) the route's own context length — the deployed engine's
    slot size. Admitting up to the gateway cap against a smaller engine
    slot used to pass oversized prompts through admission only to fail at
    the backend after queueing.
    """
    requested_context = payload.get("num_ctx")
    if requested_context is not None:
        num_ctx = _as_int_limit(requested_context, "num_ctx")
        if num_ctx < 1:
            raise InferenceError("CONTEXT_LIMIT_EXCEEDED", "num_ctx must be >= 1", False, 400)
        if num_ctx > settings.max_context_length:
            raise InferenceError(
                "CONTEXT_LIMIT_EXCEEDED",
                f"num_ctx cannot exceed the configured limit of {settings.max_context_length}",
                False,
                400,
            )
        if route_context_length is not None and num_ctx > route_context_length:
            raise InferenceError(
                "CONTEXT_LIMIT_EXCEEDED",
                f"num_ctx cannot exceed this model's context length of {route_context_length}",
                False,
                400,
            )
        effective = num_ctx
    else:
        effective = settings.max_context_length
    if route_context_length is not None and route_context_length > 0:
        effective = min(effective, route_context_length)
    requested_output = payload.get("max_tokens")
    if requested_output is None:
        requested_output = payload.get("max_completion_tokens")
    if requested_output is None:
        output_budget = settings.max_output_tokens
    else:
        output_budget = _as_int_limit(requested_output, "max_tokens")
        if output_budget < 1:
            raise InferenceError("OUTPUT_LIMIT_EXCEEDED", "max_tokens must be >= 1", False, 400)
    # Clamp rather than reject: agentic clients (Hermes/OpenCode) routinely
    # request very large output budgets; generation simply stops at the cap
    # (finish_reason=length) instead of failing the whole turn with a 400
    # that clients misclassify as a context-overflow error.
    if output_budget > settings.max_output_tokens:
        output_budget = settings.max_output_tokens
    return effective, output_budget


def _prompt_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in payload.items()
        if key not in _NON_PROMPT_KEYS and not str(key).startswith("__")
    }


def _compact_payload(
    payload: dict[str, Any],
    effective: int,
    output_budget: int,
    *,
    force_drop: bool = False,
) -> dict[str, Any] | None:
    result = _compact_payload_with_estimate(
        payload, effective, output_budget, force_drop=force_drop
    )
    return result[0] if result is not None else None


def _compact_payload_with_estimate(
    payload: dict[str, Any],
    effective: int,
    output_budget: int,
    *,
    force_drop: bool = False,
) -> tuple[dict[str, Any], int] | None:
    """Return a suffix-only candidate that fits the heuristic budget, if one exists.

    The newest (last) non-system message is ALWAYS preserved; compaction may
    only drop the oldest turns. If the newest message alone cannot fit (with
    system messages + output budget), no compaction is possible and ``None`` is
    returned so the caller can reject rather than silently drop the user's ask.
    """
    messages = payload.get("messages", [])
    if len(messages) <= 1:
        return None
    system = [msg for msg in messages if msg.get("role") == "system"]
    conversation = [msg for msg in messages if msg.get("role") != "system"]
    if not conversation:
        return None
    non_message_tokens = estimate_prompt_tokens(
        _prompt_payload({key: value for key, value in payload.items() if key != "messages"})
    )
    base = sum(estimate_prompt_tokens([msg]) for msg in system) + non_message_tokens + output_budget
    # Newest message must always survive; compact only the oldest turns.
    newest = conversation[-1]
    newest_tokens = estimate_prompt_tokens([newest])
    if base + newest_tokens > effective:
        return None
    running = newest_tokens
    kept_newest_first: list[dict[str, Any]] = [newest]
    # If the newest message is a tool result, preserve the assistant tool_calls
    # message that owns it so orphan-tool cleanup cannot drop the newest turn.
    if newest.get("role") == "tool":
        call_id = newest.get("tool_call_id")
        # Find the matching assistant message in the original conversation.
        newest_original_index = messages.index(newest) if newest in messages else -1
        assistant_owner = None
        for candidate in reversed(messages[: max(0, newest_original_index)]):
            if candidate.get("role") != "assistant":
                continue
            calls = candidate.get("tool_calls") or []
            if any(
                isinstance(call, dict) and (call_id is None or str(call.get("id")) == str(call_id))
                for call in calls
            ):
                assistant_owner = candidate
                break
        if assistant_owner is not None and assistant_owner not in kept_newest_first:
            owner_tokens = estimate_prompt_tokens([assistant_owner])
            if base + running + owner_tokens > effective:
                return None
            kept_newest_first.append(assistant_owner)
            running += owner_tokens
    for msg in reversed(conversation[:-1]):
        if msg in kept_newest_first:
            continue
        msg_tokens = estimate_prompt_tokens([msg])
        if base + running + msg_tokens > effective:
            break
        kept_newest_first.append(msg)
        running += msg_tokens
    # Pin the FIRST user ask too when it fits: suffix-only compaction used
    # to silently drop the original request in long agent sessions.
    first = conversation[0]
    if len(conversation) > 1 and first is not newest:
        first_tokens = estimate_prompt_tokens([first])
        if base + running + first_tokens <= effective and first not in kept_newest_first:
            kept_newest_first.append(first)
            running += first_tokens
    if force_drop and len(kept_newest_first) > 1:
        # Backend rejected the prompt even though the heuristic fit: force at
        # least one oldest conversation turn to be dropped.
        oldest_candidate = None
        for candidate in reversed(kept_newest_first):
            if candidate is not newest:
                oldest_candidate = candidate
                break
        if oldest_candidate is not None:
            kept_newest_first = [item for item in kept_newest_first if item is not oldest_candidate]
    compacted_messages = _drop_orphan_tool_results(system + list(reversed(kept_newest_first)))
    if len(compacted_messages) >= len(messages):
        return None
    compacted = dict(payload)
    compacted["messages"] = compacted_messages
    compacted_tokens = estimate_prompt_tokens(_prompt_payload(compacted) or compacted_messages)
    if compacted_tokens + output_budget > effective:
        return None
    return compacted, compacted_tokens


def _drop_orphan_tool_results(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop `tool` results whose assistant `tool_calls` message was compacted away.

    Suffix compaction can cut between an assistant tool_calls message and
    its tool reply, leaving an orphan the backend rejects or garbles.
    """
    kept: list[dict[str, Any]] = []
    pending_ids: set[str] = set()
    for msg in messages:
        role = msg.get("role")
        if role == "tool":
            call_id = msg.get("tool_call_id")
            if pending_ids and (call_id is None or str(call_id) in pending_ids):
                kept.append(msg)
                if call_id is not None:
                    pending_ids.discard(str(call_id))
            continue
        if role == "assistant":
            pending_ids = {
                str(call.get("id"))
                for call in (msg.get("tool_calls") or [])
                if isinstance(call, dict) and call.get("id") is not None
            }
        kept.append(msg)
    return kept


def _with_output_budget(payload: dict[str, Any], output_budget: int) -> dict[str, Any]:
    """Sync max_tokens for the engine; accept `max_completion_tokens` alias."""
    out = dict(payload)
    out["max_tokens"] = output_budget
    out.pop("max_completion_tokens", None)
    return out


def _check_context_window(
    payload: dict[str, Any],
    actual_prompt_tokens: int | None = None,
    *,
    estimated_prompt_tokens: int | None = None,
    allow_compaction: bool = True,
    metric_model: str | None = None,
    route_context_length: int | None = None,
) -> dict[str, Any]:
    """Return a payload that fits the effective context window (GW-6).

    Oversized multi-message chats are compacted by dropping the oldest
    non-system messages; the returned payload is the one callers must forward
    to the backend. A single oversized message cannot be compacted and is
    rejected. Set ``allow_compaction=False`` when an exact tokenizer already
    rejected the original prompt so a heuristic cannot re-admit it.
    """
    effective, output_budget = _context_limits(payload, route_context_length)
    estimated = (
        estimated_prompt_tokens
        if estimated_prompt_tokens is not None
        else estimate_prompt_tokens(_prompt_payload(payload) or payload.get("messages", []))
    )
    prompt_tokens = actual_prompt_tokens if actual_prompt_tokens is not None else estimated
    model_label = metric_model or str(payload.get("model") or settings.default_model)
    CONTEXT_USAGE.labels(model=model_label).observe((prompt_tokens + output_budget) / effective)
    if prompt_tokens + output_budget <= effective:
        return _with_output_budget(payload, output_budget)
    if prompt_tokens < effective:
        # The prompt itself fits; only the (often default/maximal) output
        # budget overflows. Clamp max_tokens to the remaining window
        # (finish_reason=length at the cap) instead of rejecting a turn
        # whose prompt is admissible.
        return _with_output_budget(payload, effective - prompt_tokens)

    if allow_compaction:
        compacted_result = _compact_payload_with_estimate(payload, effective, output_budget)
        if compacted_result is not None:
            compacted, compacted_tokens = compacted_result
            CONTEXT_USAGE.labels(model=model_label).observe(
                (compacted_tokens + output_budget) / effective
            )
            return _with_output_budget(compacted, output_budget)

    count_label = (
        "tokenizer-counted prompt" if actual_prompt_tokens is not None else "estimated prompt"
    )
    raise InferenceError(
        "CONTEXT_LIMIT_EXCEEDED",
        f"{count_label} ({prompt_tokens} tokens) plus output budget ({output_budget} tokens) "
        f"exceeds the {effective} token context window; shorten the conversation or "
        "adjust MAX_CONTEXT_LENGTH/MAX_OUTPUT_TOKENS",
        False,
        400,
    )


_TOKEN_GROUP_RE = re.compile(r"\w+|[^\w\s]")


def _collect_text(value: Any, out: list[str], key: str | None = None) -> None:
    if isinstance(value, str):
        # Image payloads (data URLs / long URLs under url-ish keys) render as
        # a fixed handful of vision tokens, not one token per ~3 chars of
        # base64. Counting the raw string inflated estimates by ~100x and
        # rejected admissible multimodal prompts.
        if key in {"image_url", "url", "image"} and (value.startswith("data:") or len(value) > 500):
            out.append("image")
            return
        out.append(value)
    elif isinstance(value, dict):
        for item_key, item in value.items():
            _collect_text(item, out, str(item_key))
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_text(item, out, key)


def estimate_prompt_tokens(messages: Any) -> int:
    """Estimate prompt tokens from message text; this is not tokenizer output.

    Walks string values directly (no full JSON serialization + per-char loop
    on the event loop): unescaped UTF-8 bytes (~3 bytes per Bengali/CJK char
    ~= 1 token/char) vs word/punct groups, whichever is larger.
    """
    parts: list[str] = []
    _collect_text(messages, parts)
    text = "\n".join(parts)
    byte_estimate = (len(text.encode("utf-8")) + 2) // 3
    groups = len(_TOKEN_GROUP_RE.findall(text))
    return max(byte_estimate, groups)


async def _admit_context_window(
    payload: dict[str, Any],
    backend: Any,
    *,
    model: str | None = None,
    metric_model: str | None = None,
    route_context_length: int | None = None,
) -> dict[str, Any]:
    model = model or str(payload.get("model") or settings.default_model)
    effective, output_budget = _context_limits(payload, route_context_length)
    estimated = estimate_prompt_tokens(_prompt_payload(payload) or payload.get("messages", []))
    if estimated + output_budget <= effective * TOKENIZER_ADMISSION_RATIO:
        # Comfortably inside the window: an exact count cannot change the
        # verdict, and the extra request would serialize on the engine's
        # tokenizer before every generation (a measurable TTFT cost for long
        # prompts). Keep the cheap heuristic for admission and metrics.
        return _check_context_window(
            payload,
            estimated_prompt_tokens=estimated,
            metric_model=metric_model,
            route_context_length=route_context_length,
        )
    tokenizer = getattr(backend, "count_chat_tokens", None)
    actual = await tokenizer(model, payload) if tokenizer else None
    if tokenizer and actual is not None and actual < effective < actual + output_budget:
        # Prompt fits exactly-counted; clamp the output budget (see
        # _check_context_window) instead of compacting the conversation.
        CONTEXT_USAGE.labels(model=metric_model or model).observe(actual / effective)
        return _with_output_budget(payload, effective - actual)
    if tokenizer and actual is not None and actual + output_budget > effective:
        _candidate_result = _compact_payload_with_estimate(payload, effective, output_budget)
        candidate = _candidate_result[0] if _candidate_result is not None else None
        if candidate is not None:
            verified = await tokenizer(model, candidate)
            if verified is not None and verified + output_budget <= effective:
                CONTEXT_USAGE.labels(model=metric_model or model).observe(
                    (verified + output_budget) / effective
                )
                return _with_output_budget(candidate, output_budget)
    # A heuristic must not re-admit a prompt the engine's tokenizer rejected;
    # when no exact count is available, the heuristic is still the best signal.
    return _check_context_window(
        payload,
        actual_prompt_tokens=actual,
        estimated_prompt_tokens=estimated,
        allow_compaction=actual is None,
        metric_model=metric_model,
        route_context_length=route_context_length,
    )


# Conservative budget: real tokenizers can exceed the bytes/3 rough estimate,
# and llama.cpp embedding rejects inputs larger than the physical batch
# (ubatch-size). 256 keeps chunks safely under common ubatch limits (512).
EMBEDDING_CHUNK_TOKEN_BUDGET = 256


def rough_token_estimate(text: str) -> int:
    """Cheap per-text token estimate for chunking boundaries (not admission)."""
    return max(1, (len(text.encode("utf-8")) + 2) // 3)


def split_embedding_chunks(text: str, budget: int = EMBEDDING_CHUNK_TOKEN_BUDGET) -> list[str]:
    """Split long embedding inputs into <=budget-token chunks (word-boundary).

    Embedding models cap single-input tokens (nomic: 2048); documents longer
    than that are embedded per chunk and mean-pooled by the caller.
    """
    if rough_token_estimate(text) <= budget:
        return [text]
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for word in text.split():
        word_tokens = rough_token_estimate(word)
        if current and current_tokens + word_tokens > budget:
            chunks.append(" ".join(current))
            current = []
            current_tokens = 0
        # A single over-budget word is hard-split by UTF-8 bytes (~3 bytes/token).
        while word_tokens > budget:
            byte_budget = max(3, budget * 3)
            encoded = word.encode("utf-8")
            piece_bytes = encoded[:byte_budget]
            piece = piece_bytes.decode("utf-8", errors="ignore") or word[:1]
            if not piece or piece == word:
                cut = max(1, len(word) // 2)
                piece = word[:cut]
            chunks.append(piece)
            word = word[len(piece) :]
            word_tokens = rough_token_estimate(word) if word else 0
        if word:
            current.append(word)
            current_tokens += word_tokens
    if current:
        chunks.append(" ".join(current))
    return chunks or [text]
