from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

from fastapi import Header, Request
from fastapi.responses import JSONResponse, StreamingResponse
from jarvis_core import (
    format_sse_frame,
)
from starlette.background import BackgroundTask

from inference import frontier

# Protocol v1 is required by the pinned Core release; these aliases keep the
from inference.api._common import (
    UNSUPPORTED_CHAT_PARAMS,
    _accepts_kwarg,
    _attribution,
    _attribution_headers,
    _await_until_disconnect,
    _ClientDisconnected,
    _correlation_id,
    _error_headers,
    _error_response,
    _record_attribution,
    _request_id,
    _request_source,
    _safe_attribution,
    _trace_headers,
    logger,
    router,
)
from inference.api.auth import _auth, _bearer
from inference.api.streaming import (
    _apply_think_strip,
    _chat_frontier,
    _EmptyThinkFilter,
    _frontier_output_problems,
    _has_structured_output,
    _repair_messages,
    _sanitize_structured_output,
    _stream_content_chunk,
    _strip_empty_think,
)
from inference.config import settings
from inference.errors import InferenceError
from inference.models import model_manager
from inference.runs import arecord_run
from inference.scheduler import StreamLease, _aclose_quietly, scheduler
from inference.schemas import ChatCompletionRequest


def _merge_tool_call_deltas(accumulated: list[object], incoming: list[object]) -> list[object]:
    """Merge fragmented OpenAI tool-call deltas by index.

    Streamed tool calls arrive split across chunks (id/name once, arguments in
    fragments). Assigning the latest fragment discarded everything before it.
    """
    for call in incoming:
        if not isinstance(call, dict):
            continue
        index = call.get("index")
        existing = next(
            (item for item in accumulated if isinstance(item, dict) and item.get("index") == index),
            None,
        )
        if existing is None:
            accumulated.append(call)
            continue
        function = call.get("function")
        if isinstance(function, dict):
            target = existing.setdefault("function", {})
            if isinstance(target, dict):
                fragment = function.get("arguments")
                if isinstance(fragment, str):
                    target["arguments"] = str(target.get("arguments") or "") + fragment
                for key, value in function.items():
                    if key != "arguments" and value is not None:
                        target[key] = value
        for key, value in call.items():
            if key not in {"function", "index"} and value is not None:
                existing[key] = value
    return accumulated


def _normalize_ollama_tool_calls(tool_calls: list[object], request_id: str) -> list[dict]:
    normalized: list[dict] = []
    for position, call in enumerate(tool_calls):
        if not isinstance(call, dict):
            continue
        function = call.get("function")
        function = function if isinstance(function, dict) else {}
        arguments = function.get("arguments", {})
        normalized.append(
            {
                "index": position,
                "id": call.get("id") or f"{request_id}-call-{position}",
                "type": "function",
                "function": {
                    "name": str(function.get("name") or ""),
                    "arguments": (
                        arguments
                        if isinstance(arguments, str)
                        else json.dumps(arguments, ensure_ascii=False)
                    ),
                },
            }
        )
    return normalized


@router.post("/v1/chat/completions")
async def chat(
    payload: ChatCompletionRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> object:
    await _auth(_bearer(authorization), request)
    request_id = _request_id(request)
    correlation_id = _correlation_id(request)
    trace_headers = {
        **_trace_headers(request_id, correlation_id, request),
        **_attribution_headers(request),
    }
    body = payload.model_dump(exclude_none=True)
    # Optional profile/role/workload routing (additive). Explicit model wins.
    from inference.profiles import apply_profile_guardrails
    from inference.routing import resolve_model_for_request, resolve_profile_for_request

    original_model = body.get("model")
    requested_profile = body.get("profile")
    resolved_model, routing_policy, resolved_role, resolved_workload = resolve_model_for_request(
        model=original_model,
        role=body.get("model_role") or body.get("role"),
        workload=body.get("workload"),
        policy=body.get("routing_policy") or body.get("policy"),
        profile=requested_profile if isinstance(requested_profile, str) else None,
    )
    selected_profile = resolve_profile_for_request(
        model=original_model if isinstance(original_model, str) else None,
        profile=requested_profile if isinstance(requested_profile, str) else None,
        workload=resolved_workload,
    )
    body["model"] = resolved_model or settings.default_model
    if selected_profile is not None:
        body = apply_profile_guardrails(selected_profile, body)
        body["__jarvis_profile"] = selected_profile.name
    body.pop("model_role", None)
    body.pop("routing_policy", None)
    body.pop("workload", None)
    body.pop("profile", None)
    # Preserve legacy field name 'policy' only if it wasn't meant for routing; keep harmless.
    request.state.routing_policy = routing_policy
    request.state.model_role = resolved_role
    request.state.workload = resolved_workload
    request.state.profile = selected_profile.name if selected_profile is not None else None
    # `developer` is an OpenAI alias for `system`; normalize to `system` so
    # backends whose chat template only knows `system` accept it.
    for _msg in body.get("messages") or []:
        if isinstance(_msg, dict) and _msg.get("role") == "developer":
            _msg["role"] = "system"
    # num_ctx is configured at process launch; silently clamp out-of-range values
    # rather than forwarding them to the backend (which would reject mid-generation).
    if body.get("num_ctx") is not None and body["num_ctx"] <= 0:
        body.pop("num_ctx", None)
    # n is capped at 16 per OpenAI compatibility; clamp larger values.
    if body.get("n") is not None:
        requested_n = body["n"]
        if isinstance(requested_n, bool):
            body.pop("n", None)
        elif isinstance(requested_n, int) and requested_n > 16:
            body["n"] = 16
    # logit_bias must be a dict of token_id -> bias; clamp out-of-range values.
    if body.get("logit_bias") is not None:
        if not isinstance(body["logit_bias"], dict):
            body.pop("logit_bias", None)
        else:
            clamped = {}
            for k, v in body["logit_bias"].items():
                try:
                    v = max(-100, min(100, float(v)))
                    clamped[k] = v
                except (ValueError, TypeError):
                    pass
            if clamped:
                body["logit_bias"] = clamped
            else:
                body.pop("logit_bias", None)
    try:
        model_manager.validate_chat(str(body["model"]))
    except InferenceError as exc:
        return _error_response(exc, request_id, correlation_id, request)
    # Enforce routing policy/privacy on the resolved model (defense in depth).
    routing_policy = getattr(request.state, "routing_policy", "local_first")
    if routing_policy in {"local_only", "hosted_only"}:
        from inference.routing import is_local_provider_type

        reg = scheduler.registry
        if reg is not None:
            route = reg.route(str(body["model"]))
            runtime = reg.provider(route.provider) if route is not None else None
            if runtime is not None:
                local = is_local_provider_type(runtime.config.type)
                if routing_policy == "local_only" and not local:
                    return _error_response(
                        InferenceError(
                            "POLICY_VIOLATION",
                            "local_only policy forbids hosted providers",
                            False,
                            403,
                        ),
                        request_id,
                        correlation_id,
                        request,
                    )
                if routing_policy == "hosted_only" and local:
                    return _error_response(
                        InferenceError(
                            "POLICY_VIOLATION",
                            "hosted_only policy forbids local providers",
                            False,
                            403,
                        ),
                        request_id,
                        correlation_id,
                        request,
                    )
    # Record attribution only after the request is known-valid, and with a
    # bounded/sanitized model label (no unbounded Prometheus cardinality).
    _record_attribution(request, str(body["model"]))
    # Honest rejection for tolerated-but-unimplemented parameters (GW-11):
    # silently dropping them makes clients believe their settings took effect.
    unsupported = sorted(set(body).intersection(UNSUPPORTED_CHAT_PARAMS))
    if unsupported:
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "code": "UNSUPPORTED_PARAMETER",
                    "message": (
                        "parameters not supported by this gateway: " + ", ".join(unsupported)
                    ),
                    "retryable": False,
                    "request_id": request_id,
                }
            },
            headers={
                **_error_headers(request_id, correlation_id=correlation_id, request=request),
                **_attribution_headers(request),
            },
        )
    # Frontier structured outputs: normalize + validate response_format.
    try:
        normalized_rf = frontier.normalize_response_format(body.get("response_format"))
    except InferenceError as exc:
        return _error_response(exc, request_id, correlation_id, request)
    if normalized_rf is not None:
        body["response_format"] = normalized_rf
    else:
        body.pop("response_format", None)
    # `grammar` (GBNF) passthrough for llama.cpp; cannot combine with json_schema.
    if body.get("grammar") and normalized_rf and normalized_rf.get("type") == "json_schema":
        return _error_response(
            InferenceError(
                "UNSUPPORTED_PARAMETER",
                "grammar cannot be combined with response_format json_schema",
                False,
                400,
            ),
            request_id,
            correlation_id,
            request,
        )
    # Frontier tool_choice: none/auto/required/forced-function + narrowing.
    try:
        eff_tools, eff_choice, _forced = frontier.normalize_tool_choice(
            body.get("tool_choice"), body.get("tools")
        )
    except InferenceError as exc:
        return _error_response(exc, request_id, correlation_id, request)
    requested_tool_choice = body.get("tool_choice")
    if eff_tools:
        body["tools"] = eff_tools
    else:
        body.pop("tools", None)
    if eff_choice is not None and eff_tools:
        body["tool_choice"] = eff_choice
    else:
        body.pop("tool_choice", None)
        if (
            isinstance(requested_tool_choice, str)
            and requested_tool_choice.strip().lower() == "none"
        ):
            body["__jarvis_tool_choice_none"] = True
    # Reasoning controls.
    try:
        body = frontier.normalize_reasoning(body)
    except InferenceError as exc:
        return _error_response(exc, request_id, correlation_id, request)
    if payload.stream:
        try:
            _stream_kwargs: dict[str, object] = {
                "tenant": _safe_attribution(getattr(request.state, "tenant", None))
                or _attribution(request)[0],
                "actor": _attribution(request)[1],
            }
            if _accepts_kwarg(scheduler.prepare_stream, "source"):
                _stream_kwargs["source"] = _request_source(request)
            if _accepts_kwarg(scheduler.prepare_stream, "allow_fallback"):
                # local_only/hosted_only must hold for the whole request,
                # including fallback replay — not just the primary route.
                _stream_kwargs["allow_fallback"] = routing_policy not in {
                    "local_only",
                    "hosted_only",
                }
            lease = await _await_until_disconnect(
                request,
                scheduler.prepare_stream(
                    body,
                    request_id=request_id,
                    **_stream_kwargs,  # type: ignore[arg-type]
                ),
            )
        except _ClientDisconnected:
            return JSONResponse(
                status_code=499,
                content={
                    "error": {
                        "code": "CLIENT_DISCONNECTED",
                        "message": "client disconnected; request cancelled",
                        "retryable": False,
                        "request_id": request_id,
                    }
                },
                headers=trace_headers,
            )
        except InferenceError as exc:
            return _error_response(exc, request_id, correlation_id, request)
        started = time.perf_counter()
        tenant = (
            _safe_attribution(getattr(request.state, "tenant", None)) or _attribution(request)[0]
        )
        actor = _attribution(request)[1]
        source = _request_source(request)

        async def _recorded_stream():
            status = "succeeded"
            error_code = None
            try:
                async for chunk in _stream(body, request_id, lease, correlation_id):
                    yield chunk
            except _ClientDisconnected:
                status = "cancelled"
                raise
            except InferenceError as exc:
                status = (
                    "timeout"
                    if exc.code
                    in {
                        "TIMEOUT",
                        "MODEL_TIMEOUT",
                        "STREAM_TIMEOUT",
                        "QUEUE_TIMEOUT",
                    }
                    else "error"
                )
                error_code = exc.code
                raise
            except asyncio.CancelledError:
                status = "cancelled"
                raise
            except Exception:
                status = "error"
                raise
            finally:
                # Successful streams are recorded once by the scheduler (with
                # token/timing detail). Only failure/cancel paths are recorded
                # here so one request never produces duplicate run rows.
                if status == "succeeded" and lease.terminal_status:
                    status = lease.terminal_status
                    error_code = lease.error_code
                if status != "succeeded":
                    try:
                        await arecord_run(
                            {
                                "run_id": request_id,
                                "request_id": request_id,
                                "model": str(body.get("model") or "unknown"),
                                "provider": getattr(lease, "provider", "") or "",
                                "status": status,
                                "kind": "chat",
                                "stream": True,
                                "latency_ms": int((time.perf_counter() - started) * 1000),
                                "source": source,
                                "tenant": tenant,
                                "actor": actor,
                                "error_code": error_code,
                            }
                        )
                    except Exception:
                        pass

        return StreamingResponse(
            _recorded_stream(),
            media_type="text/event-stream",
            headers={
                **trace_headers,
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
            background=BackgroundTask(scheduler.release_stream, lease),
        )
    started = time.perf_counter()
    tenant = _safe_attribution(getattr(request.state, "tenant", None)) or _attribution(request)[0]
    actor = _attribution(request)[1]
    source = _request_source(request)
    try:
        result = await _await_until_disconnect(
            request,
            _chat_frontier(
                body,
                request_id=request_id,
                tenant=_safe_attribution(getattr(request.state, "tenant", None)) or tenant,
                actor=actor,
                source=source,
                allow_fallback=routing_policy not in {"local_only", "hosted_only"},
            ),
        )
    except _ClientDisconnected:
        await arecord_run(
            {
                "request_id": request_id,
                "model": str(body.get("model") or "unknown"),
                "provider": "",
                "status": "cancelled",
                "kind": "chat",
                "stream": False,
                "latency_ms": int((time.perf_counter() - started) * 1000),
                "source": source,
                "tenant": tenant,
                "actor": actor,
            }
        )
        return JSONResponse(
            status_code=499,
            content={
                "error": {
                    "code": "CLIENT_DISCONNECTED",
                    "message": "client disconnected; request cancelled",
                    "retryable": False,
                    "request_id": request_id,
                }
            },
            headers=trace_headers,
        )
    except InferenceError as exc:
        await arecord_run(
            {
                "request_id": request_id,
                "model": str(body.get("model") or "unknown"),
                "provider": "",
                "status": "timeout"
                if exc.code
                in {
                    "TIMEOUT",
                    "MODEL_TIMEOUT",
                    "EMBEDDING_TIMEOUT",
                    "QUEUE_TIMEOUT",
                    "STREAM_TIMEOUT",
                }
                else "error",
                "kind": "chat",
                "stream": False,
                "latency_ms": int((time.perf_counter() - started) * 1000),
                "source": source,
                "tenant": tenant,
                "actor": actor,
                "error_code": exc.code,
                "error_message": str(exc)[:300],
            }
        )
        return _error_response(exc, request_id, correlation_id, request)
    result.pop("_inference", None)
    choices_obj = result.get("choices") or []
    choices = choices_obj if isinstance(choices_obj, list) else []
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            content = message.get("content")
            message["content"] = _strip_empty_think(content if isinstance(content, str) else "")
    result.setdefault("id", request_id)
    result.setdefault("created", int(time.time()))
    result.setdefault("object", "chat.completion")
    result.setdefault("choices", [])
    result.setdefault("usage", {})
    # Successful chat completions are recorded by the scheduler (provider,
    # token/timing detail); this handler records only error/cancel outcomes.
    return JSONResponse(content=result, headers=trace_headers)


async def _stream_structured_buffered(
    body: dict[str, object],
    request_id: str,
    lease: StreamLease,
    correlation_id: str | None = None,
) -> AsyncIterator[str]:
    """Buffered streaming for structured output.

    Inherent limitation of SSE streaming: once invalid partial chunks are
    emitted they cannot be retracted. For structured-output requests we buffer
    content, validate + one self-repair at the end, and only then emit a single
    validated content chunk + [DONE]. Non-content streaming is preserved for
    non-structured requests (`_stream`). This sacrifices token-by-token
    streaming for structured output in exchange for never sending invalid
    structured output to the client.
    """
    model = str(body["model"])
    backend = lease.backend or scheduler.backend
    protocol = lease.protocol or ("ollama" if backend.name == "ollama" else "openai")
    think_filter = _EmptyThinkFilter()
    stream_options = body.get("stream_options")
    include_usage = bool(isinstance(stream_options, dict) and stream_options.get("include_usage"))
    content_parts: list[str] = []
    tool_calls: list[object] = []
    finish_reason: str | None = None
    usage: dict[str, object] | None = None
    stream = None
    try:
        stream = await scheduler.stream(body, request_id=request_id, lease=lease)
        async for line in stream:
            if protocol == "ollama":
                data = getattr(line, "event", None)
                if not isinstance(data, dict):
                    try:
                        sse_decoder = getattr(backend, "sse_data", None)
                        if not callable(sse_decoder):
                            continue
                        data = sse_decoder(line)
                    except (json.JSONDecodeError, TypeError, ValueError):
                        continue
                message = data.get("message") or {}
                if isinstance(message, dict):
                    c = message.get("content")
                    if isinstance(c, str):
                        filtered = think_filter.feed(c)
                        if filtered:
                            content_parts.append(filtered)
                    if message.get("tool_calls"):
                        tool_calls = _normalize_ollama_tool_calls(message["tool_calls"], request_id)
                if data.get("done"):
                    finish_reason = "tool_calls" if tool_calls else data.get("done_reason", "stop")
                    if data.get("eval_count") is not None:
                        usage = {
                            "prompt_tokens": int(data.get("prompt_eval_count") or 0),
                            "completion_tokens": int(data.get("eval_count") or 0),
                            "total_tokens": int(data.get("prompt_eval_count") or 0)
                            + int(data.get("eval_count") or 0),
                        }
            else:
                stripped = line.strip()
                if stripped == "[DONE]":
                    # `continue` (not break) so the scheduler `_stream_prepared`
                    # generator finishes and records `route.circuit.success()`.
                    continue
                event = getattr(line, "event", None)
                if not isinstance(event, dict):
                    try:
                        event = json.loads(stripped)
                    except (TypeError, ValueError):
                        event = None
                if isinstance(event, dict):
                    for choice in event.get("choices") or []:
                        if not isinstance(choice, dict):
                            continue
                        delta = choice.get("delta")
                        if isinstance(delta, dict):
                            c = delta.get("content")
                            if isinstance(c, str):
                                filtered = think_filter.feed(c)
                                if filtered:
                                    content_parts.append(filtered)
                            if delta.get("tool_calls"):
                                tool_calls = _merge_tool_call_deltas(
                                    tool_calls, delta["tool_calls"]
                                )
                        fr = choice.get("finish_reason")
                        if fr:
                            finish_reason = fr
                    eu = event.get("usage")
                    if isinstance(eu, dict) and eu:
                        usage = eu
    except InferenceError as exc:
        lease.terminal_status = (
            "timeout"
            if exc.code in {"TIMEOUT", "MODEL_TIMEOUT", "STREAM_TIMEOUT", "QUEUE_TIMEOUT"}
            else "error"
        )
        lease.error_code = exc.code
        error_event = {
            "error": {
                "code": exc.code,
                "message": exc.message,
                "retryable": exc.retryable,
                "request_id": request_id,
                **({"correlation_id": correlation_id} if correlation_id else {}),
            }
        }
        yield format_sse_frame(json.dumps(error_event))
        yield format_sse_frame("[DONE]")
        return
    finally:
        await _aclose_quietly(stream)
    # flush think filter tail
    tail = think_filter.flush()
    if tail:
        content_parts.append(tail)
    full_content = "".join(content_parts)
    # Build a synthetic non-streaming result for validation/repair.
    result_message: dict[str, object] = {"role": "assistant", "content": full_content}
    if tool_calls:
        result_message["tool_calls"] = tool_calls
    result: dict[str, object] = {
        "id": request_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {"index": 0, "message": result_message, "finish_reason": finish_reason or "stop"}
        ],
    }
    if usage is not None:
        result["usage"] = usage
    _apply_think_strip(result)  # type: ignore[arg-type]
    _sanitize_structured_output(body, result)  # type: ignore[arg-type]
    problems = _frontier_output_problems(body, result)  # type: ignore[arg-type]
    out_content = full_content
    out_tool_calls = tool_calls
    out_finish = finish_reason or "stop"
    strict_profile = bool(body.get("__jarvis_profile"))
    remaining_problems = list(problems)
    if problems:
        # Single self-retry for structured output (buffered streaming).
        # NOT gated on include_usage: SDK clients routinely request usage,
        # and skipping repair shipped invalid JSON to exactly those clients.
        repair_body = dict(body)
        msgs_obj = repair_body.get("messages") or []
        msgs = list(msgs_obj) if isinstance(msgs_obj, (list, tuple)) else []
        instruction = frontier.structured_output_repair_instruction(body, problems)  # type: ignore[arg-type]
        if instruction:
            repair_body["messages"] = _repair_messages(
                msgs,
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": full_content,
                                **({"tool_calls": tool_calls} if tool_calls else {}),
                            }
                        }
                    ]
                },
                instruction,
            )
            repair_body.pop("request_id", None)
            repair_body.pop("stream_options", None)
            repair_body["stream"] = False
            try:
                _repair_kwargs: dict[str, Any] = {}
                if _accepts_kwarg(scheduler.chat, "source"):
                    _repair_kwargs["source"] = lease.source
                if _accepts_kwarg(scheduler.chat, "tenant"):
                    _repair_kwargs["tenant"] = lease.tenant
                if _accepts_kwarg(scheduler.chat, "actor"):
                    _repair_kwargs["actor"] = lease.actor
                if _accepts_kwarg(scheduler.chat, "allow_fallback"):
                    _repair_kwargs["allow_fallback"] = lease.allow_fallback
                retried = await scheduler.chat(
                    repair_body,
                    request_id=f"{request_id}-repair",
                    **_repair_kwargs,
                )
                _apply_think_strip(retried)
                _sanitize_structured_output(body, retried)
                retried_problems = _frontier_output_problems(body, retried)  # type: ignore[arg-type]
                if retried_problems:
                    remaining_problems = list(retried_problems)
                else:
                    remaining_problems = []
                if not retried_problems or (
                    not strict_profile and len(retried_problems) < len(problems)
                ):
                    rchoices = retried.get("choices") or []  # type: ignore[union-attr]
                    repaired_content = ""
                    repaired_tools: list[object] = []
                    repaired_finish = "stop"
                    if rchoices and isinstance(rchoices[0], dict):
                        rmsg = rchoices[0].get("message") or {}
                        if isinstance(rmsg, dict):
                            rc = rmsg.get("content")
                            repaired_content = rc if isinstance(rc, str) else ""
                            rtools = rmsg.get("tool_calls")
                            repaired_tools = rtools if isinstance(rtools, list) else []
                        repaired_finish = rchoices[0].get("finish_reason") or (
                            "tool_calls" if repaired_tools else "stop"
                        )
                    out_content = repaired_content
                    out_tool_calls = repaired_tools
                    out_finish = str(repaired_finish)
                    ru = retried.get("usage")
                    if isinstance(ru, dict) and ru:
                        usage = ru
            except InferenceError:
                pass
    if strict_profile and remaining_problems:
        code = "STRUCTURED_OUTPUT_INVALID"
        lease.terminal_status = "error"
        lease.error_code = code
        yield format_sse_frame(
            json.dumps(
                {
                    "error": {
                        "code": code,
                        "message": "model response failed validation after repair: "
                        + "; ".join(remaining_problems[:8]),
                        "retryable": False,
                        "request_id": request_id,
                        **({"correlation_id": correlation_id} if correlation_id else {}),
                    }
                }
            )
        )
        yield format_sse_frame("[DONE]")
        return
    # Emit: role chunk, content chunk(s), finish chunk, optional usage, [DONE].
    yield format_sse_frame(
        json.dumps(
            {
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
        )
    )
    if out_content:
        yield format_sse_frame(json.dumps(_stream_content_chunk(request_id, model, out_content)))
    if out_tool_calls:
        yield format_sse_frame(
            json.dumps(
                {
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [
                        {"index": 0, "delta": {"tool_calls": out_tool_calls}, "finish_reason": None}
                    ],
                }
            )
        )
    yield format_sse_frame(
        json.dumps(
            {
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": out_finish}],
            }
        )
    )
    if usage is not None and include_usage:
        yield format_sse_frame(
            json.dumps(
                {
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [],
                    "usage": usage,
                }
            )
        )
    elif usage is not None and not include_usage:
        pass
    yield format_sse_frame("[DONE]")


async def _stream(
    body: dict[str, object],
    request_id: str,
    lease: StreamLease,
    correlation_id: str | None = None,
) -> AsyncIterator[str]:
    # Structured output: use buffered streaming so invalid chunks are never
    # sent; validate + one self-repair before emitting. See `_stream_structured_buffered`.
    if _has_structured_output(body):
        async for _s in _stream_structured_buffered(body, request_id, lease, correlation_id):
            yield _s
        return
    model = str(body["model"])
    backend = lease.backend or scheduler.backend
    protocol = lease.protocol or ("ollama" if backend.name == "ollama" else "openai")
    think_filter = _EmptyThinkFilter()
    # OpenAI streaming semantics (GW-4a): when the client asks for usage via
    # stream_options.include_usage, the usage object ships in a final
    # usage-only chunk with empty choices — not inside the content chunk.
    stream_options = body.get("stream_options")
    include_usage = bool(isinstance(stream_options, dict) and stream_options.get("include_usage"))
    # Structured output tracking for streaming repair
    structured_requested = _has_structured_output(body)
    accumulated_content: list[str] = []
    _done_seen = False
    # _EmptyThinkFilter holds back a possible partial `<think>` tag; its
    # trailing buffered text must be emitted BEFORE the terminal
    # finish_reason chunk (OpenAI ordering), not after it. Track that we
    # flushed so `[DONE]` does not re-emit it.
    _flushed_before_finish = False
    stream = None
    try:
        stream = await scheduler.stream(body, request_id=request_id, lease=lease)
        async for line in stream:
            if protocol == "ollama":
                # The scheduler already decoded this line for metering. Reuse
                # that event instead of parsing every token twice.
                data = getattr(line, "event", None)
                if not isinstance(data, dict):
                    try:
                        sse_decoder = getattr(backend, "sse_data", None)
                        if not callable(sse_decoder):
                            continue
                        data = sse_decoder(line)
                    except (json.JSONDecodeError, TypeError, ValueError) as exc:
                        # A malformed backend line must not abort an otherwise
                        # healthy stream; skip it and keep reading (GW-4a).
                        logger.warning(
                            "skipping malformed backend SSE line (request %s): %s",
                            request_id,
                            exc,
                        )
                        continue
                message = data.get("message") or {}
                # Same empty-think stripping as the OpenAI branch: Ollama
                # streams leaked verbatim `<think></think>` prefixes.
                _raw_content = message.get("content", "")
                _filtered_content = (
                    think_filter.feed(_raw_content)
                    if isinstance(_raw_content, str)
                    else _raw_content
                )
                delta: dict[str, object] = {"content": _filtered_content}
                if message.get("role"):
                    delta["role"] = message["role"]
                if message.get("thinking"):
                    delta["reasoning_content"] = message["thinking"]
                _acc_content = delta.get("content")
                accumulated_content.append(_acc_content if isinstance(_acc_content, str) else "")
                if message.get("tool_calls"):
                    # Ollama streams complete tool_calls objects; OpenAI-SDK
                    # stream parsers expect indexed deltas (GW-8).
                    delta["tool_calls"] = _normalize_ollama_tool_calls(
                        message["tool_calls"], request_id
                    )
                finish_reason: str | None = None
                usage = None
                if data.get("done"):
                    tail = think_filter.flush()
                    if tail:
                        delta["content"] = str(delta.get("content") or "") + tail
                        accumulated_content.append(tail)
                    # Map Ollama's done_reason exactly like the non-streaming
                    # response path, so tool calls finish as tool_calls.
                    finish_reason = (
                        "tool_calls"
                        if message.get("tool_calls")
                        else data.get("done_reason", "stop")
                    )
                    if data.get("eval_count") is not None:
                        usage = {
                            "prompt_tokens": int(data.get("prompt_eval_count") or 0),
                            "completion_tokens": int(data.get("eval_count") or 0),
                            "total_tokens": int(data.get("prompt_eval_count") or 0)
                            + int(data.get("eval_count") or 0),
                        }
                chunk = {
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta,
                            "finish_reason": finish_reason,
                        }
                    ],
                }
                if usage is not None and not include_usage:
                    chunk["usage"] = usage
                yield format_sse_frame(json.dumps(chunk))
                if usage is not None and include_usage:
                    usage_chunk = {
                        "id": request_id,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": model,
                        "choices": [],
                        "usage": usage,
                    }
                    yield format_sse_frame(json.dumps(usage_chunk))
            else:
                # OpenAI-format providers stream chunks, including their own
                # terminal `data: [DONE]` sentinel; only append the gateway
                # sentinel when the backend did not send one (GW-21).
                stripped = line.strip()
                if stripped == "[DONE]":
                    _done_seen = True
                    # Safety net: if no finish_reason chunk preceded [DONE],
                    # flush any buffered tail BEFORE the terminal sentinel so
                    # content is never emitted after the stream closes.
                    if not _flushed_before_finish:
                        tail = think_filter.flush()
                        if tail:
                            chunk = _stream_content_chunk(request_id, model, tail)
                            yield format_sse_frame(json.dumps(chunk))
                        _flushed_before_finish = True
                    yield f"data: {line}\n\n"
                    continue
                event_raw = getattr(line, "event", None)
                if not isinstance(event_raw, dict):
                    try:
                        event_raw = json.loads(stripped)
                    except (TypeError, ValueError):
                        event_raw = None
                if isinstance(event_raw, dict):
                    event = dict(event_raw)
                    changed = False
                    choices_obj = event.get("choices") or []
                    choices = choices_obj if isinstance(choices_obj, list) else []
                    for choice in choices:
                        if not isinstance(choice, dict):
                            continue
                        delta_value = choice.get("delta")
                        if isinstance(delta_value, dict):
                            original_content = delta_value.get("content")
                            if isinstance(original_content, str):
                                filtered = think_filter.feed(original_content)
                                if filtered != original_content:
                                    delta_out = dict(delta_value)
                                    delta_out["content"] = filtered
                                    choice["delta"] = delta_out
                                    changed = True
                    # Accumulate content for structured output validation
                    if structured_requested:
                        for choice in choices:
                            if isinstance(choice, dict):
                                delta_value = choice.get("delta")
                                if isinstance(delta_value, dict):
                                    original_content = delta_value.get("content")
                                    if isinstance(original_content, str):
                                        accumulated_content.append(original_content)
                    if event.get("model") not in {None, model}:
                        # Never leak an upstream provider alias back to clients.
                        event["model"] = model
                        changed = True
                    # Normalize chunk id to the gateway request id so every
                    # chunk in a stream shares one id (never leak upstream ids).
                    if event.get("id") != request_id:
                        event["id"] = request_id
                        changed = True
                    if changed:
                        line = json.dumps(event)
                        stripped = line
                has_finish = isinstance(event, dict) and any(
                    isinstance(choice, dict) and choice.get("finish_reason") is not None
                    for choice in (event.get("choices") or [])
                )
                if not include_usage and '"usage"' in stripped:
                    # The backend is always asked for a usage chunk so the
                    # gateway can meter tokens. Clients that did not set
                    # stream_options.include_usage must not receive the
                    # usage-only chunk (OpenAI contract).
                    if isinstance(event, dict) and event.get("usage"):
                        _choices = event.get("choices") or []
                        _empty_usage_chunk = all(
                            isinstance(c, dict)
                            and not (c.get("delta") or {}).get("content")
                            and not (c.get("delta") or {}).get("tool_calls")
                            and c.get("finish_reason") is None
                            for c in _choices
                        )
                        if _empty_usage_chunk:
                            continue
                if has_finish and not _flushed_before_finish:
                    # Emit any buffered filter tail BEFORE finish_reason so
                    # content is never ordered after the terminal chunk.
                    tail = think_filter.flush()
                    if tail:
                        chunk = _stream_content_chunk(request_id, model, tail)
                        yield format_sse_frame(json.dumps(chunk))
                    _flushed_before_finish = True
                yield f"data: {line}\n\n"
    except InferenceError as exc:
        # Once SSE headers are committed, communicate backend failures as an
        # OpenAI-compatible error event rather than abruptly truncating the stream.
        lease.terminal_status = (
            "timeout"
            if exc.code in {"TIMEOUT", "MODEL_TIMEOUT", "STREAM_TIMEOUT", "QUEUE_TIMEOUT"}
            else "error"
        )
        lease.error_code = exc.code
        error_event = {
            "error": {
                "code": exc.code,
                "message": exc.message,
                "retryable": exc.retryable,
                "request_id": request_id,
                **({"correlation_id": correlation_id} if correlation_id else {}),
            }
        }
        yield format_sse_frame(json.dumps(error_event))
        yield format_sse_frame("[DONE]")
        return
    finally:
        await _aclose_quietly(stream)
    if not structured_requested and not _done_seen:
        yield format_sse_frame("[DONE]")
