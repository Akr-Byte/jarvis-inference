"""Frontier-level request shaping and output guarantees.

Small, dependency-free helpers that raise the jarvis-inference API surface to
frontier-model behaviour:

* structured outputs (``response_format``: ``json_object`` / ``json_schema``,
  plus GBNF ``grammar``) with schema validation and a single self-repair retry;
* ``tool_choice`` enforcement (``auto`` / ``none`` / ``required`` /
  ``{type: "function", function: {name}}``) with ``parallel_tool_calls``;
* tool-call schema validation against each tool's ``function.parameters``;
* a minimal JSON-Schema validator (no external ``jsonschema`` dependency);
* ``reasoning_effort`` / ``think`` normalization.

Everything returns plain dicts/payloads; callers forward them to the backend.
Errors are ``InferenceError`` with ``retryable=False`` and HTTP 400.
"""

from __future__ import annotations

import contextvars
import json
import math
import re
from typing import Any

from .errors import InferenceError

# --- JSON Schema (minimal, sufficient subset) -------------------------------

_SCALAR_TYPES = {"string", "number", "integer", "boolean", "object", "array", "null"}


_SCHEMA_BUDGET: contextvars.ContextVar[list[int] | None] = contextvars.ContextVar(
    "schema_budget", default=None
)


def _type_ok(instance: Any, tname: str) -> bool:
    if tname == "string":
        return isinstance(instance, str)
    if tname == "number":
        return isinstance(instance, (int, float)) and not isinstance(instance, bool)
    if tname == "integer":
        return isinstance(instance, int) and not isinstance(instance, bool)
    if tname == "boolean":
        return isinstance(instance, bool)
    if tname == "object":
        return isinstance(instance, dict)
    if tname == "array":
        return isinstance(instance, list)
    if tname == "null":
        return instance is None
    return True


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _json_equal(left: Any, right: Any) -> bool:
    """JSON equality: booleans are distinct from numbers (True != 1)."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if not (math.isfinite(left) and math.isfinite(right)):
            return False
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    return left == right


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if isinstance(value, bool):
            return default
        if isinstance(value, (int, float)) and math.isfinite(value):
            return int(value)
        return int(str(value))
    except (ValueError, TypeError, OverflowError):
        return default


def _reject_nonfinite(_value: Any) -> Any:
    raise ValueError("non-finite JSON constant")


def validate_json_schema(
    schema: Any, instance: Any, *, _path: str = "$", _root: Any = None
) -> list[str]:
    """Bounded validation: total node visits per top-level call are capped so
    cyclic `$ref`s and exponential anyOf/oneOf DAGs terminate with a problem
    instead of recursing forever / burning unbounded CPU on the event loop."""
    budget = _SCHEMA_BUDGET.get() if _SCHEMA_BUDGET is not None else None
    top = budget is None
    if top:
        token = _SCHEMA_BUDGET.set([10000])
        budget = _SCHEMA_BUDGET.get()
    assert budget is not None
    budget[0] -= 1
    if budget[0] < 0:
        if top:
            _SCHEMA_BUDGET.reset(token)
        return [f"{_path}: schema validation budget exceeded"]
    try:
        return _validate_json_schema_body(
            schema, instance, _path=_path, _root=schema if _root is None else _root
        )
    finally:
        if top:
            _SCHEMA_BUDGET.reset(token)


def _validate_json_schema_body(
    schema: Any, instance: Any, *, _path: str = "$", _root: Any = None
) -> list[str]:
    """Return a list of validation errors (empty == valid). Best-effort subset.

    Never raises on malformed schemas: invalid keyword types are ignored, and
    non-finite (NaN/Infinity) instance values are treated as invalid.
    """
    # Boolean schemas (draft-06+): `false` permits nothing, `true` permits all.
    if isinstance(schema, bool):
        return [] if schema else [f"{_path}: schema is false"]
    if not isinstance(schema, dict):
        return []
    errors: list[str] = []

    # `$ref` (local JSON-pointer only): `#/$defs/x`, `#/definitions/x`, `#/...`.
    # Pointers resolve against the document root, not the current subschema;
    # an unresolvable local ref is a schema error, not a silent pass.
    ref = schema.get("$ref")
    if isinstance(ref, str):
        if not ref.startswith("#/"):
            errors.append(f"{_path}: unsupported non-local $ref {ref!r}")
            return errors
        target = _resolve_local_ref(_root if _root is not None else schema, ref)
        if target is None:
            errors.append(f"{_path}: unresolvable $ref {ref!r}")
        else:
            errors.extend(validate_json_schema(target, instance, _path=_path, _root=_root))
        return errors

    # `not`: instance must NOT match the subschema.
    not_sub = schema.get("not")
    if isinstance(not_sub, (dict, bool)) and not validate_json_schema(
        not_sub, instance, _path=_path, _root=_root
    ):
        errors.append(f"{_path}: must not match 'not'")

    def _matches(opt: Any) -> bool:
        return not validate_json_schema(opt, instance, _path=_path, _root=_root)

    # `anyOf`: at least one; `oneOf`: exactly one; `allOf`: all. Apply siblings.
    any_of = schema.get("anyOf")
    if isinstance(any_of, list) and any_of and not any(_matches(o) for o in any_of):
        errors.append(f"{_path}: does not match anyOf")
    one_of = schema.get("oneOf")
    if isinstance(one_of, list) and one_of and sum(1 for o in one_of if _matches(o)) != 1:
        errors.append(f"{_path}: does not match exactly one oneOf")
    all_of = schema.get("allOf")
    if isinstance(all_of, list):
        for sub in all_of:
            errors.extend(validate_json_schema(sub, instance, _path=_path, _root=_root))

    if "const" in schema and not _json_equal(instance, schema["const"]):
        errors.append(f"{_path}: const mismatch")
    enum = schema.get("enum")
    if isinstance(enum, list) and not any(_json_equal(instance, e) for e in enum):
        errors.append(f"{_path}: not in enum")

    tname = schema.get("type")
    if tname:
        types = tname if isinstance(tname, list) else [tname]
        known = [t for t in types if isinstance(t, str)]
        if known and not any(_type_ok(instance, t) for t in known):
            errors.append(f"{_path}: expected type {'/'.join(known)}, got {_json_type(instance)}")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < _safe_int(schema["minLength"]):
            errors.append(f"{_path}: shorter than minLength")
        if "maxLength" in schema and len(instance) > _safe_int(schema["maxLength"]):
            errors.append(f"{_path}: longer than maxLength")
        pat = schema.get("pattern")
        if isinstance(pat, str):
            if len(pat) > 512:
                errors.append(f"{_path}: pattern is too complex")
            else:
                try:
                    if re.search(pat, instance) is None:
                        errors.append(f"{_path}: pattern mismatch")
                except re.error:
                    pass

    if _is_finite_number(instance):
        # Draft-04 boolean form: exclusiveMinimum:true makes `minimum`
        # exclusive (likewise exclusiveMaximum/maximum).
        if schema.get("exclusiveMinimum") is True and isinstance(
            schema.get("minimum"), (int, float)
        ):
            if instance <= schema["minimum"]:
                errors.append(f"{_path}: violates exclusiveMinimum")
        if schema.get("exclusiveMaximum") is True and isinstance(
            schema.get("maximum"), (int, float)
        ):
            if instance >= schema["maximum"]:
                errors.append(f"{_path}: violates exclusiveMaximum")
        for key, test in (
            ("minimum", lambda a, b: a < b),
            ("maximum", lambda a, b: a > b),
            ("exclusiveMinimum", lambda a, b: a <= b),
            ("exclusiveMaximum", lambda a, b: a >= b),
        ):
            bound = schema.get(key)
            if isinstance(bound, bool):
                continue
            if isinstance(bound, (int, float)) and math.isfinite(bound) and test(instance, bound):
                errors.append(f"{_path}: violates {key}")
        mult = schema.get("multipleOf")
        if (
            isinstance(mult, (int, float))
            and not isinstance(mult, bool)
            and mult
            and math.isfinite(mult)
        ):
            try:
                q = instance / mult
                if not math.isfinite(q) or not math.isclose(
                    q, round(q), rel_tol=1e-9, abs_tol=1e-9
                ):
                    errors.append(f"{_path}: not a multipleOf")
            except (OverflowError, ValueError):
                errors.append(f"{_path}: not a multipleOf")
    elif isinstance(instance, float) and not math.isfinite(instance):
        errors.append(f"{_path}: non-finite number not allowed")

    if isinstance(instance, dict):
        props = schema.get("properties")
        props = props if isinstance(props, dict) else {}
        required = schema.get("required")
        required = required if isinstance(required, list) else []
        for req in required:
            if req not in instance:
                errors.append(f"{_path}: missing required '{req}'")
        for key, subschema in props.items():
            if key in instance:
                errors.extend(
                    validate_json_schema(
                        subschema, instance[key], _path=f"{_path}.{key}", _root=_root
                    )
                )
        addl = schema.get("additionalProperties", True)
        if addl is False:
            for key in instance:
                if key not in props:
                    errors.append(f"{_path}: additional property '{key}' not allowed")
        elif isinstance(addl, (dict, bool)):
            for key in instance:
                if key not in props:
                    errors.extend(
                        validate_json_schema(
                            addl, instance[key], _path=f"{_path}.{key}", _root=_root
                        )
                    )

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < _safe_int(schema["minItems"]):
            errors.append(f"{_path}: fewer than minItems")
        if "maxItems" in schema and len(instance) > _safe_int(schema["maxItems"]):
            errors.append(f"{_path}: more than maxItems")
        if schema.get("uniqueItems") is True:
            seen = [json.dumps(x, sort_keys=True, default=str) for x in instance]
            if len(set(seen)) != len(seen):
                errors.append(f"{_path}: items not unique")
        item_schema = schema.get("items")
        if isinstance(item_schema, (dict, bool)):
            for idx, item in enumerate(instance):
                errors.extend(
                    validate_json_schema(item_schema, item, _path=f"{_path}[{idx}]", _root=_root)
                )
    return errors


def _resolve_local_ref(root: Any, ref: str) -> Any:
    """Resolve a local JSON-pointer `#/...` `$ref`, or return None."""
    if not isinstance(root, dict):
        return None
    node: Any = root
    for token in ref[2:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict) and token in node:
            node = node[token]
        else:
            return None
    return node


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _err(code: str, message: str, status: int = 400) -> InferenceError:
    return InferenceError(code, message, False, status)


# --- Structured outputs -----------------------------------------------------

STRUCTURED_OUTPUT_TYPES = frozenset({"text", "json_object", "json_schema"})


def _strict_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return True
    return str(value).strip().lower() not in {"false", "0", "no", "off", ""}


def normalize_response_format(value: Any) -> dict[str, Any] | None:
    """Validate ``response_format`` and return a normalized dict (or None).

    Maps OpenAI ``json_object`` / ``json_schema`` shapes; raises
    ``UNSUPPORTED_PARAMETER`` for anything the engine cannot honour.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise _err("UNSUPPORTED_PARAMETER", "response_format must be an object")
    rf_type = str(value.get("type") or "text").strip().lower() or "text"
    if rf_type not in STRUCTURED_OUTPUT_TYPES:
        raise _err(
            "UNSUPPORTED_PARAMETER",
            f"unsupported response_format.type '{rf_type}'; use one of "
            + ", ".join(sorted(STRUCTURED_OUTPUT_TYPES)),
        )
    if rf_type == "text":
        return {"type": "text"}
    if rf_type == "json_object":
        return {"type": "json_object"}
    json_schema = value.get("json_schema")
    if not isinstance(json_schema, dict):
        raise _err(
            "UNSUPPORTED_PARAMETER",
            "response_format.json_schema is required for type 'json_schema'",
        )
    schema = json_schema.get("schema")
    if not isinstance(schema, dict):
        raise _err(
            "UNSUPPORTED_PARAMETER",
            "response_format.json_schema.schema must be a JSON Schema object",
        )
    normalized = {
        "type": "json_schema",
        "json_schema": {
            "name": str(json_schema.get("name") or "response"),
            "schema": schema,
            "strict": _strict_flag(json_schema.get("strict", True)),
        },
    }
    return normalized


def structured_output_schema(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Return the JSON Schema to enforce for structured output, if any."""
    rf = payload.get("response_format")
    if not isinstance(rf, dict):
        return None
    if rf.get("type") == "json_schema":
        schema = (rf.get("json_schema") or {}).get("schema")
        return schema if isinstance(schema, dict) else None
    return None


def validate_structured_output(payload: dict[str, Any], content: Any) -> list[str]:
    """Validate message content against requested structured output.

    Returns a list of problems (empty == ok). ``json_object`` requires a JSON
    object; ``json_schema`` requires valid JSON matching the schema. Content
    must be a string of JSON (frontier strict-output contract).
    """
    rf = payload.get("response_format")
    if not isinstance(rf, dict):
        return []
    rf_type = rf.get("type")
    if rf_type not in {"json_object", "json_schema"}:
        return []
    if isinstance(content, (dict, list)):
        parsed: Any = content
    elif isinstance(content, str):
        text = content.strip()
        # Strip a leading/trailing markdown code fence if a model adds one.
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        try:
            parsed = json.loads(text, parse_constant=_reject_nonfinite)
        except (ValueError, TypeError):
            return ["content is not valid JSON"]
    else:
        return ["content is not valid JSON"]
    if rf_type == "json_object":
        return [] if isinstance(parsed, dict) else ["content is not a JSON object"]
    schema = structured_output_schema(payload)
    if schema is None:
        return []
    return validate_json_schema(schema, parsed)


def structured_output_repair_instruction(payload: dict[str, Any], problems: list[str]) -> str:
    rf = payload.get("response_format") or {}
    base = "Your previous response did not match the required output format."
    schema = structured_output_schema(payload)
    parts = [base]
    if rf.get("type") == "json_schema" and schema is not None:
        parts.append("Return ONLY valid JSON matching this JSON Schema:")
        parts.append(json.dumps(schema, ensure_ascii=False))
    elif rf.get("type") == "json_object":
        parts.append("Return ONLY a single valid JSON object.")
    if problems:
        parts.append("Problems: " + "; ".join(problems[:8]))
    parts.append("No markdown, no prose, no code fences.")
    return "\n".join(parts)


# --- Tool calling -----------------------------------------------------------


def _tool_function(tool: dict[str, Any]) -> dict[str, Any]:
    fn = tool.get("function")
    return fn if isinstance(fn, dict) else {}


def _tool_names(tools: Any) -> list[str]:
    names: list[str] = []
    if isinstance(tools, list):
        for tool in tools:
            if isinstance(tool, dict):
                fn = _tool_function(tool)
                name = fn.get("name") or tool.get("name")
                if name:
                    names.append(str(name))
    return names


def normalize_tool_choice(
    tool_choice: Any,
    tools: Any,
) -> tuple[Any, Any, Any]:
    """Enforce ``tool_choice``; return (tools, tool_choice, forced_name).

    ``none`` strips tools. ``required`` requires at least one tool and forwards
    ``"required"``. ``{type:"function",function:{name}}`` forces that function
    and narrows ``tools`` to it. Unknown shapes -> ``UNSUPPORTED_PARAMETER``.
    """
    if not isinstance(tools, list):
        tools = None
    if tool_choice is None:
        return tools, None, None
    if isinstance(tool_choice, str):
        choice = tool_choice.strip().lower()
        if choice == "none":
            return None, None, None
        if choice in {"auto", ""}:
            return tools, "auto", None
        if choice == "required":
            if not tools:
                raise _err(
                    "UNSUPPORTED_PARAMETER",
                    "tool_choice='required' requires a non-empty tools list",
                )
            return tools, "required", None
        raise _err("UNSUPPORTED_PARAMETER", f"unsupported tool_choice '{tool_choice}'")
    if isinstance(tool_choice, dict):
        ttype = str(tool_choice.get("type") or "").strip().lower()
        if ttype == "function":
            fn = tool_choice.get("function")
            if not isinstance(fn, dict):
                raise _err(
                    "UNSUPPORTED_PARAMETER",
                    "tool_choice.function must be an object",
                )
            name = fn.get("name") or tool_choice.get("name")
            if not name:
                raise _err(
                    "UNSUPPORTED_PARAMETER",
                    "tool_choice.function.name is required for forced tool choice",
                )
            names = _tool_names(tools)
            if name not in names:
                raise _err(
                    "UNSUPPORTED_PARAMETER",
                    f"forced tool '{name}' is not in the tools list",
                )
            narrowed = [
                t
                for t in (tools or [])
                if isinstance(t, dict) and (_tool_function(t).get("name") or t.get("name")) == name
            ]
            return narrowed, {"type": "function", "function": {"name": name}}, str(name)
        if ttype in {"auto", "none", "required"}:
            return normalize_tool_choice(ttype, tools)
        raise _err("UNSUPPORTED_PARAMETER", f"unsupported tool_choice.type '{ttype}'")
    raise _err("UNSUPPORTED_PARAMETER", "unsupported tool_choice")


def tool_parameters_by_name(tools: Any) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if isinstance(tools, list):
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            fn = _tool_function(tool)
            name = fn.get("name") or tool.get("name")
            params = fn.get("parameters") or tool.get("parameters") or {}
            if name:
                out[str(name)] = params if isinstance(params, dict) else {}
    return out


def validate_tool_calls(message: dict[str, Any], tools: Any) -> list[str]:
    """Validate ``tool_calls`` JSON args against each tool's JSON schema."""
    if "tool_calls" not in message:
        return []
    calls = message.get("tool_calls")
    if calls is None:
        return []
    if not isinstance(calls, list):
        return ["tool_calls: must be a list"]
    if not calls:
        return []
    params = tool_parameters_by_name(tools)
    problems: list[str] = []
    for idx, call in enumerate(calls):
        if not isinstance(call, dict):
            problems.append(f"tool_calls[{idx}]: not an object")
            continue
        fn = call.get("function")
        if not isinstance(fn, dict):
            problems.append(f"tool_calls[{idx}]: function must be an object")
            continue
        name = fn.get("name")
        if not name:
            problems.append(f"tool_calls[{idx}]: missing function.name")
            continue
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except (ValueError, TypeError):
                problems.append(f"tool_calls[{idx}] ({name}): arguments are not valid JSON")
                continue
        elif isinstance(raw_args, dict):
            args = raw_args
        elif raw_args is None:
            args = {}
        else:
            problems.append(f"tool_calls[{idx}] ({name}): arguments must be a JSON object")
            continue
        if not isinstance(args, dict):
            problems.append(f"tool_calls[{idx}] ({name}): arguments must be a JSON object")
            continue
        # Unknown tool name is a hard error: caller named a tool not provided.
        if tools is not None and str(name) not in params:
            problems.append(f"tool_calls[{idx}]: unknown tool '{name}'")
            continue
        schema = params.get(str(name))
        if schema:
            for err in validate_json_schema(schema, args):
                problems.append(f"tool_calls[{idx}] ({name}): {err}")
    return problems


def tool_choice_required_unmet(payload: dict[str, Any], message: dict[str, Any]) -> bool:
    """True when ``tool_choice='required'``/forced but no tool_call was emitted."""
    choice = payload.get("tool_choice")
    forced = choice == "required" or (
        isinstance(choice, dict) and (choice.get("type") or "").lower() == "function"
    )
    if not forced:
        return False
    calls = message.get("tool_calls")
    return not (isinstance(calls, list) and calls)


# --- Reasoning --------------------------------------------------------------

REASONING_EFFORTS = frozenset({"minimal", "low", "medium", "high", "none"})


def normalize_reasoning(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy with ``reasoning_effort`` / ``think`` normalized."""
    out = dict(payload)
    effort = out.get("reasoning_effort")
    if effort is not None:
        eff = str(effort).strip().lower()
        if eff and eff not in REASONING_EFFORTS:
            raise _err(
                "UNSUPPORTED_PARAMETER",
                "unsupported reasoning_effort '" + eff + "'",
            )
        out["reasoning_effort"] = eff or None
    # `enable_thinking` alias for `think`; do not forward the alias itself.
    if "enable_thinking" in out:
        if out.get("think") is None:
            out["think"] = out.get("enable_thinking")
        out.pop("enable_thinking", None)
    return out
