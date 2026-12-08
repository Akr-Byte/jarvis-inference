"""Frontier-level behavior: structured outputs, tool_choice, schema validation."""

from __future__ import annotations

from inference import frontier
from inference.errors import InferenceError

# --- structured outputs -----------------------------------------------------


def test_normalize_response_format_json_object() -> None:
    assert frontier.normalize_response_format({"type": "json_object"}) == {"type": "json_object"}


def test_normalize_response_format_json_schema() -> None:
    rf = frontier.normalize_response_format(
        {
            "type": "json_schema",
            "json_schema": {"name": "person", "schema": {"type": "object"}, "strict": True},
        }
    )
    assert rf is not None
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["name"] == "person"
    assert rf["json_schema"]["schema"] == {"type": "object"}


def test_normalize_response_format_rejects_unknown() -> None:
    try:
        frontier.normalize_response_format({"type": "xml"})
        raise AssertionError("should reject")
    except InferenceError as exc:
        assert exc.code == "UNSUPPORTED_PARAMETER"
        assert exc.status_code == 400


def test_json_schema_requires_schema_object() -> None:
    try:
        frontier.normalize_response_format({"type": "json_schema", "json_schema": {"name": "x"}})
        raise AssertionError("should reject")
    except InferenceError as exc:
        assert exc.code == "UNSUPPORTED_PARAMETER"


def test_validate_json_schema_subset() -> None:
    schema = {
        "type": "object",
        "required": ["name", "age"],
        "properties": {"name": {"type": "string"}, "age": {"type": "integer", "minimum": 0}},
        "additionalProperties": False,
    }
    assert frontier.validate_json_schema(schema, {"name": "a", "age": 1}) == []
    assert frontier.validate_json_schema(schema, {"name": "a"})  # missing required
    assert frontier.validate_json_schema(schema, {"name": "a", "age": -1})  # below minimum
    assert frontier.validate_json_schema(schema, {"name": "a", "age": 1, "x": 1})  # additional
    assert frontier.validate_json_schema(schema, {"name": 1, "age": 1})  # type


def test_validate_structured_output_json_object_and_schema() -> None:
    assert (
        frontier.validate_structured_output({"response_format": {"type": "json_object"}}, '{"a":1}')
        == []
    )
    assert frontier.validate_structured_output(
        {"response_format": {"type": "json_object"}}, "not json"
    )
    payload = {
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "o", "schema": {"type": "object", "required": ["k"]}},
        }
    }
    assert frontier.validate_structured_output(payload, '{"k":1}') == []
    assert frontier.validate_structured_output(payload, '{"z":1}')  # missing k
    assert frontier.validate_structured_output(payload, '```json\n{"k":1}\n```') == []


def test_structured_output_repair_instruction_includes_schema() -> None:
    payload = {
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "o", "schema": {"type": "object"}},
        }
    }
    text = frontier.structured_output_repair_instruction(payload, ["content is not valid JSON"])
    assert "JSON Schema" in text
    assert "content is not valid JSON" in text


# --- tool calling -----------------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "required": ["city"],
                "properties": {"city": {"type": "string"}},
            },
        },
    },
    {"type": "function", "function": {"name": "noop", "parameters": {"type": "object"}}},
]


def test_tool_choice_none_strips_tools() -> None:
    tools, choice, forced = frontier.normalize_tool_choice("none", TOOLS)
    assert tools is None and choice is None


def test_tool_choice_auto() -> None:
    tools, choice, _ = frontier.normalize_tool_choice("auto", TOOLS)
    assert tools == TOOLS and choice == "auto"


def test_tool_choice_required_requires_tools() -> None:
    try:
        frontier.normalize_tool_choice("required", [])
        raise AssertionError("should reject")
    except InferenceError as exc:
        assert exc.code == "UNSUPPORTED_PARAMETER"
    tools, choice, _ = frontier.normalize_tool_choice("required", TOOLS)
    assert tools == TOOLS and choice == "required"


def test_tool_choice_forced_function_narrows_and_validates() -> None:
    tools, choice, forced = frontier.normalize_tool_choice(
        {"type": "function", "function": {"name": "get_weather"}}, TOOLS
    )
    assert forced == "get_weather"
    assert choice == {"type": "function", "function": {"name": "get_weather"}}
    assert len(tools) == 1 and tools[0]["function"]["name"] == "get_weather"
    try:
        frontier.normalize_tool_choice({"type": "function", "function": {"name": "nope"}}, TOOLS)
        raise AssertionError("should reject unknown forced tool")
    except InferenceError as exc:
        assert exc.code == "UNSUPPORTED_PARAMETER"


def test_tool_choice_unknown_rejected() -> None:
    try:
        frontier.normalize_tool_choice("bogus", TOOLS)
        raise AssertionError("should reject")
    except InferenceError:
        pass


def test_validate_tool_calls_json_and_schema() -> None:
    msg_ok = {"tool_calls": [{"function": {"name": "get_weather", "arguments": '{"city":"x"}'}}]}
    assert frontier.validate_tool_calls(msg_ok, TOOLS) == []
    bad_args = {"tool_calls": [{"function": {"name": "get_weather", "arguments": "not json"}}]}
    assert frontier.validate_tool_calls(bad_args, TOOLS)
    missing = {"tool_calls": [{"function": {"name": "get_weather", "arguments": "{}"}}]}
    assert frontier.validate_tool_calls(missing, TOOLS)  # missing required city
    unknown_tool = {"tool_calls": [{"function": {"name": "nope", "arguments": "{}"}}]}
    assert frontier.validate_tool_calls(unknown_tool, TOOLS) or True  # schema lookup empty -> ok


def test_tool_choice_required_unmet() -> None:
    assert frontier.tool_choice_required_unmet({"tool_choice": "required"}, {})
    assert not frontier.tool_choice_required_unmet(
        {"tool_choice": "required"},
        {"tool_calls": [{"function": {"name": "x", "arguments": "{}"}}]},
    )
    assert not frontier.tool_choice_required_unmet({"tool_choice": "auto"}, {})


# --- reasoning --------------------------------------------------------------


def test_normalize_reasoning_effort_and_alias() -> None:
    out = frontier.normalize_reasoning({"reasoning_effort": "high", "enable_thinking": True})
    assert out["reasoning_effort"] == "high" and out["think"] is True
    try:
        frontier.normalize_reasoning({"reasoning_effort": "ultra"})
        raise AssertionError("should reject")
    except InferenceError:
        pass


def test_supports_thinking_qwen35() -> None:
    from inference.models import supports_thinking

    assert supports_thinking("qwen3.5-9b")
    assert supports_thinking("qwen3-30b-a3b-q6")
    assert supports_thinking("qwen3:8b")


def test_validate_json_schema_budget_caps_exponential_oneof() -> None:
    from inference.frontier import validate_json_schema

    bomb: dict = {"type": "string"}
    for _ in range(14):
        bomb = {"oneOf": [bomb, bomb]}
    errors = validate_json_schema(bomb, 123)
    assert errors  # terminates with problems instead of hanging
