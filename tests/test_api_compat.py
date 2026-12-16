from fastapi.testclient import TestClient

from inference.main import app
from inference.scheduler import scheduler


def test_tools_and_structured_output_are_openai_compatible(monkeypatch) -> None:
    captured: dict = {}

    async def fake_chat(payload: dict, request_id: str | None = None) -> dict:
        captured.update(payload)
        captured["request_id"] = request_id
        return {
            "model": payload["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city":"Tokyo"}',
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
            "_inference": {"generation_seconds": 0.01},
        }

    monkeypatch.setattr(scheduler, "chat", fake_chat)
    payload = {
        "model": "qwen3:1.7b",
        "messages": [{"role": "user", "content": "weather?"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                },
            }
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                },
            },
        },
    }
    response = TestClient(app).post("/v1/chat/completions", json=payload)

    assert response.status_code == 200
    assert captured["tools"][0]["function"]["name"] == "get_weather"
    assert captured["response_format"]["type"] == "json_schema"
    assert captured["request_id"]
    assert "_inference" not in response.json()
    assert response.json()["choices"][0]["message"]["tool_calls"]


def test_streamed_tool_call_fragments_are_merged_by_index() -> None:
    from inference.api.chat import _merge_tool_call_deltas

    merged = _merge_tool_call_deltas(
        [],
        [
            {
                "index": 0,
                "id": "call_1",
                "type": "function",
                "function": {"name": "f", "arguments": ""},
            }
        ],
    )
    merged = _merge_tool_call_deltas(merged, [{"index": 0, "function": {"arguments": '{"a"'}}])
    merged = _merge_tool_call_deltas(merged, [{"index": 0, "function": {"arguments": ": 1}"}}])
    assert len(merged) == 1
    call = merged[0]
    assert call["id"] == "call_1"
    assert call["function"]["name"] == "f"
    assert call["function"]["arguments"] == '{"a": 1}'
