import pytest
from pydantic import ValidationError

from inference.schemas import ChatCompletionRequest


def test_chat_request_accepts_tool_message() -> None:
    request = ChatCompletionRequest(
        messages=[{"role": "tool", "content": "result"}],
    )
    assert request.stream is False


def test_chat_request_validates_temperature() -> None:
    with pytest.raises(ValidationError):
        ChatCompletionRequest(
            messages=[{"role": "user", "content": "hi"}],
            temperature=3,
        )


def test_assistant_tool_call_message_may_omit_content() -> None:
    """OpenAI makes content optional on assistant messages carrying tool_calls."""
    request = ChatCompletionRequest(
        messages=[
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                ],
            }
        ]
    )
    assert request.messages[0].content is None
