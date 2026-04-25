import pytest
from app.models import (
    ChatMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    Usage,
)


class TestChatMessage:
    def test_create_user_message(self):
        msg = ChatMessage(role="user", content="Hello")
        assert msg.role == "user"
        assert msg.content == "Hello"
        assert msg.tool_calls is None

    def test_create_assistant_message_with_tools(self):
        msg = ChatMessage(
            role="assistant",
            content=None,
            tool_calls=[
                {"id": "call_1", "function": {"name": "get_weather", "arguments": "{}"}}
            ],
        )
        assert msg.role == "assistant"
        assert msg.content is None
        assert len(msg.tool_calls) == 1


class TestChatCompletionRequest:
    def test_minimal_request(self):
        req = ChatCompletionRequest(
            model="gpt-4o",
            messages=[{"role": "user", "content": "Hello"}],
        )
        assert req.model == "gpt-4o"
        assert len(req.messages) == 1
        assert req.temperature == 0.7
        assert req.max_tokens == 4096
        assert req.stream is False

    def test_full_request(self):
        req = ChatCompletionRequest(
            model="gpt-4o",
            messages=[{"role": "user", "content": "Hello"}],
            temperature=0.5,
            max_tokens=100,
            stream=True,
            stop=["stop1", "stop2"],
            tools=[{"type": "function", "function": {"name": "test"}}],
            tool_choice="auto",
            response_format={"type": "json_object"},
        )
        assert req.temperature == 0.5
        assert req.stop == ["stop1", "stop2"]
        assert req.response_format == {"type": "json_object"}

    def test_extra_fields_allowed(self):
        # search_disable is a MaaS-specific field not in OpenAI spec
        req = ChatCompletionRequest(
            model="gpt-4o",
            messages=[{"role": "user", "content": "Hello"}],
            search_disable=True,
        )
        assert hasattr(req, "search_disable")
        assert req.search_disable is True

    def test_serialization(self):
        req = ChatCompletionRequest(
            model="gpt-4o",
            messages=[{"role": "user", "content": "Hello"}],
        )
        data = req.model_dump(exclude_unset=True)
        assert data["model"] == "gpt-4o"
        assert data["messages"][0]["role"] == "user"


class TestChatCompletionResponse:
    def test_response_creation(self):
        resp = ChatCompletionResponse(
            id="chatcmpl-123",
            object="chat.completion",
            created=1700000000,
            model="gpt-4o",
            choices=[
                Choice(
                    index=0,
                    message=ChatMessage(role="assistant", content="Hi there!"),
                    finish_reason="stop",
                )
            ],
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
        assert resp.id == "chatcmpl-123"
        assert len(resp.choices) == 1
        assert resp.choices[0].message.content == "Hi there!"
        assert resp.usage.total_tokens == 15
