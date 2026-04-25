import json
from unittest.mock import MagicMock, patch

import pytest

from app.anthropic_mapper import (
    adapt_anthropic_request,
    adapt_anthropic_response,
    _stream_anthropic_response,
    _map_stop_reason,
    resolve_anthropic_model,
)
from app.models import ChatCompletionRequest


class TestAdaptAnthropicRequest:
    def test_passes_through_basic_fields(self):
        body = ChatCompletionRequest(
            model="anthropic-3-5-sonnet-20241022",
            messages=[{"role": "user", "content": "Hello"}],
            temperature=0.5,
            max_tokens=1024,
            stream=False,
        )
        result = adapt_anthropic_request(body)

        assert result["model"] == "anthropic-3-5-sonnet-20241022"
        assert result["messages"] == [{"role": "user", "content": "Hello"}]
        assert result["temperature"] == 0.5
        assert result["max_tokens"] == 1024
        assert result["stream"] is False
        assert "system" not in result

    def test_extracts_system_messages(self):
        body = ChatCompletionRequest(
            model="anthropic-3-5-sonnet-20241022",
            messages=[
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hi"},
            ],
        )
        result = adapt_anthropic_request(body)

        assert result["system"] == "You are helpful."
        assert result["messages"] == [{"role": "user", "content": "Hi"}]

    def test_joins_multiple_system_messages(self):
        body = ChatCompletionRequest(
            model="anthropic-3-5-sonnet-20241022",
            messages=[
                {"role": "system", "content": "Line 1."},
                {"role": "system", "content": "Line 2."},
                {"role": "user", "content": "Hi"},
            ],
        )
        result = adapt_anthropic_request(body)

        assert result["system"] == "Line 1.\nLine 2."

    def test_converts_stop_string_to_list(self):
        body = ChatCompletionRequest(
            model="anthropic-3-5-sonnet-20241022",
            messages=[{"role": "user", "content": "Hi"}],
            stop="STOP",
        )
        result = adapt_anthropic_request(body)

        assert result["stop_sequences"] == ["STOP"]
        assert "stop" not in result

    def test_converts_stop_list_to_list(self):
        body = ChatCompletionRequest(
            model="anthropic-3-5-sonnet-20241022",
            messages=[{"role": "user", "content": "Hi"}],
            stop=["STOP", "END"],
        )
        result = adapt_anthropic_request(body)

        assert result["stop_sequences"] == ["STOP", "END"]

    def test_filters_unsupported_fields(self):
        body = ChatCompletionRequest(
            model="anthropic-3-5-sonnet-20241022",
            messages=[{"role": "user", "content": "Hi"}],
            tools=[{"type": "function", "function": {"name": "foo"}}],
            tool_choice="auto",
            response_format={"type": "json_object"},
            stream_options={"include_usage": True},
        )
        result = adapt_anthropic_request(body)

        assert "tools" not in result
        assert "tool_choice" not in result
        assert "response_format" not in result
        assert "stream_options" not in result

    def test_defaults_max_tokens_when_none(self):
        # max_tokens defaults to 4096 in the model, so this is more of a
        # safety-net test for the unlikely case it is explicitly None.
        body = ChatCompletionRequest(
            model="anthropic-3-5-sonnet-20241022",
            messages=[{"role": "user", "content": "Hi"}],
        )
        result = adapt_anthropic_request(body)

        assert result["max_tokens"] == 4096

    def test_converts_tool_role_messages(self):
        body = ChatCompletionRequest(
            model="anthropic-3-5-sonnet-20241022",
            messages=[
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": "tool", "content": "result", "tool_call_id": "1"},
            ],
        )
        result = adapt_anthropic_request(body)

        assert len(result["messages"]) == 3
        assert result["messages"][0]["role"] == "user"
        assert result["messages"][1]["role"] == "assistant"
        assert result["messages"][2]["role"] == "user"
        assert result["messages"][2]["content"] == [
            {"type": "tool_result", "tool_use_id": "1", "content": "result"}
        ]

    def test_groups_multiple_tool_messages(self):
        body = ChatCompletionRequest(
            model="anthropic-3-5-sonnet-20241022",
            messages=[
                {"role": "user", "content": "Q"},
                {"role": "tool", "tool_call_id": "call_1", "content": "R1"},
                {"role": "tool", "tool_call_id": "call_2", "content": "R2"},
            ],
        )
        result = adapt_anthropic_request(body)

        assert len(result["messages"]) == 2
        assert result["messages"][0] == {"role": "user", "content": "Q"}
        assert result["messages"][1]["role"] == "user"
        assert result["messages"][1]["content"] == [
            {"type": "tool_result", "tool_use_id": "call_1", "content": "R1"},
            {"type": "tool_result", "tool_use_id": "call_2", "content": "R2"},
        ]

    def test_tool_message_without_tool_call_id_warns(self, caplog):
        body = ChatCompletionRequest(
            model="anthropic-3-5-sonnet-20241022",
            messages=[
                {"role": "user", "content": "Hi"},
                {"role": "tool", "content": "result"},
            ],
        )
        with caplog.at_level("WARNING"):
            result = adapt_anthropic_request(body)

        assert len(result["messages"]) == 2
        assert result["messages"][1]["role"] == "user"
        assert result["messages"][1]["content"] == [
            {"type": "tool_result", "tool_use_id": "", "content": "result"}
        ]
        assert "tool message missing tool_call_id" in caplog.text

    def test_non_string_tool_content(self, caplog):
        from app.models import ChatMessage

        body = ChatCompletionRequest(
            model="anthropic-3-5-sonnet-20241022",
            messages=[
                ChatMessage(role="user", content="Hi"),
                ChatMessage.model_construct(role="tool", tool_call_id="1", content=42),
                ChatMessage.model_construct(role="tool", tool_call_id="2", content=None),
            ],
        )
        with caplog.at_level("WARNING"):
            result = adapt_anthropic_request(body)

        assert len(result["messages"]) == 2
        assert result["messages"][1]["role"] == "user"
        assert result["messages"][1]["content"] == [
            {"type": "tool_result", "tool_use_id": "1", "content": "42"},
            {"type": "tool_result", "tool_use_id": "2", "content": ""},
        ]


class TestMapStopReason:
    def test_end_turn(self):
        assert _map_stop_reason("end_turn") == "stop"

    def test_max_tokens(self):
        assert _map_stop_reason("max_tokens") == "length"

    def test_stop_sequence(self):
        assert _map_stop_reason("stop_sequence") == "stop"

    def test_unknown_passthrough(self):
        assert _map_stop_reason("custom") == "custom"

    def test_none(self):
        assert _map_stop_reason(None) is None


class TestAdaptAnthropicResponse:
    def test_basic_conversion(self):
        anthropic_resp = {
            "id": "msg_01X",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "Hello there"}],
            "model": "anthropic-3-5-sonnet-20241022",
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
        result = adapt_anthropic_response(anthropic_resp, "anthropic-3-5-sonnet-20241022")

        assert result["id"] == "msg_01X"
        assert result["object"] == "chat.completion"
        assert result["model"] == "anthropic-3-5-sonnet-20241022"
        assert result["choices"][0]["message"]["role"] == "assistant"
        assert result["choices"][0]["message"]["content"] == "Hello there"
        assert result["choices"][0]["finish_reason"] == "stop"
        assert result["usage"]["prompt_tokens"] == 10
        assert result["usage"]["completion_tokens"] == 5
        assert result["usage"]["total_tokens"] == 15

    def test_multiple_content_blocks(self):
        anthropic_resp = {
            "id": "msg_02",
            "type": "message",
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Part 1. "},
                {"type": "text", "text": "Part 2."},
            ],
            "model": "anthropic-3-opus-20240229",
            "stop_reason": "max_tokens",
            "usage": {"input_tokens": 20, "output_tokens": 10},
        }
        result = adapt_anthropic_response(anthropic_resp, "anthropic-3-opus-20240229")

        assert result["choices"][0]["message"]["content"] == "Part 1. Part 2."
        assert result["choices"][0]["finish_reason"] == "length"


class TestStreamAnthropicResponse:
    @pytest.mark.asyncio
    async def test_stream_chunks(self):
        """Simulate Anthropic SSE stream and verify OpenAI-format output."""
        lines = [
            "event: message_start",
            'data: {"type":"message_start","message":{"id":"msg_01","type":"message","role":"assistant","content":[],"model":"anthropic-3-5-sonnet","stop_reason":null,"usage":{"input_tokens":10,"output_tokens":1}}}',
            "",
            "event: content_block_start",
            'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
            "",
            "event: content_block_delta",
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}',
            "",
            "event: content_block_stop",
            'data: {"type":"content_block_stop","index":0}',
            "",
            "event: message_delta",
            'data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":5}}',
            "",
            "event: message_stop",
            'data: {"type":"message_stop"}',
        ]

        async def _aiter():
            for line in lines:
                yield line

        mock_response = MagicMock()
        mock_response.aiter_lines = _aiter

        chunks = []
        async for chunk in _stream_anthropic_response(
            mock_response, "anthropic-3-5-sonnet"
        ):
            chunks.append(chunk)

        # First chunk should have role + content
        first = json.loads(chunks[0].replace("data: ", "").strip())
        assert first["object"] == "chat.completion.chunk"
        assert first["id"] == "msg_01"
        assert first["choices"][0]["delta"]["role"] == "assistant"
        assert first["choices"][0]["delta"]["content"] == "Hello"
        assert first["choices"][0]["finish_reason"] is None

        # Second chunk should be final with finish_reason
        second = json.loads(chunks[1].replace("data: ", "").strip())
        assert second["choices"][0]["finish_reason"] == "stop"
        assert second["usage"]["prompt_tokens"] == 10
        assert second["usage"]["completion_tokens"] == 5

        # Third chunk should be [DONE]
        assert chunks[2].strip() == "data: [DONE]"

    @pytest.mark.asyncio
    async def test_stream_no_content(self):
        """Stream with no text deltas should still yield final chunk and DONE."""
        lines = [
            "event: message_start",
            'data: {"type":"message_start","message":{"id":"msg_02","type":"message","role":"assistant","content":[],"model":"anthropic-3","stop_reason":null,"usage":{"input_tokens":5,"output_tokens":1}}}',
            "",
            "event: message_delta",
            'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":0}}',
            "",
            "event: message_stop",
            'data: {"type":"message_stop"}',
        ]

        async def _aiter():
            for line in lines:
                yield line

        mock_response = MagicMock()
        mock_response.aiter_lines = _aiter

        chunks = []
        async for chunk in _stream_anthropic_response(
            mock_response, "anthropic-3"
        ):
            chunks.append(chunk)

        # First chunk has role but no content (final chunk with role backfill)
        first = json.loads(chunks[0].replace("data: ", "").strip())
        assert first["choices"][0]["delta"]["role"] == "assistant"
        assert "content" not in first["choices"][0]["delta"]
        assert first["choices"][0]["finish_reason"] == "stop"

        # Then DONE
        assert len(chunks) == 2


class TestResolveAnthropicModel:
    def test_explicit_mapping_takes_priority(self):
        with patch("app.anthropic_mapper.settings.models", {"anthropic-glm-51": "claude-3-5-sonnet-20241022"}):
            assert resolve_anthropic_model("anthropic-glm-51") == "claude-3-5-sonnet-20241022"

    def test_auto_convert_anthropic_prefix(self):
        with patch("app.anthropic_mapper.settings.models", {}):
            assert resolve_anthropic_model("anthropic-3-5-sonnet-20241022") == "3-5-sonnet-20241022"
            assert resolve_anthropic_model("anthropic-3-opus-20240229") == "3-opus-20240229"

    def test_passthrough_non_anthropic(self):
        with patch("app.anthropic_mapper.settings.models", {}):
            assert resolve_anthropic_model("gpt-4o") == "gpt-4o"
            assert resolve_anthropic_model("xopglm5") == "xopglm5"
