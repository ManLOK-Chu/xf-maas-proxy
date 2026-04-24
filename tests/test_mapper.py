import json
import pytest
from unittest.mock import patch

from app.mapper import map_model_name, adapt_request, adapt_response, adapt_stream_chunk
from app.models import ChatCompletionRequest, ChatMessage


class TestMapModelName:
    def test_mapped_name(self):
        with patch("app.mapper.MODEL_MAP", {"gpt-4o": "xopglm5", "gpt-3.5-turbo": "xopglm5"}):
            assert map_model_name("gpt-4o") == "xopglm5"

    def test_unmapped_name_passthrough(self):
        with patch("app.mapper.MODEL_MAP", {"gpt-4o": "xopglm5"}):
            assert map_model_name("custom-model") == "custom-model"

    def test_direct_maas_id(self):
        with patch("app.mapper.MODEL_MAP", {"gpt-4o": "xopglm5"}):
            assert map_model_name("xopglm5") == "xopglm5"


class TestAdaptRequest:
    def test_basic_request(self):
        with patch("app.mapper.MODEL_MAP", {"gpt-4o": "xopglm5"}):
            req = ChatCompletionRequest(
                model="gpt-4o",
                messages=[ChatMessage(role="user", content="Hello")],
            )
            result = adapt_request(req)
            assert result["model"] == "xopglm5"
            assert result["messages"][0]["role"] == "user"
            assert result["temperature"] == 0.7
            assert result["max_tokens"] == 4096

    def test_request_with_extra_fields(self):
        with patch("app.mapper.MODEL_MAP", {"gpt-4o": "xopglm5"}):
            req = ChatCompletionRequest(
                model="gpt-4o",
                messages=[ChatMessage(role="user", content="Hello")],
                response_format={"type": "json_object"},
                search_disable=True,
            )
            result = adapt_request(req)
            assert result["model"] == "xopglm5"
            assert result["response_format"] == {"type": "json_object"}
            assert result["search_disable"] is True

    def test_request_with_stop(self):
        with patch("app.mapper.MODEL_MAP", {"gpt-4o": "xopglm5"}):
            req = ChatCompletionRequest(
                model="gpt-4o",
                messages=[ChatMessage(role="user", content="Hello")],
                stop=["。", "！"],
            )
            result = adapt_request(req)
            assert result["stop"] == ["。", "！"]

    def test_stream_options_filtered(self):
        with patch("app.mapper.MODEL_MAP", {"gpt-4o": "xopglm5"}):
            req = ChatCompletionRequest(
                model="gpt-4o",
                messages=[ChatMessage(role="user", content="Hello")],
            )
            # Manually inject stream_options as extra field
            req.stream_options = {"include_usage": True}
            result = adapt_request(req)
            assert "stream_options" not in result


class TestAdaptResponse:
    def test_non_streaming_response(self):
        maas_response = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "xopglm5",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Hello! How can I help you?",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 8,
                "total_tokens": 18,
            },
        }
        result = adapt_response(maas_response)
        assert result.id == "chatcmpl-test"
        assert result.model == "xopglm5"
        assert len(result.choices) == 1
        assert result.choices[0].message.content == "Hello! How can I help you?"
        assert result.usage.total_tokens == 18

    def test_response_without_usage(self):
        maas_response = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "xopglm5",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hi"},
                    "finish_reason": "stop",
                }
            ],
        }
        result = adapt_response(maas_response)
        assert result.usage is None


class TestAdaptStreamChunk:
    def test_valid_chunk(self):
        chunk = {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "xopglm5",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "Hello"},
                    "finish_reason": None,
                }
            ],
        }
        result = adapt_stream_chunk(chunk)
        assert "data: " in result
        parsed = json.loads(result.replace("data: ", ""))
        assert parsed["choices"][0]["delta"]["content"] == "Hello"

    def test_chunk_with_usage(self):
        chunk = {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "xopglm5",
            "choices": [],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        }
        result = adapt_stream_chunk(chunk)
        parsed = json.loads(result.replace("data: ", ""))
        assert parsed["usage"]["total_tokens"] == 8

    def test_done_chunk(self):
        result = adapt_stream_chunk(None)
        assert result == "data: [DONE]\n\n"
