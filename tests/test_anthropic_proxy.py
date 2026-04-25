import json
import pytest
from fastapi import Request
from httpx import Response as HttpxResponse

from app.anthropic_proxy import (
    proxy_anthropic_chat_completion,
    _extract_api_key,
    _convert_anthropic_error,
)
from unittest.mock import AsyncMock, patch, MagicMock


def _mock_async_client(post_return=None, post_side_effect=None):
    """Return a mock AsyncClient that supports both context-manager and direct usage."""
    mock_client = MagicMock()
    mock_client.post = AsyncMock(return_value=post_return, side_effect=post_side_effect)
    mock_client.aclose = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    return mock_client


class TestExtractApiKey:
    def test_from_authorization_header(self):
        headers = {"authorization": "Bearer sk-ant-test-key"}
        assert _extract_api_key(headers) == "sk-ant-test-key"

    def test_from_authorization_lowercase_bearer(self):
        headers = {"authorization": "bearer sk-ant-test-key"}
        assert _extract_api_key(headers) == "sk-ant-test-key"

    def test_fallback_to_config(self):
        headers = {}
        with patch("app.anthropic_proxy.settings.anthropic.api_key", "config-key"):
            assert _extract_api_key(headers) == "config-key"

    def test_header_takes_precedence_over_config(self):
        headers = {"authorization": "Bearer header-key"}
        with patch("app.anthropic_proxy.settings.anthropic.api_key", "config-key"):
            assert _extract_api_key(headers) == "header-key"

    def test_empty_when_no_source(self):
        headers = {}
        with patch("app.anthropic_proxy.settings.anthropic", None):
            assert _extract_api_key(headers) == ""


class TestConvertAnthropicError:
    def test_basic_error(self):
        mock_response = HttpxResponse(
            status_code=400,
            json={
                "type": "error",
                "error": {"type": "invalid_request_error", "message": "Bad request"},
            },
        )
        exc = _convert_anthropic_error(mock_response)
        assert exc.status_code == 400
        detail = json.loads(exc.detail)
        assert detail["error"]["message"] == "Bad request"
        assert detail["error"]["type"] == "invalid_request_error"
        assert detail["error"]["code"] == "400"

    def test_plain_text_error(self):
        mock_response = HttpxResponse(
            status_code=500,
            text="Internal Server Error",
        )
        exc = _convert_anthropic_error(mock_response)
        assert exc.status_code == 500
        detail = json.loads(exc.detail)
        assert detail["error"]["message"] == "Internal Server Error"


class TestProxyAnthropicChatCompletion:
    @pytest.fixture
    def mock_request(self):
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": [(b"authorization", b"Bearer test-key")],
        }
        return Request(scope)

    @pytest.mark.asyncio
    async def test_non_streaming_success(self, mock_request):
        mock_response = HttpxResponse(
            status_code=200,
            json={
                "id": "msg_01X",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "Hello from Claude"}],
                "model": "anthropic-3-5-sonnet-20241022",
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )

        mock_client = _mock_async_client(post_return=mock_response)
        with patch(
            "app.config.settings.anthropic.api_base", "https://api.anthropic.com/v1"
        ):
            body = {
                "model": "anthropic-3-5-sonnet-20241022",
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 1024,
            }
            headers = {"authorization": "Bearer test-key"}
            result = await proxy_anthropic_chat_completion(
                mock_client, mock_request, body, headers
            )

            assert result["id"] == "msg_01X"
            assert result["object"] == "chat.completion"
            assert result["choices"][0]["message"]["content"] == "Hello from Claude"
            assert result["choices"][0]["finish_reason"] == "stop"
            assert result["usage"]["prompt_tokens"] == 10
            assert result["usage"]["completion_tokens"] == 5

    @pytest.mark.asyncio
    async def test_streaming_success(self, mock_request):
        async def mock_aiter_lines():
            lines = [
                "event: message_start",
                '{"type":"message_start","message":{"id":"msg_01","type":"message","role":"assistant","content":[],"model":"anthropic-3-5-sonnet","stop_reason":null,"usage":{"input_tokens":10,"output_tokens":1}}}',
                "",
                "event: content_block_delta",
                '{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}',
                "",
                "event: message_delta",
                '{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}}',
                "",
                "event: message_stop",
                '{"type":"message_stop"}',
            ]
            for line in lines:
                yield line

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.aiter_lines = mock_aiter_lines
        mock_response.headers = {"content-type": "text/event-stream"}

        mock_client = _mock_async_client(post_return=mock_response)
        with patch(
            "app.config.settings.anthropic.api_base", "https://api.anthropic.com/v1"
        ):
            body = {
                "model": "anthropic-3-5-sonnet-20241022",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
                "max_tokens": 1024,
            }
            headers = {"authorization": "Bearer test-key"}
            result = await proxy_anthropic_chat_completion(
                mock_client, mock_request, body, headers
            )

            from starlette.responses import StreamingResponse

            assert isinstance(result, StreamingResponse)

    @pytest.mark.asyncio
    async def test_error_response(self, mock_request):
        mock_response = HttpxResponse(
            status_code=401,
            json={
                "type": "error",
                "error": {"type": "authentication_error", "message": "Invalid API key"},
            },
        )

        mock_client = _mock_async_client(post_return=mock_response)
        with patch(
            "app.config.settings.anthropic.api_base", "https://api.anthropic.com/v1"
        ):
            body = {
                "model": "anthropic-3-5-sonnet-20241022",
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 1024,
            }
            headers = {"authorization": "Bearer bad-key"}

            from fastapi import HTTPException

            with pytest.raises(HTTPException) as exc_info:
                await proxy_anthropic_chat_completion(mock_client, mock_request, body, headers)

            assert exc_info.value.status_code == 401
            detail = json.loads(exc_info.value.detail)
            assert detail["error"]["message"] == "Invalid API key"

    @pytest.mark.asyncio
    async def test_timeout_error(self, mock_request):
        import httpx
        from fastapi import HTTPException

        mock_client = _mock_async_client(post_side_effect=httpx.TimeoutException("timeout"))
        with patch(
            "app.config.settings.anthropic.api_base", "https://api.anthropic.com/v1"
        ):
            body = {
                "model": "anthropic-3-5-sonnet-20241022",
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 1024,
            }
            headers = {"authorization": "Bearer test-key"}
            with pytest.raises(HTTPException) as exc_info:
                await proxy_anthropic_chat_completion(mock_client, mock_request, body, headers)

            assert exc_info.value.status_code == 504
            detail = json.loads(exc_info.value.detail)
            assert detail["error"]["type"] == "timeout"

    @pytest.mark.asyncio
    async def test_connect_error(self, mock_request):
        import httpx
        from fastapi import HTTPException

        mock_client = _mock_async_client(post_side_effect=httpx.ConnectError("connection failed"))
        with patch(
            "app.config.settings.anthropic.api_base", "https://api.anthropic.com/v1"
        ):
            body = {
                "model": "anthropic-3-5-sonnet-20241022",
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 1024,
            }
            headers = {"authorization": "Bearer test-key"}
            with pytest.raises(HTTPException) as exc_info:
                await proxy_anthropic_chat_completion(mock_client, mock_request, body, headers)

            assert exc_info.value.status_code == 502
            detail = json.loads(exc_info.value.detail)
            assert detail["error"]["type"] == "connection_error"

    @pytest.mark.asyncio
    async def test_uses_correct_headers(self, mock_request):
        """Verify that the correct Anthropic headers are sent."""
        mock_response = HttpxResponse(
            status_code=200,
            json={
                "id": "msg_01",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "Hello"}],
                "model": "anthropic-3-5-sonnet",
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 5, "output_tokens": 1},
            },
        )

        mock_client = _mock_async_client(post_return=mock_response)
        with patch(
            "app.config.settings.anthropic.api_base", "https://api.anthropic.com/v1"
        ):
            body = {
                "model": "anthropic-3-5-sonnet-20241022",
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 1024,
            }
            headers = {"authorization": "Bearer sk-ant-test"}
            await proxy_anthropic_chat_completion(mock_client, mock_request, body, headers)

            call_kwargs = mock_client.post.call_args.kwargs
            assert call_kwargs["headers"]["x-api-key"] == "sk-ant-test"
            assert call_kwargs["headers"]["anthropic-version"] == "2023-06-01"
            assert call_kwargs["headers"]["Content-Type"] == "application/json"
            assert call_kwargs["url"] == "https://api.anthropic.com/v1/messages"

    @pytest.mark.asyncio
    async def test_original_model_overrides_response_model(self, mock_request):
        """When original_model is provided, it should override the model in the response."""
        mock_response = HttpxResponse(
            status_code=200,
            json={
                "id": "msg_01X",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "Hello"}],
                "model": "claude-3-5-sonnet-20241022",
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )

        mock_client = _mock_async_client(post_return=mock_response)
        with patch(
            "app.config.settings.anthropic.api_base", "https://api.anthropic.com/v1"
        ):
            body = {
                "model": "claude-3-5-sonnet-20241022",
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 1024,
            }
            headers = {"authorization": "Bearer test-key"}
            result = await proxy_anthropic_chat_completion(
                mock_client, mock_request, body, headers, original_model="anthropic-glm-51"
            )

            assert result["model"] == "anthropic-glm-51"
