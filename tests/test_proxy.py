import json
import pytest
from fastapi import Request
from starlette.datastructures import Headers
from httpx import Response as HttpxResponse

from app.proxy import proxy_chat_completion
from unittest.mock import AsyncMock, patch, MagicMock


def _mock_async_client(post_return=None, post_side_effect=None):
    """Return a mock AsyncClient that supports both context-manager and direct usage."""
    mock_client = MagicMock()
    mock_client.post = AsyncMock(return_value=post_return, side_effect=post_side_effect)
    mock_client.aclose = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    return mock_client


class TestProxyChatCompletion:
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
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "xopglm5",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello!"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 3,
                    "total_tokens": 8,
                },
            },
        )

        mock_client = _mock_async_client(post_return=mock_response)
        with patch("httpx.AsyncClient", return_value=mock_client):
            with patch(
                "app.config.settings.maas.api_base", "https://test.example.com/v2"
            ):
                body = {
                    "model": "xopglm5",
                    "messages": [{"role": "user", "content": "Hi"}],
                }
                headers = {"authorization": "Bearer test-key"}
                result = await proxy_chat_completion(mock_request, body, headers)

                assert result["id"] == "chatcmpl-test"
                assert result["choices"][0]["message"]["content"] == "Hello!"

    @pytest.mark.asyncio
    async def test_streaming_success(self, mock_request):
        async def mock_aiter_lines():
            chunks = [
                '{"id":"1","choices":[{"delta":{"content":"Hello"}}]}',
                '{"id":"1","choices":[{"delta":{"content":" world"}}]}',
                '{"id":"1","choices":[],"usage":{"total_tokens":10}}',
            ]
            for chunk in chunks:
                yield chunk

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.aiter_lines = mock_aiter_lines
        mock_response.headers = {"content-type": "text/event-stream"}

        mock_client = _mock_async_client(post_return=mock_response)
        with patch("httpx.AsyncClient", return_value=mock_client):
            with patch(
                "app.config.settings.maas.api_base", "https://test.example.com/v2"
            ):
                body = {
                    "model": "xopglm5",
                    "messages": [{"role": "user", "content": "Hi"}],
                    "stream": True,
                }
                headers = {"authorization": "Bearer test-key"}
                result = await proxy_chat_completion(mock_request, body, headers)

                # Should return a StreamingResponse
                from starlette.responses import StreamingResponse

                assert isinstance(result, StreamingResponse)

    @pytest.mark.asyncio
    async def test_error_response(self, mock_request):
        mock_response = HttpxResponse(
            status_code=401,
            json={"error": "invalid_api_key"},
        )

        mock_client = _mock_async_client(post_return=mock_response)
        with patch("httpx.AsyncClient", return_value=mock_client):
            with patch(
                "app.config.settings.maas.api_base", "https://test.example.com/v2"
            ):
                body = {
                    "model": "xopglm5",
                    "messages": [{"role": "user", "content": "Hi"}],
                }
                headers = {"authorization": "Bearer test-key"}

                from fastapi import HTTPException

                with pytest.raises(HTTPException) as exc_info:
                    await proxy_chat_completion(mock_request, body, headers)

                assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_timeout_error(self, mock_request):
        import httpx
        from fastapi import HTTPException

        mock_client = _mock_async_client(post_side_effect=httpx.TimeoutException("timeout"))
        with patch("httpx.AsyncClient", return_value=mock_client):
            with patch(
                "app.config.settings.maas.api_base", "https://test.example.com/v2"
            ):
                body = {
                    "model": "xopglm5",
                    "messages": [{"role": "user", "content": "Hi"}],
                }
                headers = {"authorization": "Bearer test-key"}
                with pytest.raises(HTTPException) as exc_info:
                    await proxy_chat_completion(mock_request, body, headers)

                assert exc_info.value.status_code == 504
                detail = json.loads(exc_info.value.detail)
                assert detail["error"]["type"] == "timeout"

    @pytest.mark.asyncio
    async def test_connect_error(self, mock_request):
        import httpx
        from fastapi import HTTPException

        mock_client = _mock_async_client(post_side_effect=httpx.ConnectError("connection failed"))
        with patch("httpx.AsyncClient", return_value=mock_client):
            with patch(
                "app.config.settings.maas.api_base", "https://test.example.com/v2"
            ):
                body = {
                    "model": "xopglm5",
                    "messages": [{"role": "user", "content": "Hi"}],
                }
                headers = {"authorization": "Bearer test-key"}
                with pytest.raises(HTTPException) as exc_info:
                    await proxy_chat_completion(mock_request, body, headers)

                assert exc_info.value.status_code == 502
                detail = json.loads(exc_info.value.detail)
                assert detail["error"]["type"] == "connection_error"
