import json
import pytest
from fastapi import Request
from starlette.datastructures import Headers
from httpx import Response as HttpxResponse

from app.proxy import proxy_chat_completion
from unittest.mock import AsyncMock, patch, MagicMock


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

        with patch(
            "httpx.AsyncClient.post", new_callable=AsyncMock, return_value=mock_response
        ):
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

        with patch(
            "httpx.AsyncClient.post", new_callable=AsyncMock, return_value=mock_response
        ):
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

        with patch(
            "httpx.AsyncClient.post", new_callable=AsyncMock, return_value=mock_response
        ):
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
