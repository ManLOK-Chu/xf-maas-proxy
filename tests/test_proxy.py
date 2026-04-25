import json
import pytest
from fastapi import Request
from httpx import Response as HttpxResponse

from app.proxy import proxy_chat_completion, _stream_response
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
        with patch(
            "app.config.settings.maas.api_base", "https://test.example.com/v2"
        ):
            body = {
                "model": "xopglm5",
                "messages": [{"role": "user", "content": "Hi"}],
            }
            headers = {"authorization": "Bearer test-key"}
            result = await proxy_chat_completion(mock_client, mock_request, body, headers)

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
        with patch(
            "app.config.settings.maas.api_base", "https://test.example.com/v2"
        ):
            body = {
                "model": "xopglm5",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            }
            headers = {"authorization": "Bearer test-key"}
            result = await proxy_chat_completion(mock_client, mock_request, body, headers)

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
                await proxy_chat_completion(mock_client, mock_request, body, headers)

            assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_timeout_error(self, mock_request):
        import httpx
        from fastapi import HTTPException

        mock_client = _mock_async_client(post_side_effect=httpx.TimeoutException("timeout"))
        with patch(
            "app.config.settings.maas.api_base", "https://test.example.com/v2"
        ):
            body = {
                "model": "xopglm5",
                "messages": [{"role": "user", "content": "Hi"}],
            }
            headers = {"authorization": "Bearer test-key"}
            with pytest.raises(HTTPException) as exc_info:
                await proxy_chat_completion(mock_client, mock_request, body, headers)

            assert exc_info.value.status_code == 504
            detail = json.loads(exc_info.value.detail)
            assert detail["error"]["type"] == "timeout"

    @pytest.mark.asyncio
    async def test_connect_error(self, mock_request):
        import httpx
        from fastapi import HTTPException

        mock_client = _mock_async_client(post_side_effect=httpx.ConnectError("connection failed"))
        with patch(
            "app.config.settings.maas.api_base", "https://test.example.com/v2"
        ):
            body = {
                "model": "xopglm5",
                "messages": [{"role": "user", "content": "Hi"}],
            }
            headers = {"authorization": "Bearer test-key"}
            with pytest.raises(HTTPException) as exc_info:
                await proxy_chat_completion(mock_client, mock_request, body, headers)

            assert exc_info.value.status_code == 502
            detail = json.loads(exc_info.value.detail)
            assert detail["error"]["type"] == "connection_error"


class TestStreamResponse:
    @pytest.mark.asyncio
    async def test_reasoning_content_backfill(self):
        async def mock_aiter_lines():
            yield 'data: {"choices":[{"delta":{"content":"","reasoning_content":"thinking"}}]}'

        mock_response = MagicMock()
        mock_response.aiter_lines = mock_aiter_lines

        chunks = []
        async for chunk in _stream_response(mock_response):
            chunks.append(chunk)

        assert len(chunks) == 2  # content chunk + [DONE]
        first = json.loads(chunks[0].split("data: ")[1])
        delta = first["choices"][0]["delta"]
        assert delta["content"] == "thinking"
        assert "reasoning_content" not in delta
        assert chunks[1] == "data: [DONE]\n\n"

    @pytest.mark.asyncio
    async def test_role_deduplication(self):
        async def mock_aiter_lines():
            yield 'data: {"choices":[{"delta":{"role":"assistant","content":"Hello"}}]}'
            yield 'data: {"choices":[{"delta":{"role":"assistant","content":" world"}}]}'

        mock_response = MagicMock()
        mock_response.aiter_lines = mock_aiter_lines

        chunks = []
        async for chunk in _stream_response(mock_response):
            chunks.append(chunk)

        assert len(chunks) == 3
        first = json.loads(chunks[0].split("data: ")[1])
        second = json.loads(chunks[1].split("data: ")[1])
        assert first["choices"][0]["delta"]["role"] == "assistant"
        assert "role" not in second["choices"][0]["delta"]
        assert chunks[2] == "data: [DONE]\n\n"

    @pytest.mark.asyncio
    async def test_empty_usage_cleanup(self):
        async def mock_aiter_lines():
            yield 'data: {"choices":[{"delta":{"content":"Hi"}}],"usage":{"prompt_tokens":0,"completion_tokens":0}}'

        mock_response = MagicMock()
        mock_response.aiter_lines = mock_aiter_lines

        chunks = []
        async for chunk in _stream_response(mock_response):
            chunks.append(chunk)

        assert len(chunks) == 2
        first = json.loads(chunks[0].split("data: ")[1])
        assert "usage" not in first

    @pytest.mark.asyncio
    async def test_done_terminator(self):
        async def mock_aiter_lines():
            yield 'data: {"choices":[{"delta":{"content":"Hello"}}]}'

        mock_response = MagicMock()
        mock_response.aiter_lines = mock_aiter_lines

        chunks = []
        async for chunk in _stream_response(mock_response):
            chunks.append(chunk)

        assert len(chunks) == 2
        assert chunks[-1] == "data: [DONE]\n\n"

    @pytest.mark.asyncio
    async def test_explicit_done_not_duplicated(self):
        async def mock_aiter_lines():
            yield 'data: {"choices":[{"delta":{"content":"Hello"}}]}'
            yield "data: [DONE]"

        mock_response = MagicMock()
        mock_response.aiter_lines = mock_aiter_lines

        chunks = []
        async for chunk in _stream_response(mock_response):
            chunks.append(chunk)

        done_count = sum(1 for c in chunks if c == "data: [DONE]\n\n")
        assert done_count == 1
        assert chunks[-1] == "data: [DONE]\n\n"
