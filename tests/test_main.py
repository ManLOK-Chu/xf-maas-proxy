import json
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, AsyncMock

from app.main import app


client = TestClient(app)


class TestHealthEndpoint:
    def test_health_check(self):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


class TestListModels:
    def test_list_models(self):
        with patch("app.config.settings.models", {"gpt-4o": "xopglm5", "gpt-3.5-turbo": "xopglm5"}):
            response = client.get("/v1/models")
            assert response.status_code == 200
            data = response.json()
            assert data["object"] == "list"
            assert len(data["data"]) == 2
            assert data["data"][0]["id"] == "gpt-4o"
            assert data["data"][0]["object"] == "model"


class TestChatCompletions:
    def test_non_streaming_chat(self):
        mock_proxy_response = {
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
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        }

        with patch("app.main.proxy_chat_completion", new_callable=AsyncMock, return_value=mock_proxy_response):
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "Hello"}],
                },
                headers={"Authorization": "Bearer test-key"},
            )
            assert response.status_code == 200
            data = response.json()
            assert data["choices"][0]["message"]["content"] == "Hello!"

    def test_chat_without_auth_header(self):
        mock_proxy_response = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "xopglm5",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hi!"},
                    "finish_reason": "stop",
                }
            ],
        }

        with patch("app.main.proxy_chat_completion", new_callable=AsyncMock, return_value=mock_proxy_response):
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            )
            assert response.status_code == 200

    def test_invalid_request_body(self):
        response = client.post(
            "/v1/chat/completions",
            json={"model": "gpt-4o"},  # missing messages
            headers={"Authorization": "Bearer test-key"},
        )
        assert response.status_code == 422

    def test_streaming_chat(self):
        from starlette.responses import StreamingResponse

        async def mock_stream():
            yield b"data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n"
            yield b"data: [DONE]\n\n"

        mock_response = StreamingResponse(
            mock_stream(),
            media_type="text/event-stream",
        )

        with patch("app.main.proxy_chat_completion", new_callable=AsyncMock, return_value=mock_response):
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "stream": True,
                },
                headers={"Authorization": "Bearer test-key"},
            )
            assert response.status_code == 200
            assert "text/event-stream" in response.headers.get("content-type", "")
