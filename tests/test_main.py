from fastapi.testclient import TestClient
from unittest.mock import patch, AsyncMock

from app.main import app


class TestHealthEndpoint:
    def test_health_check(self):
        with TestClient(app) as client:
            response = client.get("/health")
            assert response.status_code == 200
            assert response.json() == {"status": "ok"}


class TestListModels:
    def test_list_models(self):
        with patch(
            "app.config.settings.models",
            {"gpt-4o": "xopglm5", "gpt-3.5-turbo": "xopglm5"},
        ):
            with patch("app.config.settings.anthropic", None):
                with TestClient(app) as client:
                    response = client.get("/v1/models")
                    assert response.status_code == 200
                    data = response.json()
                    assert data["object"] == "list"
                    assert len(data["data"]) == 2
                    assert data["data"][0]["id"] == "gpt-4o"
                    assert data["data"][0]["object"] == "model"

    def test_list_models_with_anthropic(self):
        from app.config import AnthropicConfig

        anthropic_cfg = AnthropicConfig(api_base="https://api.anthropic.com/v1")
        with patch("app.config.settings.models", {"gpt-4o": "xopglm5"}):
            with patch("app.config.settings.anthropic", anthropic_cfg):
                with TestClient(app) as client:
                    response = client.get("/v1/models")
                    assert response.status_code == 200
                    data = response.json()
                    # Should include MaaS models + Anthropic models
                    maas_models = [m for m in data["data"] if m["owned_by"] == "xf-maas"]
                    anthropic_models = [
                        m for m in data["data"] if m["owned_by"] == "anthropic"
                    ]
                    assert len(maas_models) == 1
                    assert len(anthropic_models) > 0
                    assert anthropic_models[0]["id"].startswith("anthropic-")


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

        with patch(
            "app.main.proxy_chat_completion",
            new_callable=AsyncMock,
            return_value=mock_proxy_response,
        ):
            with TestClient(app) as client:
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

        with patch(
            "app.main.proxy_chat_completion",
            new_callable=AsyncMock,
            return_value=mock_proxy_response,
        ):
            with TestClient(app) as client:
                response = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "gpt-4o",
                        "messages": [{"role": "user", "content": "Hello"}],
                    },
                )
                assert response.status_code == 200

    def test_invalid_request_body(self):
        with TestClient(app) as client:
            response = client.post(
                "/v1/chat/completions",
                json={"model": "gpt-4o"},  # missing messages
                headers={"Authorization": "Bearer test-key"},
            )
            assert response.status_code == 422

    def test_anthropic_routing(self):
        """When model starts with 'anthropic-', the request should be routed to Anthropic."""
        mock_proxy_response = {
            "id": "msg_01",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "anthropic-3-5-sonnet-20241022",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello from Claude!"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        }

        with patch(
            "app.main.proxy_anthropic_chat_completion",
            new_callable=AsyncMock,
            return_value=mock_proxy_response,
        ):
            with TestClient(app) as client:
                response = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "anthropic-3-5-sonnet-20241022",
                        "messages": [{"role": "user", "content": "Hello"}],
                    },
                    headers={"Authorization": "Bearer test-key"},
                )
                assert response.status_code == 200
                data = response.json()
                assert data["choices"][0]["message"]["content"] == "Hello from Claude!"

    def test_anthropic_routing_with_model_mapping(self):
        """Model name should be mapped before sending to Anthropic, and original name restored in response."""
        mock_proxy_response = {
            "id": "msg_01",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "anthropic-glm-51",  # original model restored
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello from Claude!"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        }

        with patch(
            "app.main.proxy_anthropic_chat_completion",
            new_callable=AsyncMock,
            return_value=mock_proxy_response,
        ) as mock_proxy:
            with TestClient(app) as client:
                with patch("app.config.settings.models", {"anthropic-glm-51": "claude-3-5-sonnet-20241022"}):
                    response = client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "anthropic-glm-51",
                            "messages": [{"role": "user", "content": "Hello"}],
                        },
                        headers={"Authorization": "Bearer test-key"},
                    )
                    assert response.status_code == 200
                    data = response.json()
                    assert data["model"] == "anthropic-glm-51"
                    # Verify the mapped model was passed to proxy
                    call_args = mock_proxy.call_args
                    assert call_args.kwargs["original_model"] == "anthropic-glm-51"
                    forwarded_body = call_args.args[2]
                    assert forwarded_body["model"] == "claude-3-5-sonnet-20241022"

    def test_anthropic_routing_disabled_when_not_configured(self):
        """When anthropic is not configured, anthropic models should still route to MaaS."""
        mock_proxy_response = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "anthropic-3-5-sonnet-20241022",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello!"},
                    "finish_reason": "stop",
                }
            ],
        }

        with patch("app.config.settings.anthropic", None):
            with patch(
                "app.main.proxy_chat_completion",
                new_callable=AsyncMock,
                return_value=mock_proxy_response,
            ):
                with TestClient(app) as client:
                    response = client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "anthropic-3-5-sonnet-20241022",
                            "messages": [{"role": "user", "content": "Hello"}],
                        },
                        headers={"Authorization": "Bearer test-key"},
                    )
                    assert response.status_code == 200

    def test_streaming_chat(self):
        from starlette.responses import StreamingResponse

        async def mock_stream():
            yield b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
            yield b"data: [DONE]\n\n"

        mock_response = StreamingResponse(
            mock_stream(),
            media_type="text/event-stream",
        )

        with patch(
            "app.main.proxy_chat_completion",
            new_callable=AsyncMock,
            return_value=mock_response,
        ):
            with TestClient(app) as client:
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
