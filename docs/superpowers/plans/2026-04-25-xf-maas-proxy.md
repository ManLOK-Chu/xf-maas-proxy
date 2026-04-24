# xf-maas-proxy Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an OpenAI API-compatible proxy service that forwards requests to Xunfei MaaS, with model name mapping and request/response adaptation.

**Architecture:** FastAPI async app with httpx client forwarding. Clean separation: config → models → mapper → proxy → routes. All request/response adaptation lives in mapper.py so backend format changes are isolated to one file.

**Tech Stack:** Python 3.11, FastAPI, httpx, Pydantic v2, PyYAML, pytest, pytest-asyncio, pytest-httpx

---

## File Structure

| File | Responsibility |
|------|---------------|
| `requirements.txt` | Python dependencies |
| `config.yaml` | Runtime configuration (API base, model mappings, server settings) |
| `app/__init__.py` | Package marker |
| `app/config.py` | Load and validate config.yaml via Pydantic Settings |
| `app/models.py` | Pydantic models for OpenAI-compatible request/response types |
| `app/errors.py` | Error exception class and MaaS error conversion |
| `app/mapper.py` | Model name mapping, request adaptation, response adaptation |
| `app/proxy.py` | httpx async forwarding to MaaS backend |
| `app/main.py` | FastAPI app, route handlers, dependency injection |
| `Dockerfile` | Multi-stage Docker build |
| `tests/test_config.py` | Config loading tests |
| `tests/test_models.py` | Pydantic model serialization tests |
| `tests/test_errors.py` | Error conversion tests |
| `tests/test_mapper.py` | Model mapping and request/response adaptation tests |
| `tests/test_proxy.py` | Proxy forwarding tests (mocked httpx) |
| `tests/test_main.py` | FastAPI route integration tests |

---

## Pre-Flight: Verify Environment

Run these once before starting Task 1 to ensure the environment is ready.

```bash
cd /Users/edmond/xf-maas-proxy
python -m venv .venv 2>/dev/null || true
source .venv/bin/activate
pip install --upgrade pip
```

---

## Task 1: Project Skeleton

Create the foundational files: dependencies, config, and package structure.

**Files:**
- Create: `requirements.txt`
- Create: `config.yaml`
- Create: `app/__init__.py`
- Create: `tests/__init__.py`

---

- [ ] **Step 1: Write requirements.txt**

```txt
fastapi>=0.110.0
uvicorn[standard]>=0.27.0
httpx>=0.27.0
pydantic>=2.0.0
pydantic-settings>=2.0.0
pyyaml>=6.0

# Dev dependencies
pytest>=8.0.0
pytest-asyncio>=0.23.0
pytest-httpx>=0.30.0
```

- [ ] **Step 2: Install dependencies**

Run:
```bash
source .venv/bin/activate
pip install -r requirements.txt
```

Expected: All packages install successfully.

- [ ] **Step 3: Write config.yaml**

```yaml
maas:
  api_base: "https://maas-api.cn-huabei-1.xf-yun.com/v2"
  default_model: "xopglm5"
  lora_id: "0"

models:
  gpt-4o: "xopglm5"
  gpt-4o-mini: "xopglm5"
  gpt-3.5-turbo: "xopglm5"

server:
  host: "0.0.0.0"
  port: 8000
  log_level: "info"
```

- [ ] **Step 4: Create package markers**

```bash
touch app/__init__.py
touch tests/__init__.py
```

- [ ] **Step 5: Commit**

```bash
git add requirements.txt config.yaml app/__init__.py tests/__init__.py
git commit -m "chore: project skeleton, deps, and config"
```

---

## Task 2: Configuration Layer

Build `app/config.py` to load and validate `config.yaml` using Pydantic Settings.

**Files:**
- Create: `app/config.py`
- Create: `tests/test_config.py`

---

- [ ] **Step 1: Write the failing test**

Create `tests/test_config.py`:

```python
import os
import tempfile
import pytest
from app.config import Settings, load_config


class TestLoadConfig:
    def test_load_config_from_yaml(self):
        yaml_content = """
maas:
  api_base: "https://example.com/v2"
  default_model: "test-model"
  lora_id: "1"

models:
  gpt-4o: "test-model"
  gpt-3.5-turbo: "another-model"

server:
  host: "127.0.0.1"
  port: 9000
  log_level: "debug"
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(yaml_content)
            temp_path = f.name

        try:
            settings = load_config(temp_path)
            assert settings.maas.api_base == "https://example.com/v2"
            assert settings.maas.default_model == "test-model"
            assert settings.maas.lora_id == "1"
            assert settings.models["gpt-4o"] == "test-model"
            assert settings.models["gpt-3.5-turbo"] == "another-model"
            assert settings.server.host == "127.0.0.1"
            assert settings.server.port == 9000
            assert settings.server.log_level == "debug"
        finally:
            os.unlink(temp_path)

    def test_default_config_path(self):
        # Should load from default "config.yaml" in current directory
        settings = load_config("config.yaml")
        assert settings.maas.api_base == "https://maas-api.cn-huabei-1.xf-yun.com/v2"
        assert "gpt-4o" in settings.models
```

- [ ] **Step 2: Run test to verify it fails**

Run:
```bash
pytest tests/test_config.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'app.config'`

- [ ] **Step 3: Write minimal implementation**

Create `app/config.py`:

```python
from pathlib import Path
from typing import Dict

import yaml
from pydantic import BaseModel


class MaasConfig(BaseModel):
    api_base: str
    default_model: str
    lora_id: str = "0"


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"


class Settings(BaseModel):
    maas: MaasConfig
    models: Dict[str, str]
    server: ServerConfig = ServerConfig()


def load_config(config_path: str = "config.yaml") -> Settings:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    return Settings(**data)


# Singleton instance, loaded on import
settings = load_config()
```

- [ ] **Step 4: Run test to verify it passes**

Run:
```bash
pytest tests/test_config.py -v
```

Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
git add app/config.py tests/test_config.py
git commit -m "feat: add config loading with pydantic validation"
```

---

## Task 3: Data Models

Build Pydantic models for OpenAI-compatible request/response types.

**Files:**
- Create: `app/models.py`
- Create: `tests/test_models.py`

---

- [ ] **Step 1: Write the failing test**

Create `tests/test_models.py`:

```python
import json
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
            tool_calls=[{"id": "call_1", "function": {"name": "get_weather", "arguments": "{}"}}],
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
```

- [ ] **Step 2: Run test to verify it fails**

Run:
```bash
pytest tests/test_models.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'app.models'`

- [ ] **Step 3: Write minimal implementation**

Create `app/models.py`:

```python
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: Literal["system", "user", "assistant", "tool"]
    content: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    name: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    messages: List[ChatMessage]
    temperature: Optional[float] = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=4096, ge=1)
    stream: Optional[bool] = False
    stop: Optional[Union[str, List[str]]] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = "auto"
    response_format: Optional[Dict[str, Any]] = None


class Usage(BaseModel):
    model_config = ConfigDict(extra="allow")

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class Choice(BaseModel):
    model_config = ConfigDict(extra="allow")

    index: int = 0
    message: ChatMessage
    finish_reason: Optional[str] = None


class ChatCompletionResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[Choice]
    usage: Optional[Usage] = None
```

- [ ] **Step 4: Run test to verify it passes**

Run:
```bash
pytest tests/test_models.py -v
```

Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
git add app/models.py tests/test_models.py
git commit -m "feat: add OpenAI-compatible pydantic models"
```

---

## Task 4: Error Handling Layer

Build error exception and MaaS error conversion.

**Files:**
- Create: `app/errors.py`
- Create: `tests/test_errors.py`

---

- [ ] **Step 1: Write the failing test**

Create `tests/test_errors.py`:

```python
import json
import pytest
from fastapi import HTTPException
from httpx import Response

from app.errors import OpenAIError, convert_maas_error


class TestOpenAIError:
    def test_error_creation(self):
        err = OpenAIError(message="Bad request", type="invalid_request_error", code="400")
        assert err.message == "Bad request"
        assert err.type == "invalid_request_error"
        assert err.code == "400"

    def test_error_without_code(self):
        err = OpenAIError(message="Unknown error", type="api_error")
        assert err.code is None


class TestConvertMaasError:
    def test_convert_json_error(self):
        mock_response = Response(
            status_code=401,
            json={"error": "invalid_api_key", "message": "API key is invalid"},
        )
        exc = convert_maas_error(mock_response)
        assert isinstance(exc, HTTPException)
        assert exc.status_code == 401
        error_body = json.loads(exc.detail) if isinstance(exc.detail, str) else exc.detail
        assert "error" in error_body
        assert error_body["error"]["message"] == "API key is invalid"
        assert error_body["error"]["type"] == "authentication_error"

    def test_convert_plain_text_error(self):
        mock_response = Response(
            status_code=500,
            text="Internal Server Error",
        )
        exc = convert_maas_error(mock_response)
        assert isinstance(exc, HTTPException)
        assert exc.status_code == 500
        error_body = json.loads(exc.detail) if isinstance(exc.detail, str) else exc.detail
        assert error_body["error"]["message"] == "Internal Server Error"
        assert error_body["error"]["type"] == "api_error"

    def test_convert_empty_body(self):
        mock_response = Response(status_code=502, text="")
        exc = convert_maas_error(mock_response)
        assert exc.status_code == 502
        error_body = json.loads(exc.detail) if isinstance(exc.detail, str) else exc.detail
        assert error_body["error"]["type"] == "api_error"
```

- [ ] **Step 2: Run test to verify it fails**

Run:
```bash
pytest tests/test_errors.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'app.errors'`

- [ ] **Step 3: Write minimal implementation**

Create `app/errors.py`:

```python
import json
from typing import Optional

from fastapi import HTTPException
from httpx import Response


class OpenAIError(Exception):
    """Represents an OpenAI-compatible error."""

    def __init__(self, message: str, type: str, code: Optional[str] = None):
        self.message = message
        self.type = type
        self.code = code
        super().__init__(message)


def convert_maas_error(maas_response: Response) -> HTTPException:
    """Convert a MaaS error response to an OpenAI-compatible HTTPException."""
    status_code = maas_response.status_code

    # Default error values
    message = "An error occurred"
    error_type = "api_error"
    code = str(status_code)

    # Try to parse JSON error body
    try:
        error_data = maas_response.json()
        if isinstance(error_data, dict):
            # MaaS may return error in various formats
            if "message" in error_data:
                message = error_data["message"]
            elif "error" in error_data and isinstance(error_data["error"], str):
                message = error_data["error"]
            elif "error" in error_data and isinstance(error_data["error"], dict):
                err_dict = error_data["error"]
                message = err_dict.get("message", message)
                code = err_dict.get("code", code)
    except (json.JSONDecodeError, ValueError):
        # Not JSON, use text body
        text = maas_response.text
        if text:
            message = text

    # Map HTTP status to OpenAI error type
    if status_code == 401:
        error_type = "authentication_error"
    elif status_code == 429:
        error_type = "rate_limit_error"
    elif status_code == 400:
        error_type = "invalid_request_error"
    elif status_code >= 500:
        error_type = "api_error"
    elif status_code == 404:
        error_type = "not_found_error"

    error_body = {
        "error": {
            "message": message,
            "type": error_type,
            "code": code,
        }
    }

    return HTTPException(status_code=status_code, detail=json.dumps(error_body))
```

- [ ] **Step 4: Run test to verify it passes**

Run:
```bash
pytest tests/test_errors.py -v
```

Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
git add app/errors.py tests/test_errors.py
git commit -m "feat: add OpenAI-compatible error handling"
```

---

## Task 5: Mapper Layer

Build model name mapping and request/response adaptation.

**Files:**
- Create: `app/mapper.py`
- Create: `tests/test_mapper.py`

---

- [ ] **Step 1: Write the failing test**

Create `tests/test_mapper.py`:

```python
import json
import pytest
from unittest.mock import patch

from app.config import Settings, MaasConfig, ServerConfig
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
```

- [ ] **Step 2: Run test to verify it fails**

Run:
```bash
pytest tests/test_mapper.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'app.mapper'`

- [ ] **Step 3: Write minimal implementation**

Create `app/mapper.py`:

```python
import json
from typing import Any, Dict

from app.config import settings
from app.models import ChatCompletionRequest, ChatCompletionResponse

# Load model mapping from config
MODEL_MAP = settings.models


def map_model_name(openai_model: str) -> str:
    """Map an OpenAI model name to a Xunfei MaaS model ID.

    If the model name is not in the mapping, return it as-is
    (allows direct use of MaaS model IDs).
    """
    return MODEL_MAP.get(openai_model, openai_model)


def adapt_request(body: ChatCompletionRequest) -> Dict[str, Any]:
    """Adapt an OpenAI-style request to MaaS-compatible format.

    1. Map model name
    2. Flatten extra_body fields (response_format, stop, etc.)
    3. Filter out unsupported fields (stream_options)
    """
    data = body.model_dump(exclude_unset=False, by_alias=False)

    # Map model name
    data["model"] = map_model_name(data["model"])

    # Remove stream_options as MaaS handles usage differently
    if "stream_options" in data:
        del data["stream_options"]

    # Messages are already in OpenAI format which MaaS supports
    return data


def adapt_response(maas_response: Dict[str, Any]) -> ChatCompletionResponse:
    """Convert a MaaS non-streaming response to OpenAI-compatible format.

    MaaS already returns a mostly OpenAI-compatible format, so this
    mainly ensures proper Pydantic validation.
    """
    return ChatCompletionResponse(**maas_response)


def adapt_stream_chunk(maas_chunk: Dict[str, Any] | None) -> str:
    """Convert a MaaS SSE chunk to OpenAI-compatible SSE format.

    Returns a properly formatted SSE data line.
    If chunk is None, returns the [DONE] terminator.
    """
    if maas_chunk is None:
        return "data: [DONE]\n\n"

    data_line = f"data: {json.dumps(maas_chunk, ensure_ascii=False)}\n\n"
    return data_line
```

- [ ] **Step 4: Run test to verify it passes**

Run:
```bash
pytest tests/test_mapper.py -v
```

Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
git add app/mapper.py tests/test_mapper.py
git commit -m "feat: add model mapping and request/response adaptation"
```

---

## Task 6: Proxy Layer

Build async HTTP forwarding to MaaS backend.

**Files:**
- Create: `app/proxy.py`
- Create: `tests/test_proxy.py`

---

- [ ] **Step 1: Write the failing test**

Create `tests/test_proxy.py`:

```python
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
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            },
        )

        with patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=mock_response):
            with patch("app.config.settings.maas.api_base", "https://test.example.com/v2"):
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

        with patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=mock_response):
            with patch("app.config.settings.maas.api_base", "https://test.example.com/v2"):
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

        with patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=mock_response):
            with patch("app.config.settings.maas.api_base", "https://test.example.com/v2"):
                body = {"model": "xopglm5", "messages": [{"role": "user", "content": "Hi"}]}
                headers = {"authorization": "Bearer test-key"}

                from fastapi import HTTPException
                with pytest.raises(HTTPException) as exc_info:
                    await proxy_chat_completion(mock_request, body, headers)

                assert exc_info.value.status_code == 401
```

- [ ] **Step 2: Run test to verify it fails**

Run:
```bash
pytest tests/test_proxy.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'app.proxy'`

- [ ] **Step 3: Write minimal implementation**

Create `app/proxy.py`:

```python
import json
from typing import Any, Dict

import httpx
from fastapi import HTTPException, Request
from starlette.responses import StreamingResponse

from app.config import settings
from app.errors import convert_maas_error
from app.mapper import adapt_response, adapt_stream_chunk


async def proxy_chat_completion(
    request: Request,
    body: Dict[str, Any],
    headers: Dict[str, str],
) -> Dict[str, Any] | StreamingResponse:
    """Forward a chat completion request to the MaaS backend.

    Args:
        request: The incoming FastAPI request
        body: The adapted request body
        headers: Headers to forward (including Authorization)

    Returns:
        For non-streaming: dict containing the response
        For streaming: StreamingResponse for SSE
    """
    is_stream = body.get("stream", False)

    # Prepare headers for MaaS
    forward_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json" if not is_stream else "text/event-stream",
    }
    if "authorization" in headers:
        forward_headers["Authorization"] = headers["authorization"]

    # Add lora_id from config as extra header if needed
    if settings.maas.lora_id and settings.maas.lora_id != "0":
        forward_headers["lora_id"] = settings.maas.lora_id

    async with httpx.AsyncClient(timeout=300.0) as client:
        try:
            response = await client.post(
                url=f"{settings.maas.api_base}/chat/completions",
                json=body,
                headers=forward_headers,
            )
        except httpx.TimeoutException:
            raise HTTPException(status_code=504, detail=json.dumps({
                "error": {"message": "Gateway timeout", "type": "timeout", "code": "504"}
            }))
        except httpx.ConnectError:
            raise HTTPException(status_code=502, detail=json.dumps({
                "error": {"message": "Bad gateway", "type": "connection_error", "code": "502"}
            }))

    if response.status_code >= 400:
        raise convert_maas_error(response)

    if is_stream:
        return StreamingResponse(
            _stream_response(response),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )

    # Non-streaming: parse and adapt response
    response_data = response.json()
    return adapt_response(response_data).model_dump()


async def _stream_response(response: httpx.Response):
    """Async generator that yields SSE-formatted chunks from MaaS stream."""
    async for line in response.aiter_lines():
        if not line.strip():
            continue

        try:
            chunk = json.loads(line)
            yield adapt_stream_chunk(chunk)
        except json.JSONDecodeError:
            # If line is not valid JSON, skip or yield as-is
            continue

    # Yield [DONE] terminator
    yield adapt_stream_chunk(None)
```

- [ ] **Step 4: Run test to verify it passes**

Run:
```bash
pytest tests/test_proxy.py -v
```

Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
git add app/proxy.py tests/test_proxy.py
git commit -m "feat: add async proxy layer with streaming support"
```

---

## Task 7: FastAPI Routes

Build the main FastAPI application with all routes.

**Files:**
- Create: `app/main.py`
- Create: `tests/test_main.py`

---

- [ ] **Step 1: Write the failing test**

Create `tests/test_main.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run:
```bash
pytest tests/test_main.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'app.main'`

- [ ] **Step 3: Write minimal implementation**

Create `app/main.py`:

```python
from typing import Any, Dict

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.config import settings
from app.mapper import adapt_request
from app.models import ChatCompletionRequest
from app.proxy import proxy_chat_completion

app = FastAPI(
    title="xf-maas-proxy",
    description="OpenAI API-compatible proxy for Xunfei MaaS",
    version="1.0.0",
)


@app.get("/health")
async def health():
    """Health check endpoint for Docker/Kubernetes."""
    return {"status": "ok"}


@app.get("/v1/models")
async def list_models():
    """Return the list of available models in OpenAI-compatible format."""
    models_data = []
    for idx, (openai_name, maas_id) in enumerate(settings.models.items()):
        models_data.append({
            "id": openai_name,
            "object": "model",
            "created": 1700000000,
            "owned_by": "xf-maas",
        })

    return {
        "object": "list",
        "data": models_data,
    }


@app.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    body: ChatCompletionRequest,
    authorization: str = Header(default=None),
):
    """Chat completions proxy endpoint.

    Accepts OpenAI-compatible requests, adapts them for MaaS,
    and returns OpenAI-compatible responses.
    """
    # Adapt request for MaaS
    adapted_body = adapt_request(body)

    # Prepare headers
    headers = {}
    if authorization:
        headers["authorization"] = authorization

    # Forward to proxy
    result = await proxy_chat_completion(request, adapted_body, headers)

    if isinstance(result, StreamingResponse):
        return result

    return JSONResponse(content=result)
```

- [ ] **Step 4: Run test to verify it passes**

Run:
```bash
pytest tests/test_main.py -v
```

Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
git add app/main.py tests/test_main.py
git commit -m "feat: add FastAPI routes for models and chat completions"
```

---

## Task 8: Dockerfile

Build the Docker image for deployment.

**Files:**
- Create: `Dockerfile`

---

- [ ] **Step 1: Write Dockerfile**

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (for layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app/ ./app/
COPY config.yaml .

# Expose the server port
EXPOSE 8000

# Run the server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--log-level", "info"]
```

- [ ] **Step 2: Verify Docker build (optional, if Docker is available)**

Run:
```bash
docker build -t xf-maas-proxy:test .
```

Expected: Image builds successfully.

- [ ] **Step 3: Commit**

```bash
git add Dockerfile
git commit -m "chore: add Dockerfile for containerized deployment"
```

---

## Task 9: Final Integration & Cleanup

Run the full test suite, update README, and verify everything works.

**Files:**
- Modify: `README.md`

---

- [ ] **Step 1: Run full test suite**

Run:
```bash
pytest tests/ -v
```

Expected: All tests PASS.

- [ ] **Step 2: Verify type checking (optional)**

Run:
```bash
python -m py_compile app/config.py app/models.py app/errors.py app/mapper.py app/proxy.py app/main.py
```

Expected: No errors.

- [ ] **Step 3: Start server and quick smoke test**

In one terminal:
```bash
source .venv/bin/activate
uvicorn app.main:app --reload
```

In another terminal:
```bash
curl http://localhost:8000/health
curl http://localhost:8000/v1/models
```

Expected: Both return valid JSON responses.

- [ ] **Step 4: Update README.md**

Write a concise README covering:
- What the project is
- How to install dependencies
- How to configure (`config.yaml`)
- How to run locally (`uvicorn app.main:app --reload`)
- How to build and run with Docker
- How to use with OpenAI SDK

- [ ] **Step 5: Final commit**

```bash
git add README.md
git commit -m "docs: add README with usage and deployment instructions"
```

---

## Self-Review Checklist

### 1. Spec Coverage

| Spec Requirement | Plan Task |
|-----------------|-----------|
| FastAPI async app | Task 7 (`app/main.py`) |
| Config loading from YAML | Task 2 (`app/config.py`) |
| Model name mapping | Task 5 (`app/mapper.py`) |
| Request adaptation | Task 5 (`app/mapper.py`) |
| Response adaptation (non-streaming) | Task 5 (`app/mapper.py`) |
| Response adaptation (streaming SSE) | Task 5-6 (`app/mapper.py`, `app/proxy.py`) |
| Error format conversion | Task 4 (`app/errors.py`) |
| `/v1/models` endpoint | Task 7 (`app/main.py`) |
| `/v1/chat/completions` endpoint | Task 7 (`app/main.py`) |
| `/health` endpoint | Task 7 (`app/main.py`) |
| Docker deployment | Task 8 (`Dockerfile`) |
| httpx async forwarding | Task 6 (`app/proxy.py`) |
| Pydantic models for OpenAI compat | Task 3 (`app/models.py`) |

**All spec requirements covered.** No gaps found.

### 2. Placeholder Scan

- No "TBD", "TODO", or "implement later" found
- No vague instructions like "add appropriate error handling"
- All test code is complete with assertions
- All implementation code is complete with full logic
- No "Similar to Task N" references

### 3. Type Consistency

| Type/Function | Defined In | Used In | Status |
|--------------|-----------|---------|--------|
| `Settings` | Task 2 (`app/config.py`) | Task 2, 5, 6, 7 | Consistent |
| `ChatCompletionRequest` | Task 3 (`app/models.py`) | Task 3, 5, 7 | Consistent |
| `ChatCompletionResponse` | Task 3 (`app/models.py`) | Task 3, 5, 6 | Consistent |
| `OpenAIError` | Task 4 (`app/errors.py`) | Task 4 | Consistent |
| `convert_maas_error` | Task 4 (`app/errors.py`) | Task 4, 6 | Consistent |
| `map_model_name` | Task 5 (`app/mapper.py`) | Task 5, 6, 7 | Consistent |
| `adapt_request` | Task 5 (`app/mapper.py`) | Task 5, 7 | Consistent |
| `adapt_response` | Task 5 (`app/mapper.py`) | Task 5, 6 | Consistent |
| `adapt_stream_chunk` | Task 5 (`app/mapper.py`) | Task 5, 6 | Consistent |
| `proxy_chat_completion` | Task 6 (`app/proxy.py`) | Task 6, 7 | Consistent |

**All types and signatures consistent across tasks.**
