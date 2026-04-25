import json
import pytest
import httpx
from fastapi import HTTPException

from app.http_utils import convert_http_exception, make_sse_streaming_response


class TestConvertHttpException:
    def test_timeout_exception_returns_504(self):
        exc = httpx.TimeoutException("Request timed out")
        result = convert_http_exception(exc)
        assert isinstance(result, HTTPException)
        assert result.status_code == 504
        detail = json.loads(result.detail)
        assert detail["error"]["message"] == "Gateway timeout"
        assert detail["error"]["type"] == "timeout"
        assert detail["error"]["code"] == "504"

    def test_pool_timeout_returns_504(self):
        exc = httpx.PoolTimeout("Pool timed out")
        result = convert_http_exception(exc)
        assert isinstance(result, HTTPException)
        assert result.status_code == 504
        detail = json.loads(result.detail)
        assert detail["error"]["message"] == "Gateway timeout"
        assert detail["error"]["type"] == "timeout"
        assert detail["error"]["code"] == "504"

    def test_connect_error_returns_502(self):
        exc = httpx.ConnectError("Connection failed")
        result = convert_http_exception(exc)
        assert isinstance(result, HTTPException)
        assert result.status_code == 502
        detail = json.loads(result.detail)
        assert detail["error"]["message"] == "Bad gateway"
        assert detail["error"]["type"] == "connection_error"
        assert detail["error"]["code"] == "502"

    def test_read_error_returns_502(self):
        exc = httpx.ReadError("Read failed")
        result = convert_http_exception(exc)
        assert isinstance(result, HTTPException)
        assert result.status_code == 502
        detail = json.loads(result.detail)
        assert detail["error"]["message"] == "Bad gateway"
        assert detail["error"]["type"] == "connection_error"
        assert detail["error"]["code"] == "502"

    def test_write_error_returns_502(self):
        exc = httpx.WriteError("Write failed")
        result = convert_http_exception(exc)
        assert isinstance(result, HTTPException)
        assert result.status_code == 502
        detail = json.loads(result.detail)
        assert detail["error"]["message"] == "Bad gateway"
        assert detail["error"]["type"] == "connection_error"
        assert detail["error"]["code"] == "502"

    def test_remote_protocol_error_returns_502(self):
        exc = httpx.RemoteProtocolError("Protocol error")
        result = convert_http_exception(exc)
        assert isinstance(result, HTTPException)
        assert result.status_code == 502
        detail = json.loads(result.detail)
        assert detail["error"]["message"] == "Bad gateway"
        assert detail["error"]["type"] == "connection_error"
        assert detail["error"]["code"] == "502"


class TestMakeSseStreamingResponse:
    @pytest.mark.asyncio
    async def test_default_media_type(self):
        async def dummy_generator():
            yield "data: test\n\n"

        response = make_sse_streaming_response(dummy_generator())
        assert response.media_type == "text/event-stream"
        body = "".join([chunk async for chunk in response.body_iterator])
        assert body == "data: test\n\n"
        assert response.headers["Cache-Control"] == "no-cache"
        assert response.headers["Connection"] == "keep-alive"
        assert response.headers["X-Accel-Buffering"] == "no"

    @pytest.mark.asyncio
    async def test_custom_media_type(self):
        async def dummy_generator():
            yield "data: test\n\n"

        response = make_sse_streaming_response(dummy_generator(), media_type="application/octet-stream")
        assert response.media_type == "application/octet-stream"
        body = "".join([chunk async for chunk in response.body_iterator])
        assert body == "data: test\n\n"
        assert response.headers["Cache-Control"] == "no-cache"
