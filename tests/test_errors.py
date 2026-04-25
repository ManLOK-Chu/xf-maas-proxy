import json
import pytest
from fastapi import HTTPException
from httpx import Response

from app.errors import OpenAIError, convert_maas_error


class TestOpenAIError:
    def test_error_creation(self):
        err = OpenAIError(
            message="Bad request", type="invalid_request_error", code="400"
        )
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
        error_body = (
            json.loads(exc.detail) if isinstance(exc.detail, str) else exc.detail
        )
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
        error_body = (
            json.loads(exc.detail) if isinstance(exc.detail, str) else exc.detail
        )
        assert error_body["error"]["message"] == "Internal Server Error"
        assert error_body["error"]["type"] == "api_error"

    def test_convert_empty_body(self):
        mock_response = Response(status_code=502, text="")
        exc = convert_maas_error(mock_response)
        assert exc.status_code == 502
        error_body = (
            json.loads(exc.detail) if isinstance(exc.detail, str) else exc.detail
        )
        assert error_body["error"]["type"] == "api_error"

    def test_convert_nested_json_error(self):
        mock_response = Response(
            status_code=400,
            json={"error": {"message": "Invalid parameter", "code": "invalid_param"}},
        )
        exc = convert_maas_error(mock_response)
        assert exc.status_code == 400
        error_body = json.loads(exc.detail)
        assert error_body["error"]["message"] == "Invalid parameter"
        assert error_body["error"]["code"] == "invalid_param"
        assert error_body["error"]["type"] == "invalid_request_error"

    def test_convert_400_error(self):
        mock_response = Response(
            status_code=400,
            json={"message": "Bad request"},
        )
        exc = convert_maas_error(mock_response)
        assert exc.status_code == 400
        error_body = json.loads(exc.detail)
        assert error_body["error"]["type"] == "invalid_request_error"

    def test_convert_404_error(self):
        mock_response = Response(
            status_code=404,
            text="Not found",
        )
        exc = convert_maas_error(mock_response)
        assert exc.status_code == 404
        error_body = json.loads(exc.detail)
        assert error_body["error"]["type"] == "not_found_error"
