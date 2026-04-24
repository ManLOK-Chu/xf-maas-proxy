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
