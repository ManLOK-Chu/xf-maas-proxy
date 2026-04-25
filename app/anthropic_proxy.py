import json
import logging
from typing import Any, Dict

import httpx
from fastapi import HTTPException, Request

from app.config import settings
from app.anthropic_mapper import adapt_anthropic_response, _stream_anthropic_response
from app.http_utils import convert_http_exception, make_sse_streaming_response

logger = logging.getLogger(__name__)


def _extract_api_key(headers: Dict[str, str]) -> str:
    """Extract API key from Authorization header or config."""
    auth = headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:]
    if settings.anthropic and settings.anthropic.api_key:
        return settings.anthropic.api_key
    return ""


def _convert_anthropic_error(response: httpx.Response) -> HTTPException:
    """Convert an Anthropic error response to an OpenAI-compatible HTTPException."""
    status_code = response.status_code
    message = "An error occurred"
    error_type = "api_error"
    code = str(status_code)

    try:
        error_data = response.json()
        if isinstance(error_data, dict):
            err = error_data.get("error", {})
            if isinstance(err, dict):
                message = err.get("message", message)
                error_type = err.get("type", error_type)
    except (json.JSONDecodeError, ValueError):
        text = response.text
        if text:
            message = text

    error_body = {
        "error": {
            "message": message,
            "type": error_type,
            "code": code,
        }
    }
    return HTTPException(status_code=status_code, detail=json.dumps(error_body))


async def proxy_anthropic_chat_completion(
    request: Request,
    body: Dict[str, Any],
    headers: Dict[str, str],
) -> Dict[str, Any] | StreamingResponse:
    """Forward a chat completion request to the Anthropic backend."""
    is_stream = body.get("stream", False)
    model = body.get("model", "")

    api_key = _extract_api_key(headers)

    forward_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json" if not is_stream else "text/event-stream",
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
    }

    if is_stream:
        client = httpx.AsyncClient(timeout=300.0)
        try:
            response = await client.post(
                url=f"{settings.anthropic.api_base}/messages",
                json=body,
                headers=forward_headers,
            )
        except httpx.HTTPError as exc:
            await client.aclose()
            raise convert_http_exception(exc)

        if response.status_code >= 400:
            await client.aclose()
            raise _convert_anthropic_error(response)

        return make_sse_streaming_response(
            _stream_anthropic_response(response, client, model)
        )

    # Non-streaming
    async with httpx.AsyncClient(timeout=300.0) as client:
        try:
            response = await client.post(
                url=f"{settings.anthropic.api_base}/messages",
                json=body,
                headers=forward_headers,
            )
        except httpx.HTTPError as exc:
            raise convert_http_exception(exc)

    if response.status_code >= 400:
        raise _convert_anthropic_error(response)

    response_data = response.json()
    return adapt_anthropic_response(response_data, model)
