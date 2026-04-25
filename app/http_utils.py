import json
import logging
from typing import Any, AsyncGenerator

import httpx
from fastapi import HTTPException
from starlette.responses import StreamingResponse

logger = logging.getLogger(__name__)


def convert_http_exception(exc: httpx.HTTPError) -> HTTPException:
    """Convert an httpx HTTPError to a FastAPI HTTPException.

    Maps timeout-related errors to 504 Gateway timeout and all other
    httpx errors to 502 Bad gateway.  The detail is a JSON-encoded
    OpenAI-compatible error object.
    """
    if isinstance(exc, (httpx.TimeoutException, httpx.PoolTimeout)):
        status_code = 504
        message = "Gateway timeout"
        error_type = "timeout"
        code = "504"
    else:
        status_code = 502
        message = "Bad gateway"
        error_type = "connection_error"
        code = "502"

    error_body = {
        "error": {
            "message": message,
            "type": error_type,
            "code": code,
        }
    }

    return HTTPException(status_code=status_code, detail=json.dumps(error_body))


def make_sse_streaming_response(
    content_generator: AsyncGenerator[str, None],
    media_type: str = "text/event-stream",
) -> StreamingResponse:
    """Return a StreamingResponse with standard SSE headers."""
    return StreamingResponse(
        content_generator,
        media_type=media_type,
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
