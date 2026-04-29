import json
import logging
from typing import Any, Dict

import httpx
from fastapi import Request
from starlette.responses import StreamingResponse

from app.config import settings
from app.errors import convert_maas_error
from app.http_utils import convert_http_exception, make_sse_streaming_response
from app.mapper import adapt_response, adapt_stream_chunk

logger = logging.getLogger(__name__)


async def proxy_chat_completion(
    client: httpx.AsyncClient,
    request: Request,
    body: Dict[str, Any],
    headers: Dict[str, str],
) -> Dict[str, Any] | StreamingResponse:
    """Forward a chat completion request to the MaaS backend."""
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

    if is_stream:
        try:
            response = await client.post(
                url=f"{settings.maas.api_base}/chat/completions",
                json=body,
                headers=forward_headers,
            )
        except httpx.HTTPError as exc:
            raise convert_http_exception(exc)

        if response.status_code >= 400:
            raise convert_maas_error(response)

        return make_sse_streaming_response(_stream_response(response))

    # Non-streaming
    try:
        response = await client.post(
            url=f"{settings.maas.api_base}/chat/completions",
            json=body,
            headers=forward_headers,
        )
    except httpx.HTTPError as exc:
        raise convert_http_exception(exc)

    if response.status_code >= 400:
        raise convert_maas_error(response)

    # Non-streaming: parse and adapt response
    response_data = response.json()
    return adapt_response(response_data).model_dump()


async def _stream_response(response: httpx.Response):
    """Async generator that yields SSE-formatted chunks from MaaS stream."""
    done_sent = False
    role_sent = False
    async for line in response.aiter_lines():
        if not line.strip():
            continue

        # MaaS returns SSE lines with a "data: " prefix; strip it before parsing
        if line.startswith("data: "):
            line = line[6:]

        if line == "[DONE]":
            done_sent = True
            yield adapt_stream_chunk(None)
            continue

        try:
            chunk = json.loads(line)
            logger.debug(
                "maas chunk received (has %d choices)", len(chunk.get("choices", []))
            )

            # Normalize MaaS chunk to standard OpenAI SSE format:
            # 1. Backfill content from reasoning_content if empty
            # 2. Strip non-standard fields (reasoning_content, plugins_content)
            # 3. Remove empty usage objects from intermediate chunks
            # 4. Only emit role on the first delta chunk
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                content = delta.get("content", "")
                reasoning = delta.get("reasoning_content", "")
                if not content and reasoning:
                    delta["content"] = reasoning
                # Remove non-standard fields
                delta.pop("reasoning_content", None)
                delta.pop("plugins_content", None)
                # OpenAI only sends role on the first chunk
                if role_sent and "role" in delta:
                    del delta["role"]
                elif "role" in delta:
                    role_sent = True

            usage = chunk.get("usage")
            if usage and not any(usage.values()):
                del chunk["usage"]

            sse_line = adapt_stream_chunk(chunk)
            logger.debug("sse chunk sent (length=%d)", len(sse_line))
            yield sse_line
        except json.JSONDecodeError:
            continue

    # Yield [DONE] terminator only if MaaS didn't send one
    if not done_sent:
        yield adapt_stream_chunk(None)
