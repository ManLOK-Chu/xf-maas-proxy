import json
import logging
import time
from typing import Any, Dict, Optional

import httpx

from app.config import settings
from app.mapper import adapt_stream_chunk
from app.models import ChatCompletionRequest

logger = logging.getLogger(__name__)


def resolve_anthropic_model(model: str) -> str:
    """Resolve a proxy model name to an actual Anthropic model ID.

    Priority:
    1. Explicit mapping in config.yaml ``models`` section.
    2. Auto-strip the ``anthropic-`` proxy namespace prefix.
    3. Passthrough as-is.
    """
    mapped = settings.models.get(model)
    if mapped:
        return mapped
    if model.startswith("anthropic-"):
        return model[len("anthropic-"):]
    return model


def adapt_anthropic_request(body: ChatCompletionRequest) -> Dict[str, Any]:
    """Adapt an OpenAI-style request to Anthropic Messages API format.

    - Extracts system messages into a top-level ``system`` field.
    - Converts ``stop`` → ``stop_sequences`` (always a list).
    - Strips fields that Anthropic does not support.
    """
    data = body.model_dump(exclude_unset=False, by_alias=False)

    messages = data.pop("messages", [])
    system_parts = []
    anthropic_messages = []
    pending_tool_results = []

    def _flush_tool_results():
        nonlocal pending_tool_results
        if pending_tool_results:
            anthropic_messages.append(
                {"role": "user", "content": pending_tool_results}
            )
            pending_tool_results = []

    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if role == "system":
            if isinstance(content, str):
                system_parts.append(content)
            elif content is None:
                logger.warning("Skipping system message with None content")
            elif isinstance(content, list):
                text_parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        text_parts.append(part.get("text", ""))
                if text_parts:
                    system_parts.append("\n".join(text_parts))
                else:
                    logger.warning("Skipping system message with unsupported list content")
            else:
                system_parts.append(str(content))
        elif role == "tool":
            tool_call_id = msg.get("tool_call_id", "")
            if not tool_call_id:
                logger.warning("tool message missing tool_call_id; using empty string")
            if not isinstance(content, str):
                content = str(content) if content is not None else ""
            pending_tool_results.append(
                {"type": "tool_result", "tool_use_id": tool_call_id, "content": content}
            )
        else:
            _flush_tool_results()
            if role in ("user", "assistant"):
                anthropic_messages.append({"role": role, "content": content})
            else:
                logger.warning("Unknown message role '%s', skipping", role)

    _flush_tool_results()

    if system_parts:
        data["system"] = "\n".join(system_parts)

    data["messages"] = anthropic_messages

    # Convert stop → stop_sequences
    stop = data.pop("stop", None)
    if stop is not None:
        if isinstance(stop, str):
            data["stop_sequences"] = [stop]
        else:
            data["stop_sequences"] = stop

    # Remove fields unsupported by Anthropic
    for key in ("tools", "tool_choice", "response_format", "stream_options"):
        data.pop(key, None)

    # max_tokens is required by Anthropic; our model defaults it to 4096,
    # but ensure it is present.
    if data.get("max_tokens") is None:
        data["max_tokens"] = 4096

    return data


def _map_stop_reason(anthropic_reason: Optional[str]) -> Optional[str]:
    """Map Anthropic stop_reason to OpenAI finish_reason."""
    mapping = {
        "end_turn": "stop",
        "max_tokens": "length",
        "stop_sequence": "stop",
    }
    return mapping.get(anthropic_reason, anthropic_reason)


def adapt_anthropic_response(
    anthropic_response: Dict[str, Any],
    model: str,
) -> Dict[str, Any]:
    """Convert an Anthropic non-streaming response to OpenAI-compatible format."""
    content_blocks = anthropic_response.get("content", [])
    text = ""
    for block in content_blocks:
        if block.get("type") == "text":
            text += block.get("text", "")

    usage = anthropic_response.get("usage", {})
    prompt_tokens = usage.get("input_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)

    return {
        "id": anthropic_response.get("id", ""),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": text,
                },
                "finish_reason": _map_stop_reason(
                    anthropic_response.get("stop_reason")
                ),
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": prompt_tokens + output_tokens,
        },
    }


def _build_stream_chunk(
    message_id: str,
    created: int,
    model: str,
    text: str,
    role_sent: bool,
    finish_reason: Optional[str],
) -> Dict[str, Any]:
    """Build a single OpenAI chat.completion.chunk from stream state."""
    delta: Dict[str, Any] = {}
    if not role_sent:
        delta["role"] = "assistant"
    if text:
        delta["content"] = text

    return {
        "id": message_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }


async def _stream_anthropic_response(
    response: httpx.Response,
    model: str,
):
    """Async generator that yields SSE-formatted chunks from Anthropic stream."""

    message_id = ""
    created = int(time.time())
    role_sent = False
    finish_reason: Optional[str] = None
    usage_input = 0
    usage_output = 0
    current_event = ""

    async for line in response.aiter_lines():
        if not line.strip():
            continue

        if line.startswith("event: "):
            current_event = line[7:]
            continue

        if line.startswith("data: "):
            try:
                data = json.loads(line[6:])
            except json.JSONDecodeError:
                logger.warning("Failed to decode JSON from SSE line, skipping")
                continue

            if current_event == "message_start":
                msg = data.get("message", {})
                message_id = msg.get("id", "")
                usage = msg.get("usage", {})
                usage_input = usage.get("input_tokens", 0)

            elif current_event == "content_block_delta":
                delta = data.get("delta", {})
                text = delta.get("text", "")
                if text or not role_sent:
                    chunk = _build_stream_chunk(
                        message_id,
                        created,
                        model,
                        text,
                        role_sent,
                        finish_reason,
                    )
                    role_sent = True
                    yield adapt_stream_chunk(chunk)

            elif current_event == "message_delta":
                delta = data.get("delta", {})
                finish_reason = _map_stop_reason(delta.get("stop_reason"))
                usage = data.get("usage", {})
                usage_output = usage.get("output_tokens", 0)

    # Yield final chunk with finish_reason (and optionally usage)
    if message_id:
        final_delta = {}
        if not role_sent:
            final_delta["role"] = "assistant"
            role_sent = True

        final_chunk = {
            "id": message_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": final_delta,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": usage_input,
                "completion_tokens": usage_output,
                "total_tokens": usage_input + usage_output,
            },
        }
        yield adapt_stream_chunk(final_chunk)

    yield adapt_stream_chunk(None)  # [DONE]
