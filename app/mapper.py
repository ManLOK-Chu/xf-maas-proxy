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
