import logging
from typing import Any, Dict

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.config import settings
from app.mapper import adapt_request
from app.models import ChatCompletionRequest
from app.proxy import proxy_chat_completion

logger = logging.getLogger(__name__)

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
    logger.debug("stream=%s stream_options=%s", body.stream, body.stream_options)

    # Prepare headers
    headers = {}
    if authorization:
        headers["authorization"] = authorization

    # Forward to proxy
    result = await proxy_chat_completion(request, adapted_body, headers)

    if isinstance(result, StreamingResponse):
        return result

    return JSONResponse(content=result)
