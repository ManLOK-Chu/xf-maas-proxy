import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.config import settings
from app.mapper import adapt_request
from app.models import ChatCompletionRequest
from app.proxy import proxy_chat_completion
from app.anthropic_mapper import adapt_anthropic_request, resolve_anthropic_model
from app.anthropic_proxy import proxy_anthropic_chat_completion

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.http_client = httpx.AsyncClient(timeout=300.0, trust_env=False)
    yield
    await app.state.http_client.aclose()


app = FastAPI(
    title="xf-maas-proxy",
    description="OpenAI API-compatible proxy for Xunfei MaaS and Anthropic",
    version="1.0.0",
    lifespan=lifespan,
)

# Common Anthropic model IDs exposed when anthropic is configured
ANTHROPIC_MODELS = [
    "anthropic-3-5-sonnet-20241022",
    "anthropic-3-5-sonnet-latest",
    "anthropic-3-opus-20240229",
    "anthropic-3-opus-latest",
    "anthropic-3-haiku-20240307",
    "anthropic-3-haiku-latest",
]


@app.get("/health")
async def health():
    """Health check endpoint for Docker/Kubernetes."""
    return {"status": "ok"}


@app.get("/v1/models")
async def list_models():
    """Return the list of available models in OpenAI-compatible format."""
    models_data = []
    for openai_name in settings.models.keys():
        models_data.append(
            {
                "id": openai_name,
                "object": "model",
                "created": 1700000000,
                "owned_by": "xf-maas",
            }
        )

    # Add Anthropic models if configured
    if settings.anthropic and settings.anthropic.api_base:
        for model_id in ANTHROPIC_MODELS:
            models_data.append(
                {
                    "id": model_id,
                    "object": "model",
                    "created": 1700000000,
                    "owned_by": "anthropic",
                }
            )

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

    Accepts OpenAI-compatible requests, adapts them for MaaS or Anthropic,
    and returns OpenAI-compatible responses.
    """
    logger.debug("stream=%s stream_options=%s", body.stream, body.stream_options)

    # Prepare headers
    headers = {}
    if authorization:
        headers["authorization"] = authorization

    client = request.app.state.http_client

    # Route to Anthropic if configured and model looks like an Anthropic model
    if (
        settings.anthropic
        and settings.anthropic.api_base
        and body.model.startswith("anthropic-")
    ):
        anthropic_body = adapt_anthropic_request(body)
        anthropic_body["model"] = resolve_anthropic_model(body.model)
        result = await proxy_anthropic_chat_completion(
            client, request, anthropic_body, headers, original_model=body.model
        )
        if isinstance(result, StreamingResponse):
            return result
        return JSONResponse(content=result)

    # Default: route to MaaS
    adapted_body = adapt_request(body)
    result = await proxy_chat_completion(client, request, adapted_body, headers)

    if isinstance(result, StreamingResponse):
        return result

    return JSONResponse(content=result)
