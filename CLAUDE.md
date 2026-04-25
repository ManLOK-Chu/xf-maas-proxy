# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Use `task` (Taskfile.yml) for common operations:

- `task dev` — Run dev server with auto-reload
- `task serve` — Run production server
- `task test` — Run all tests
- `task test:cov` — Run tests with coverage
- `task fmt` / `task lint` / `task lint:fix` — Code formatting and linting (ruff)
- `task docker:build` / `task docker:run` — Docker operations

Run a single test class or method:

```bash
uv run pytest -v tests/test_proxy.py::TestProxyChatCompletion::test_non_streaming_success
```

The project uses `uv` for package management. Dependencies are in `requirements.txt`.

## Architecture

This is a FastAPI proxy service that translates OpenAI API-compatible requests to multiple backends: **Xunfei MaaS** and **Anthropic**. It exposes `/v1/chat/completions` and `/v1/models`, routing requests based on the `model` field and adapting request/response formats for each backend.

**Request flow:**

1. `app/main.py` — FastAPI routes parse the incoming request via Pydantic models. Routing decision: if `anthropic` is configured in `config.yaml` and the request `model` starts with `claude-`, the request goes to the Anthropic path; otherwise it goes to MaaS.
2. **MaaS path:** `app/mapper.py` — Adapts the request: maps model names (via `config.yaml`) and passes through extra fields including `stream_options`
3. **MaaS path:** `app/proxy.py` — Forwards the adapted request to MaaS via `httpx.AsyncClient`
4. **Anthropic path:** `app/anthropic_mapper.py` — Adapts OpenAI request to Anthropic Messages API format (extracts `system` messages, converts `stop` → `stop_sequences`, strips unsupported fields)
5. **Anthropic path:** `app/anthropic_proxy.py` — Forwards to Anthropic `/v1/messages`, converts `Authorization: Bearer` → `x-api-key` header
6. Response adaptation — Each path converts the backend response back to OpenAI-compatible format
7. `app/errors.py` — Converts backend HTTP error responses into OpenAI-style error objects

**Key design details:**

- **Config is a singleton loaded at import time** (`app/config.py:38`). `settings = load_config()` runs when the module is first imported. Any test that needs to override config values must patch `app.config.settings` attributes directly (see `tests/test_proxy.py` for examples).
- **Server host, port, and log level are read from `config.yaml`** (`server` key) via `run.py`. Do not hard-code them in Taskfile.yml. The `task dev` and `task serve` commands invoke `run.py`, which passes these values to `uvicorn.run()`.
- **Streaming has special client lifecycle management.** In `proxy.py`, non-streaming requests use `async with httpx.AsyncClient(...)`, but streaming requests create a standalone client and pass it into `_stream_response()` which calls `client.aclose()` in a `finally` block. This is necessary because the generator outlives the `proxy_chat_completion` call.
- **`stream_options` is passed through** to MaaS, which supports `{"include_usage": true}` for returning usage statistics in the final stream chunk.
- **All Pydantic models use `extra="allow"`** so that MaaS-specific fields (e.g., `search_disable`) pass through without needing explicit schema definitions.
- **Model mapping** is defined in `config.yaml` under the `models:` key. Unmapped model names pass through as-is, allowing direct use of MaaS model IDs.
- **`lora_id`** from config is forwarded as a request header when it is set to a non-zero value.
- **Anthropic routing is model-name based.** Requests with a `model` starting with `claude-` are routed to Anthropic when `config.yaml` has an `anthropic.api_base` set. The Anthropic path lives in `app/anthropic_mapper.py` and `app/anthropic_proxy.py`; the MaaS path (`app/mapper.py`, `app/proxy.py`) is unchanged.
- **Anthropic `system` messages are extracted.** Anthropic requires `system` as a top-level parameter, not as a message in the `messages` array. `adapt_anthropic_request()` collects all `role: system` messages, joins them, and places them in the top-level `system` field.
- **Anthropic `stop` conversion.** OpenAI accepts `stop: string | string[]`; Anthropic requires `stop_sequences: string[]`. The mapper normalizes this.
- **Anthropic auth header conversion.** The proxy extracts the Bearer token from the incoming `Authorization` header and forwards it as `x-api-key`. It also adds `anthropic-version: 2023-06-01`.
- **Anthropic streaming SSE format is different.** Anthropic uses `event: content_block_delta` with `data: {...}` lines, unlike OpenAI/MaaS which use only `data:` lines. The stream parser in `anthropic_mapper.py:_stream_anthropic_response()` tracks the current event type across lines.

**Known platform quirks (MaaS backend):**

- **MaaS streaming is not truly incremental.** The `xopglm5` model generates the full response internally, then sends all SSE lines in a single burst. Proxy correctly forwards each line as it arrives, but clients will receive the entire response at once. This is a backend limitation, not a proxy bug.
- **Anthropic streaming is also not truly incremental.** Tested with `astron-code-latest` on `maas-coding-api`: TTFB is ~8s, then all 36 SSE events arrive within <0.1ms. The SSE protocol format is correct (`text/event-stream`, full event lifecycle: `message_start` → `content_block_start` → `content_block_delta` → `content_block_stop` → `message_delta` → `message_stop`), but the backend buffers the entire response before sending. This is consistent with the MaaS burst behavior.
- **Anthropic `input_tokens` reported as 0 in `message_start`.** The `usage.input_tokens` field in the `message_start` event is 0; the actual token counts only appear in the `message_delta` event at stream end.
- **`reasoning_content` instead of `content`.** For some prompts, MaaS puts the assistant's text in `delta.reasoning_content` while leaving `delta.content` empty. Standard OpenAI clients (Chatbox, etc.) only read `content`, so proxy backfills `content` from `reasoning_content` when empty (`app/proxy.py:113-121`).
- **Non-standard fields in every stream chunk.** MaaS sends `usage`, `reasoning_content`, and `plugins_content` on every delta chunk. Proxy strips empty `usage` objects and removes `reasoning_content`/`plugins_content` from delta to produce standard OpenAI SSE (`app/proxy.py:122-128`).
- **`role` appears in every delta chunk.** OpenAI only sends `role` on the first chunk; proxy removes it from subsequent chunks (`app/proxy.py:123-128`).
- **`stream_options` is supported.** MaaS respects `{"include_usage": true}` and returns a final chunk with `choices: []` containing `usage`. Prior versions of this proxy incorrectly stripped `stream_options`; it is now passed through.

**Testing conventions:**

- Tests use `pytest` + `pytest-asyncio` for async tests.
- Proxy tests mock `httpx.AsyncClient.post` and patch `app.config.settings.maas.api_base` (or `settings.anthropic.api_base`) to avoid real network calls.
- Route tests (`test_main.py`) mock `app.main.proxy_chat_completion` or `app.main.proxy_anthropic_chat_completion` with `AsyncMock` to isolate endpoint behavior from proxy logic.
- When testing routes that depend on routing logic (e.g. `model.startswith("claude-")`), patch `app.config.settings.anthropic` to `None` to force the MaaS path, or set it to an `AnthropicConfig` instance to force the Anthropic path.
- Config tests create temporary YAML files rather than patching the singleton.
