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

This is a FastAPI proxy service that translates OpenAI API-compatible requests to the Xunfei MaaS platform. It exposes `/v1/chat/completions` and `/v1/models`, forwarding requests to the MaaS backend after adapting model names and stripping unsupported fields.

**Request flow:**

1. `app/main.py` — FastAPI routes parse the incoming request via Pydantic models
2. `app/mapper.py` — Adapts the request: maps model names (via `config.yaml`) and passes through extra fields including `stream_options`
3. `app/proxy.py` — Forwards the adapted request to MaaS via `httpx.AsyncClient`
4. `app/proxy.py` / `app/mapper.py` — Adapts the response back to OpenAI-compatible format
5. `app/errors.py` — Converts MaaS HTTP error responses into OpenAI-style error objects

**Key design details:**

- **Config is a singleton loaded at import time** (`app/config.py:38`). `settings = load_config()` runs when the module is first imported. Any test that needs to override config values must patch `app.config.settings` attributes directly (see `tests/test_proxy.py` for examples).
- **Server host, port, and log level are read from `config.yaml`** (`server` key) via `run.py`. Do not hard-code them in Taskfile.yml. The `task dev` and `task serve` commands invoke `run.py`, which passes these values to `uvicorn.run()`.
- **Streaming has special client lifecycle management.** In `proxy.py`, non-streaming requests use `async with httpx.AsyncClient(...)`, but streaming requests create a standalone client and pass it into `_stream_response()` which calls `client.aclose()` in a `finally` block. This is necessary because the generator outlives the `proxy_chat_completion` call.
- **`stream_options` is passed through** to MaaS, which supports `{"include_usage": true}` for returning usage statistics in the final stream chunk.
- **All Pydantic models use `extra="allow"`** so that MaaS-specific fields (e.g., `search_disable`) pass through without needing explicit schema definitions.
- **Model mapping** is defined in `config.yaml` under the `models:` key. Unmapped model names pass through as-is, allowing direct use of MaaS model IDs.
- **`lora_id`** from config is forwarded as a request header when it is set to a non-zero value.

**Known platform quirks (MaaS backend):**

- **MaaS streaming is not truly incremental.** The `xopglm5` model generates the full response internally, then sends all SSE lines in a single burst. Proxy correctly forwards each line as it arrives, but clients will receive the entire response at once. This is a backend limitation, not a proxy bug.
- **`reasoning_content` instead of `content`.** For some prompts, MaaS puts the assistant's text in `delta.reasoning_content` while leaving `delta.content` empty. Standard OpenAI clients (Chatbox, etc.) only read `content`, so proxy backfills `content` from `reasoning_content` when empty (`app/proxy.py:113-121`).
- **Non-standard fields in every stream chunk.** MaaS sends `usage`, `reasoning_content`, and `plugins_content` on every delta chunk. Proxy strips empty `usage` objects and removes `reasoning_content`/`plugins_content` from delta to produce standard OpenAI SSE (`app/proxy.py:122-128`).
- **`role` appears in every delta chunk.** OpenAI only sends `role` on the first chunk; proxy removes it from subsequent chunks (`app/proxy.py:123-128`).
- **`stream_options` is supported.** MaaS respects `{"include_usage": true}` and returns a final chunk with `choices: []` containing `usage`. Prior versions of this proxy incorrectly stripped `stream_options`; it is now passed through.

**Testing conventions:**

- Tests use `pytest` + `pytest-asyncio` for async tests.
- Proxy tests mock `httpx.AsyncClient.post` and patch `app.config.settings.maas.api_base` to avoid real network calls.
- Route tests (`test_main.py`) mock `app.main.proxy_chat_completion` with `AsyncMock` to isolate endpoint behavior from proxy logic.
- Config tests create temporary YAML files rather than patching the singleton.
