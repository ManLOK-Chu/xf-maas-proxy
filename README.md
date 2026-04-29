# xf-maas-proxy

An OpenAI API-compatible proxy that lets you use standard SDK clients to seamlessly call Xunfei MaaS and Anthropic large language models.

## Features

- OpenAI-compatible `/v1/chat/completions` and `/v1/models` endpoints
- Dual backend support: **Xunfei MaaS** (default) and **Anthropic** (via `anthropic-` prefix)
- Model name mapping (e.g., `glm-5` -> `xopglm5`)
- Streaming (SSE) and non-streaming support
- `stream_options` pass-through (e.g., `{"include_usage": true}`)
- JSON Mode, tool calling, and stop sequences
- MaaS-specific fields pass-through (`search_disable`, `continue_final_message`, etc.)
- `reasoning_content` backfill for MaaS models that return reasoning in non-standard fields
- Docker deployment ready

## Architecture

Request routing is determined by the `model` field in the incoming request:

- If `anthropic` is configured in `config.yaml` and the model starts with `anthropic-`, the request is routed to the Anthropic backend.
- Otherwise, the request goes to the Xunfei MaaS backend.

See [`CLAUDE.md`](CLAUDE.md) for detailed architecture documentation.

## Quick Start

### 1. Install Dependencies

This project uses [uv](https://github.com/astral-sh/uv) for package management.

```bash
uv pip install -r requirements.txt
```

### 2. Configure

Copy the example config and edit it:

```bash
cp config.yaml.example config.yaml
```

Edit `config.yaml` with your API endpoints and model mappings:

```yaml
maas:
  api_base: "https://your-maas-endpoint.com/v2"
  default_model: "xopglm5"
  lora_id: "0"

anthropic:
  api_base: "https://your-anthropic-endpoint.com/v1"
  api_key: ""  # optional; uses Authorization header if empty

models:
  glm-5: "xopglm5"
  glm-51: "xopglm51"

server:
  host: "127.0.0.1"
  port: 8000
  log_level: "info"
```

Configuration values can be overridden via environment variables using `XF_MAAS_` prefix (e.g., `XF_MAAS_API_BASE`).

### 3. Run

```bash
task dev
```

Or directly:

```bash
uv run uvicorn app.main:app --reload
```

### 4. Use with OpenAI SDK

**Call MaaS:**

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="your-xf-api-key"
)

response = client.chat.completions.create(
    model="glm-5",
    messages=[{"role": "user", "content": "Hello!"}]
)
print(response.choices[0].message.content)
```

**Call Anthropic:**

```python
response = client.chat.completions.create(
    model="anthropic-3-5-sonnet-latest",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

## Docker Deployment

```bash
docker build -t xf-maas-proxy .
docker run -p 8000:8000 -v $(pwd)/config.yaml:/app/config.yaml xf-maas-proxy
```

## Development

Common commands (via [Task](https://taskfile.dev/)):

| Command | Description |
|---------|-------------|
| `task dev` | Run dev server with auto-reload |
| `task serve` | Run production server |
| `task test` | Run all tests |
| `task test:cov` | Run tests with coverage |
| `task fmt` | Format code (ruff) |
| `task lint` | Check linting |
| `task lint:fix` | Fix linting issues |

Run a single test:

```bash
uv run pytest -v tests/test_proxy.py::TestProxyChatCompletion::test_non_streaming_success
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/v1/models` | GET | List available models |
| `/v1/chat/completions` | POST | Chat completions proxy |

## Documentation

- [`CLAUDE.md`](CLAUDE.md) — Architecture, request flow, and design details
- [`tech.md`](tech.md) — Detailed Chinese usage guide with code examples
- [`model_demo.py`](model_demo.py) — Runnable demo script covering streaming, JSON Mode, tool calling, and stop sequences
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Contribution guidelines
- [`CODE-OF-CONDUCT.md`](CODE-OF-CONDUCT.md) — Community standards

## License

[MIT](LICENSE)
