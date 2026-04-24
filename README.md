# xf-maas-proxy

OpenAI API-compatible proxy for Xunfei MaaS platform.

## Overview

This proxy service allows you to use standard OpenAI SDK clients to interact with Xunfei MaaS large language models. It handles model name mapping, request/response adaptation, and supports both streaming and non-streaming completions.

## Features

- OpenAI-compatible `/v1/chat/completions` and `/v1/models` endpoints
- Model name mapping (e.g., `gpt-4o` → `xopglm5`)
- Streaming (SSE) and non-streaming support
- JSON Mode, tool calling, and stop sequences
- Docker deployment ready

## Quick Start

### 1. Install Dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure

Edit `config.yaml`:

```yaml
maas:
  api_base: "https://maas-api.cn-huabei-1.xf-yun.com/v2"
  default_model: "xopglm5"

models:
  gpt-4o: "xopglm5"
  gpt-4o-mini: "xopglm5"
  gpt-3.5-turbo: "xopglm5"
```

### 3. Run

```bash
uvicorn app.main:app --reload
```

### 4. Use with OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="your-xf-api-key"
)

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Hello!"}]
)
print(response.choices[0].message.content)
```

## Docker Deployment

```bash
docker build -t xf-maas-proxy .
docker run -p 8000:8000 -v $(pwd)/config.yaml:/app/config.yaml xf-maas-proxy
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/v1/models` | GET | List available models |
| `/v1/chat/completions` | POST | Chat completions |
