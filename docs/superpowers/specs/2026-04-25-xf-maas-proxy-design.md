# xf-maas-proxy 设计文档

**日期**: 2026-04-25  
**版本**: v1.0  
**作者**: AI Assistant

---

## 1. 项目概述

xf-maas-proxy 是一个 OpenAI API 兼容的代理服务，接受标准 OpenAI SDK 请求，转发给讯飞 MaaS 平台上的大模型服务，并对请求/响应进行格式适配。

### 1.1 目标

- 让开发者可以使用标准 OpenAI SDK/客户端调用讯飞 MaaS 服务
- 提供模型名映射（OpenAI 模型名 → 讯飞 model_id）
- 支持流式/非流式、工具调用、JSON Mode 等全场景
- 支持配置文件驱动 + Docker 部署

### 1.2 非目标

- 不支持多后端负载均衡（当前版本）
- 不支持计费/配额管理
- 不支持请求缓存

---

## 2. 技术选型

| 组件 | 技术 | 理由 |
|------|------|------|
| Web 框架 | FastAPI (Python) | 原生支持异步、自动 OpenAPI 文档、SSE 流式响应友好 |
| HTTP 客户端 | httpx | 异步友好，API 与 requests 兼容 |
| 配置管理 | YAML + Pydantic Settings | 人类可读、类型安全、支持环境变量覆盖 |
| 数据校验 | Pydantic v2 | OpenAI 兼容的 Request/Response 模型定义 |
| 部署 | Docker | 标准化部署，与配置分离 |

---

## 3. 架构设计

### 3.1 项目结构

```
xf-maas-proxy/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI 入口，路由注册
│   ├── config.py            # 配置加载（Pydantic Settings）
│   ├── models.py            # Pydantic 数据模型（OpenAI 兼容）
│   ├── proxy.py             # 核心代理逻辑（httpx 转发）
│   ├── mapper.py            # 模型名映射、参数转换
│   └── errors.py            # 错误处理与格式转换
├── config.yaml              # 运行时配置
├── Dockerfile
├── requirements.txt
└── README.md
```

### 3.2 数据流

```
Client (OpenAI SDK)
  → POST /v1/chat/completions
    → FastAPI 路由 (main.py)
      → Pydantic 校验 (models.py)
      → [mapper] 模型名映射 + 参数转换 (mapper.py)
      → [proxy] httpx 异步转发到讯飞 MaaS (proxy.py)
      → [mapper] 响应格式转换 (mapper.py)
      → [errors] 错误包装 (errors.py)
    → Client
```

### 3.3 支持的 API 端点

| 端点 | 方法 | 说明 |
|------|------|------|
| `/v1/models` | GET | 返回配置中的模型列表（OpenAI 兼容格式） |
| `/v1/chat/completions` | POST | 聊天补全代理（流式/非流式） |
| `/health` | GET | 健康检查（Docker/K8s 用） |

---

## 4. 模块设计

### 4.1 配置层（config.yaml + config.py）

**config.yaml 示例：**

```yaml
# 讯飞 MaaS 服务配置
maas:
  api_base: "https://maas-api.cn-huabei-1.xf-yun.com/v2"
  default_model: "xopglm5"
  lora_id: "0"                    # 调用微调模型时替换为 resourceId

# 模型映射表：OpenAI 模型名 → 讯飞 model_id
models:
  gpt-4o: "xopglm5"
  gpt-4o-mini: "xopglm5"
  gpt-3.5-turbo: "xopglm5"

# 服务端配置
server:
  host: "0.0.0.0"
  port: 8000
  log_level: "info"
```

**设计要点：**
- `models` 映射表是核心，客户端用 OpenAI 模型名调用，代理自动映射为讯飞 model_id
- 如果请求中的 `model` 不在映射表中，直接透传（兼容直接使用讯飞 model_id 的场景）
- `lora_id` 放入配置，避免每个请求都硬编码
- 支持环境变量覆盖配置文件（如 `XF_MAAS_API_BASE`）

### 4.2 模型层（models.py）

**核心模型：**

```python
class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: Optional[str] = None
    tool_calls: Optional[List[dict]] = None
    name: Optional[str] = None

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 4096
    stream: Optional[bool] = False
    stop: Optional[Union[str, List[str]]] = None
    tools: Optional[List[dict]] = None
    tool_choice: Optional[Union[str, dict]] = "auto"
    response_format: Optional[dict] = None
    # extra="allow" 透传未知字段
```

**设计要点：**
- 覆盖标准 ChatCompletion 参数
- 未知参数通过 `extra="allow"` 透传（如 `search_disable`）
- 与 OpenAI SDK 的请求格式完全兼容

### 4.3 映射层（mapper.py）

**核心函数：**

```python
def map_model_name(openai_model: str) -> str:
    """将 OpenAI 模型名映射为讯飞 model_id"""
    return MODEL_MAP.get(openai_model, openai_model)

def adapt_request(body: ChatCompletionRequest) -> dict:
    """
    1. model 字段映射
    2. 将 response_format, stop, search_disable 等放入 extra_body
    3. 构造符合讯飞要求的请求体
    """

def adapt_response(maas_response: dict) -> ChatCompletionResponse:
    """将讯飞非流式响应包装为标准 OpenAI ChatCompletion 格式"""

def adapt_stream_chunk(maas_chunk: dict) -> str:
    """将讯飞 SSE chunk 转换，确保格式兼容"""
```

**关键参数转换规则：**

| OpenAI 参数 | 讯飞对应 | 处理方式 |
|-------------|----------|----------|
| `model` | `model` | 通过映射表转换 |
| `response_format` | `response_format` | 放入 `extra_body` |
| `stop` | `stop` | 放入 `extra_body` |
| `tool_choice` | - | 直接透传 |
| `tools` | - | 直接透传 |
| `stream_options` | - | 过滤掉（讯飞不支持某些行为） |

### 4.4 代理层（proxy.py）

**核心逻辑：**

```python
async def proxy_chat_completion(
    request: Request,
    body: dict,
    headers: dict
) -> StreamingResponse | dict:
    """
    1. 用 httpx.AsyncClient 发送 POST 到讯飞 MaaS
    2. 如果 stream=True，返回 StreamingResponse（SSE 透传）
    3. 如果 stream=False，返回 JSONResponse（经过 adapt_response）
    """
```

**设计要点：**
- 使用 `httpx.AsyncClient` 保持异步，避免阻塞事件循环
- 流式响应直接用 `StreamingResponse` 透传 SSE，不做中间缓冲
- 非流式响应读取完整 body 后做格式转换
- 超时时间设为 300 秒

### 4.5 错误处理层（errors.py）

```python
class OpenAIError(Exception):
    def __init__(self, message: str, type: str, code: str = None):
        self.message = message
        self.type = type
        self.code = code

def convert_maas_error(maas_response: httpx.Response) -> HTTPException:
    """
    将讯飞错误响应转换为 OpenAI 兼容格式：
    {
      "error": {
        "message": "...",
        "type": "...",
        "code": "..."
      }
    }
    """
```

**设计要点：**
- 所有错误都包装为 `{"error": {...}}` 格式
- 确保 OpenAI SDK 能正确解析错误响应
- 保留原始 HTTP 状态码

### 4.6 路由层（main.py）

```python
app = FastAPI(title="xf-maas-proxy")

@app.get("/v1/models")
async def list_models():
    """返回配置中的模型列表（OpenAI 兼容格式）"""

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """聊天补全代理入口"""

@app.get("/health")
async def health():
    """健康检查"""
    return {"status": "ok"}
```

---

## 5. 部署设计

### 5.1 Dockerfile

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY config.yaml .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### 5.2 部署命令

```bash
# 本地开发
uvicorn app.main:app --reload

# Docker 构建 & 运行
docker build -t xf-maas-proxy .
docker run -p 8000:8000 -v $(pwd)/config.yaml:/app/config.yaml xf-maas-proxy

# 使用
export OPENAI_BASE_URL="http://localhost:8000/v1"
export OPENAI_API_KEY="your-xf-api-key"
```

---

## 6. 测试策略

| 测试类型 | 工具 | 覆盖范围 |
|----------|------|----------|
| 单元测试 | pytest | mapper 转换逻辑、错误处理 |
| 集成测试 | pytest + httpx | 端到端代理转发（mock 讯飞响应） |
| 手动测试 | curl / OpenAI SDK | 流式/非流式/JSON Mode/工具调用 |

---

## 7. 风险与假设

| 风险 | 影响 | 缓解措施 |
|------|------|----------|
| 讯飞 API 格式变更 | 高 | 映射层隔离，变更只需改 mapper.py |
| SSE 流式格式差异 | 中 | 逐 chunk 适配测试 |
| 超时/长连接 | 中 | 设置 300s 超时，支持 Keep-Alive |

---

## 8. 后续扩展（非当前范围）

- `/v1/embeddings` 嵌入接口支持
- 多后端负载均衡
- 请求缓存与去重
- 计费/配额管理
- 请求日志与监控指标
