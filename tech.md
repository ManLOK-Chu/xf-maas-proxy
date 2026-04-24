# MaaS API Python 调用示例

本文档基于 `model_demo.py`，介绍如何通过 OpenAI 兼容接口调用讯飞 MaaS 平台上的大模型服务。

---

## 1. 环境配置

### 1.1 安装依赖

```bash
pip install openai
```

### 1.2 获取 API 凭证

在 MaaS 服务管控页面获取以下信息：

| 配置项 | 说明 |
|--------|------|
| `api_key` | 对应服务的 API Key，建议从环境变量读取 |
| `api_base` | API 基础地址，例如 `https://maas-api.cn-huabei-1.xf-yun.com/v2` |
| `model_id` | 推理服务模型卡片上对应的 `modelId` |

### 1.3 初始化客户端

```python
from openai import OpenAI

api_key = ""       # 从环境变量中读取
api_base = "https://maas-api.cn-huabei-1.xf-yun.com/v2"

client = OpenAI(api_key=api_key, base_url=api_base)
```

---

## 2. 统一调用函数

`unified_chat_test` 是一个通用的封装函数，支持多种调用场景：

```python
def unified_chat_test(model_id, messages, use_stream=False, extra_body={}):
    """
    统一的对话调用函数。

    :param model_id:  要调用的模型 ID
    :param messages:  对话消息列表（OpenAI 格式）
    :param use_stream: 是否使用流式输出，默认 False
    :param extra_body: 额外请求参数，如 response_format、stop 等
    """
```

### 基础请求参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `model` | str | - | 模型 ID |
| `messages` | list | - | 对话消息列表 |
| `stream` | bool | False | 是否流式输出 |
| `temperature` | float | 0.7 | 采样温度 |
| `max_tokens` | int | 4096 | 最大生成 token 数 |
| `extra_headers` | dict | `{"lora_id": "0"}` | 额外请求头；调用微调模型时替换为模型服务卡片上的 `resourceId` |
| `stream_options` | dict | `{"include_usage": True}` | 流式选项，包含 token 用量 |
| `extra_body` | dict | `{}` | 额外请求体参数 |

---

## 3. 调用场景示例

### 3.1 普通非流式调用

最基础的对话调用，一次性返回完整响应：

```python
model_id = "xopglm5"

messages = [{"role": "user", "content": "你好，请介绍一下自己。"}]

response = client.chat.completions.create(
    model=model_id,
    messages=messages,
    stream=False,
    temperature=0.7,
    max_tokens=4096,
    extra_headers={"lora_id": "0"},
    extra_body={}
)

print(response.choices[0].message.content)
```

**输出：**

```
--- 非流式输出 ---
<模型回复内容>
```

---

### 3.2 普通流式调用

逐字返回生成的内容，适合实时展示：

```python
messages = [{"role": "user", "content": "写一首关于夏天的诗。"}]

response = client.chat.completions.create(
    model=model_id,
    messages=messages,
    stream=True,
    temperature=0.7,
    max_tokens=4096,
    extra_headers={"lora_id": "0"},
    stream_options={"include_usage": True},
    extra_body={}
)

full_response = ""
for chunk in response:
    if hasattr(chunk.choices[0].delta, 'content') and chunk.choices[0].delta.content:
        content = chunk.choices[0].delta.content
        print(content, end="", flush=True)
        full_response += content
```

**输出：**

```
--- 流式输出 ---
<逐字输出内容>

--- 完整响应 ---
<拼接后的完整内容>
```

---

### 3.3 JSON Mode 调用

强制模型输出合法的 JSON 格式，适用于结构化数据抽取：

```python
messages = [
    {
        "role": "user",
        "content": "请给我一个关于上海的JSON对象，包含城市名称(city)和人口数量(population)。"
    }
]

extra_body = {
    "response_format": {"type": "json_object"},
    "search_disable": True   # JSON Mode 下建议关闭搜索
}

response = client.chat.completions.create(
    model=model_id,
    messages=messages,
    stream=False,
    temperature=0.7,
    max_tokens=4096,
    extra_headers={"lora_id": "0"},
    extra_body=extra_body
)

print(response.choices[0].message.content)
```

> **注意**：使用 JSON Mode 时，建议在 `extra_body` 中设置 `"search_disable": True` 以避免搜索干扰结构化输出。

---

### 3.4 Stop 词与前缀续写

通过 `stop` 参数控制生成终止条件，结合 `continue_final_message` 实现前缀续写：

```python
messages = [{"role": "user", "content": "给我解释下1加1等于多少。"}]

extra_body = {
    "stop": ["。（", "！"],          # 遇到句号或感叹号时停止生成
    "continue_final_message": True   # 前缀续写模式
}

response = client.chat.completions.create(
    model=model_id,
    messages=messages,
    stream=True,
    temperature=0.7,
    max_tokens=4096,
    extra_headers={"lora_id": "0"},
    stream_options={"include_usage": True},
    extra_body=extra_body
)
```

| 参数 | 说明 |
|------|------|
| `stop` | 字符串列表，模型生成到任一指定字符串时停止 |
| `continue_final_message` | 是否以前缀续写模式继续生成 |

---

### 3.5 Tools / Function Calling

让模型自动判断是否需要调用外部工具：

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定城市的天气信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "城市名称，例如：北京、上海"
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "温度单位"
                    }
                },
                "required": ["location"]
            }
        }
    }
]

messages = [{"role": "user", "content": "北京今天天气怎么样？"}]

response = client.chat.completions.create(
    model=model_id,
    messages=messages,
    tools=tools,
    tool_choice="auto"
)

message = response.choices[0].message

if message.tool_calls:
    print(f"模型请求调用工具: {message.tool_calls[0].function.name}")
    print(f"参数: {message.tool_calls[0].function.arguments}")
else:
    print(message.content)
```

**输出：**

```
模型请求调用工具: get_weather
参数: {"location": "北京", "unit": "celsius"}
```

| 参数 | 说明 |
|------|------|
| `tools` | 可用工具的列表定义 |
| `tool_choice` | `"auto"` 让模型自行决定；`"none"` 禁用工具；也可强制指定某个工具 |

---

## 4. 完整代码

详见项目根目录下的 [`model_demo.py`](./model_demo.py)。
