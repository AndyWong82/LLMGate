# LLM Gateway — 统一多模型适配与调用网关

> 面向多种大模型提供商的统一 OpenAI 兼容网关，内置路由、限流、重试、可观测性与结构化输出能力。

---

## 1. 项目概述

`LLM Gateway` 是一个基于 **FastAPI** 的多模型 LLM 调用网关，对外提供 **OpenAI 兼容** 的 `POST /v1/chat/completions` 接口，内部通过 **适配器模式** 把请求翻译到不同的模型供应商（OpenAI 兼容协议、Anthropic 等），并统一处理路由、限流、重试、流式输出、结构化输出、提示词版本管理与可观测性。

**核心特点**
- 一套调用规范，屏蔽不同供应商的鉴权、请求体与返回格式差异
- 动态路由：按 `model` 字段分发到对应适配器，并具备能力匹配 / 优先级排序 / fallback / 拒绝原因记录
- 三段式韧性：错误分段（CONNECTION / FIRST_TOKEN / STREAM）独立的重试与指数退避策略
- 多维度可观测：Trace + Metrics + Cost Ledger，覆盖 TTFT、生成延迟、Token 用量、成本
- 提示词模板版本化：支持多版本存储、变量动态替换与版本引用
- 结构化输出：内置 JSON 提取、Schema 校验与失败修复机制

---

## 2. 功能介绍

| 功能 | 说明 | 实现位置 |
|---|---|---|
| **统一抽象层** | OpenAI 格式 → ProviderRequest → ProviderResult → OpenAI ChatResponse | `app/api/routes.py` `app/schemas.py` |
| **多适配器** | OpenAI 兼容协议、Anthropic 协议适配器，通过 ProviderRegistry 注册 | `app/providers/` |
| **动态路由** | 按 model 字段从 ModelConfigManager 选模型，结合 CapabilityRegistry 校验能力，RoutingEngine 选主备 | `app/router/engine.py` |
| **Fallback** | 主模型失败时按 `fallback_models` 列表顺序切换 | `app/router/caller.py` |
| **三段式重试** | CONNECTION/FIRST_TOKEN/STREAM 三阶段各自独立的指数退避 + 抖动 | `app/call_control.py` |
| **限流** | 全局请求限流 + Token 限流 + 并发限流 + 按模型独立限流 | `app/security.py` |
| **流式输出** | OpenAI 风格 SSE（含 `data: {...}` 增量 + `[DONE]` 终态），带 usage 与 `stream_terminal` 终态 | `app/api/routes.py` `app/streaming.py` |
| **结构化输出** | JSON 模式 + JSON Schema 模式；内置 JSON 提取器、Schema 校验器、修复器（可配置最大重试次数） | `app/structured_output.py` |
| **提示词版本管理** | 模板存储 / 变量替换 / 版本引用 / 缺变量报错 | `app/prompt_manager.py` `app/prompts/` |
| **可观测性** | SQLite 持久化的 Trace、HealthTracker 指标、Cost Ledger（输入/输出成本、总量） | `app/trace_logger.py` `app/router/health.py` |
| **幂等** | 同 key 同请求体复用结果，避免重复扣费 | `app/idempotency.py` |
| **审计** | 关键事件写入审计日志 | `app/audit.py` |

---

## 3. 主要文件介绍

```
lesson1-7/
├── main.py                       # 入口：FastAPI 装配、lifespan、异常处理、并发释放中间件
├── config/
│   └── models.json               # 模型注册表（必填，配置模型与 API Key 占位符）
├── prompts/                      # 提示词模板目录（按需创建子目录存放）
├── app/
│   ├── api/
│   │   ├── routes.py             # HTTP 路由层：/v1/chat/completions、/v1/traces/* 等
│   │   ├── context.py            # GatewayContext：集中持有各子系统句柄
│   │   └── streaming.py          # SSE 流式响应渲染
│   ├── config.py                 # Settings：从 .env/环境变量读取配置
│   ├── model_config.py           # ModelConfigManager：加载与查询 models.json
│   ├── schemas.py                # Pydantic 模型：ProviderRequest/ProviderResult/ChatResponse 等
│   ├── errors.py                 # 统一错误码与异常层级
│   ├── enums.py                  # 枚举：CallStatus/ErrorStage/StreamEventType 等
│   ├── security.py               # 限流器：TokenBucket/SlidingWindow/ConcurrencyLimiter
│   ├── call_control.py           # 三段式 CallController：阶段判定 + 指数退避
│   ├── executors.py              # Executor：编排 controller + structured output
│   ├── providers/
│   │   ├── base.py               # BaseProvider 抽象
│   │   ├── registry.py           # ProviderRegistry：按 provider 名称注册/创建
│   │   ├── openai_compatible.py  # OpenAI 兼容协议适配器（含 JSON Schema/Object 模式）
│   │   └── anthropic.py          # Anthropic Messages API 适配器
│   ├── router/
│   │   ├── engine.py             # RoutingEngine：能力匹配 + 优先级 + 拒绝原因
│   │   ├── caller.py             # RoutingCaller：执行路由 + fallback
│   │   ├── health.py             # HealthTracker：成功率/延迟/熔断指标
│   │   └── store.py              # 路由日志持久化
│   ├── structured_output.py      # JSON 提取 + Schema 校验 + 修复循环
│   ├── prompt_manager.py         # 提示词模板版本管理
│   ├── prompts/                  # Prompt Bundle 高级模板
│   ├── trace_logger.py           # TraceLogger：写入 SQLite，记录 TTFT/延迟/Token/成本
│   ├── idempotency.py            # 幂等键存储
│   └── audit.py                  # 审计日志
├── test_api_comprehensive.py     # API 层综合测试（推荐运行：4 大模块 / 16 用例）
├── test_comprehensive.py         # 内部组件综合测试（Adapter/Router/重试/流式/Schema/可观测）
├── test_gateway.py               # 路由层冒烟测试
├── test_unified_output.py        # 结构化输出测试
├── test_prompt_bundle.py         # 提示词 Bundle 测试
├── test_routing.py               # 路由策略测试
├── test_error_retry_rate.py      # 错误/重试/限流测试
├── test_trace_enhanced.py        # Trace 增强字段测试
├── test_loop_trace.py            # 循环+Trace 测试
├── test_agent_loop.py            # 智能体循环测试
└── .pylibs/                      # 本地化依赖目录（已预装 fastapi/uvicorn/openai/httpx 等）
```

**核心代码逻辑速览**
- **启动流程**：`main.py:lifespan` 加载配置 → 创建 ProviderRegistry → 装配 CallController/Executors/路由器/限流器 → 挂到 `app.state.gateway`
- **一次调用链路**：`/v1/chat/completions` → 限流检查 → `_chat_sync` / `_chat_stream` → NormalExecutor.execute → CallController.call → ProviderRegistry.create(provider=...) → BaseProvider.chat / stream → TraceLogger 记录 → 渲染响应
- **重试策略**：`CallController` 根据 `ProviderError.stage`（CONNECTION / FIRST_TOKEN / STREAM）选择对应阶段策略，阶段策略由 `RetryPolicy` 定义（max_retries + 基础/最大退避 + 抖动 + 上限）

---

## 4. 环境配置指南

### 4.1 配置大模型 API 密钥

**密钥占位符定义在 `config/models.json` 的 `api_key` 字段**（用 `{env:XXX}` 占位，实际密钥读取环境变量）：

```json
{
  "models": [
    {
      "name": "deepseek-chat",
      "provider": "openai_compatible",
      "model_name": "deepseek-v4-flash-260425",
      "base_url": "https://ark.cn-beijing.volces.com/api/coding/v3",
      "api_key": "{env:DB_API_KEY}",          // ← 占位符，启动时读取环境变量 DB_API_KEY
      ...
    },
    {
      "name": "claude",
      "provider": "anthropic",
      "model_name": "claude-3-5-sonnet-latest",
      "base_url": "https://api.anthropic.com",
      "api_key": "{env:ANTHROPIC_API_KEY}",   // ← 占位符，启动时读取环境变量 ANTHROPIC_API_KEY
      ...
    }
  ]
}
```

> 命名约定：`{env:VAR_NAME}` 中的 `VAR_NAME` 必须在系统环境变量中存在。Gateway 启动时自动解析。

### 4.2 配置方法

**方法 1：直接设置环境变量（推荐开发环境）**

Windows PowerShell：
```powershell
$env:DB_API_KEY = "sk-your-deepseek-or-volcengine-key"
$env:ANTHROPIC_API_KEY = "sk-ant-your-anthropic-key"
```

Windows CMD：
```cmd
set DB_API_KEY=sk-your-key
set ANTHROPIC_API_KEY=sk-ant-your-key
```

Linux / macOS：
```bash
export DB_API_KEY="sk-your-key"
export ANTHROPIC_API_KEY="sk-ant-your-key"
```

**方法 2：使用 `.env` 文件（推荐生产环境）**

在项目根目录创建 `.env`：
```env
DB_API_KEY=sk-your-key
ANTHROPIC_API_KEY=sk-ant-your-key

# 可选：调整限流参数
RATE_LIMIT_PER_MINUTE=60
MODEL_RATE_LIMIT_PER_MINUTE=120

# 可选：修改数据库与提示词目录
DB_PATH=data/gateway.db
PROMPT_DIR=prompts
BUNDLE_DIR=prompts/bundles
MODELS_FILE=config/models.json
```

### 4.3 各组件配置说明

| 配置项 | 环境变量 | 默认值 | 说明 |
|---|---|---|---|
| 全局请求限流 | `RATE_LIMIT_PER_MINUTE` | 60 | 每分钟允许的请求数（令牌桶） |
| 按模型限流 | `MODEL_RATE_LIMIT_PER_MINUTE` | 120 | 每个模型独立的每分钟请求数 |
| 监听端口 | — | 8000 | 启动端口（修改 `main.py` 末尾） |
| 数据库路径 | `DB_PATH` | `data/gateway.db` | Trace/审计/路由日志存放 |
| 模型配置 | `MODELS_FILE` | `config/models.json` | 模型注册表 |

### 4.4 依赖项

项目已在 `.pylibs/` 预装好以下依赖（**无需额外 `pip install`**，直接 `python main.py` 即可启动）：

- `fastapi` — Web 框架
- `uvicorn` — ASGI 服务器
- `pydantic` v2 — 数据建模与校验
- `httpx` — HTTP 客户端（用于适配器）
- `openai` — OpenAI 官方 SDK
- `anyio` / `h11` / `idna` — 异步运行时依赖
- `jiter` — 高速 JSON 解析（OpenAI SDK 依赖）

**若要在外部环境运行**，最小依赖列表：
```bash
pip install fastapi uvicorn pydantic httpx openai
```

---

## 5. 启动指南

### 5.1 开发环境（自动 reload）

```powershell
cd d:\workshop\ai_workshop\agent_test1\lesson1-7
$env:DB_API_KEY = "sk-your-key"
$env:ANTHROPIC_API_KEY = "sk-ant-your-key"
python main.py
```

启动成功后会看到类似日志：
```
[gateway] 已加载 3 个模型、0 个 Prompt 模板、0 个 Prompt Bundle、2 个适配器能力声明
INFO:     Uvicorn running on http://0.0.0.0:8000
```

### 5.2 生产环境（推荐 gunicorn + 多 worker）

```bash
export DB_API_KEY="sk-your-key"
export ANTHROPIC_API_KEY="sk-ant-your-key"
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4 --log-level info
```

> 提示：单进程下网关限流是进程内共享的；多 worker 时按模型限流会按 worker 独立计数，生产部署需要前置负载均衡或外部限流。

### 5.3 健康检查

```bash
curl http://localhost:8000/health
# {"status": "ok"}
```

### 5.4 常用启动参数

| 参数 | 用途 |
|---|---|
| `--host 127.0.0.1` | 仅本机访问 |
| `--port 9000` | 修改端口 |
| `--workers 2` | 启动 2 个进程 |
| `--reload` | 代码改动自动重启（仅开发） |
| `--log-level debug` | 调试日志（含重试退避细节） |

---

## 6. API 使用示例

### 6.1 同步调用（非流式）

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-chat",
    "messages": [
      {"role": "user", "content": "用一句话介绍北京。"}
    ],
    "temperature": 0.7,
    "max_tokens": 256
  }'
```

**响应示例**：
```json
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "created": 1700000000,
  "model": "deepseek-v4-flash-260425",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "北京是中国的首都..."},
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
  "latency_ms": 845.2,
  "cost": 0.000088,
  "trace_id": "trace-uuid-here",
  "retries": 0
}
```

### 6.2 流式调用（SSE）

```bash
curl -N -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-chat",
    "stream": true,
    "messages": [{"role": "user", "content": "用一句话介绍北京。"}]
  }'
```

**响应（增量 + 终态）**：
```
data: {"id":"chatcmpl-...","object":"chat.completion.chunk","choices":[{"delta":{"content":"北"}}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk","choices":[{"delta":{"content":"京"}}]}

...

data: {"id":"chatcmpl-...","object":"chat.completion.chunk","usage":{"prompt_tokens":12,"completion_tokens":8,"total_tokens":20}}

data: {"type":"stream_terminal","state":"normal","usage":{...}}

data: [DONE]
```

### 6.3 结构化输出（JSON Schema）

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-chat",
    "messages": [{"role": "user", "content": "生成一个虚构用户"}],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "User",
        "schema": {
          "type": "object",
          "properties": {
            "name": {"type": "string"},
            "age":  {"type": "integer"}
          },
          "required": ["name", "age"]
        }
      }
    }
  }'
```

**响应**：
```json
{
  "choices": [{
    "message": {
      "role": "assistant",
      "content": "{\"name\":\"Alice\",\"age\":30}"
    },
    "finish_reason": "stop"
  }],
  "structured_output": {"name": "Alice", "age": 30},
  ...
}
```

### 6.4 切换到 Claude

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude",
    "messages": [{"role": "user", "content": "Hello"}]
  }'
```

### 6.5 查询 Trace

```bash
# 从同步响应的 trace_id 字段拿到 ID
curl http://localhost:8000/v1/traces/trace-uuid-here
```

**Trace 响应**（包含 TTFT、总延迟、生成延迟、Token、成本）：
```json
{
  "trace_id": "trace-uuid-here",
  "model": "deepseek-v4-flash-260425",
  "provider": "openai_compatible",
  "status": "success",
  "input_tokens": 12,
  "output_tokens": 8,
  "total_tokens": 20,
  "cost": 0.000088,
  "ttft_ms": 245.1,
  "total_latency_ms": 845.2,
  "generation_latency_ms": 600.1
}
```

### 6.6 提示词模板调用

```bash
# 前提：prompts/greet.json 存在模板，变量 {name} {product}
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-chat",
    "messages": [{"role": "user", "content": "hi"}],
    "prompt_template": "greet",
    "template_variables": {"name": "Tom", "product": "AI"}
  }'
```

### 6.7 请求参数说明

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `model` | string | ✓ | 路由 key，须在 `config/models.json` 中存在 |
| `messages` | array | ✓ | OpenAI 格式消息列表 |
| `stream` | bool | ✗ | 是否流式（SSE） |
| `temperature` | float | ✗ | 0~2，缺省使用模型默认 |
| `max_tokens` | int | ✗ | 单次最大输出 token |
| `top_p` | float | ✗ | 核采样 |
| `response_format` | object | ✗ | `{"type":"json_object"}` 或 `{"type":"json_schema","json_schema":{...}}` |
| `prompt_template` | string | ✗ | 提示词模板名（按版本号默认取最新） |
| `template_version` | string | ✗ | 指定模板版本号（如 `"1.0.0"`） |
| `template_variables` | object | ✗ | 模板变量映射 |

### 6.8 响应格式说明

| 字段 | 说明 |
|---|---|
| `id` / `object` / `created` / `model` | OpenAI 标准字段 |
| `choices[].message.content` | 文本响应 |
| `choices[].finish_reason` | `stop` / `length` / `error` |
| `usage.prompt_tokens` / `completion_tokens` / `total_tokens` | Token 用量 |
| `latency_ms` | 网关记录的总耗时（毫秒） |
| `cost` | 本次调用的成本（USD） |
| `trace_id` | 关联到 `/v1/traces/{id}` |
| `retries` | 本次调用的重试次数 |
| `structured_output` | 结构化输出校验通过后的对象（仅在指定 `response_format` 时返回） |

---

## 7. 测试方法

### 7.1 推荐：`test_api_comprehensive.py`（API 层综合测试）

**测试覆盖**：统一抽象层 / 流式 / 结构化 / 提示词版本 / 可观测 / 韧性（错误码+重试+限流）共 **4 大模块 / 16 用例**。

**前置条件**：
1. 已安装依赖（`.pylibs/` 包含必要包）
2. 设置环境变量（任意值即可，FakeProvider 不真发请求）：
   ```powershell
   $env:DB_API_KEY = "test-key"
   $env:ANTHROPIC_API_KEY = "test-key"
   ```
3. 不需要启动 `main.py`（测试自带 `TestClient`）

**运行命令**：
```powershell
cd d:\workshop\ai_workshop\agent_test1\lesson1-7
$env:PYTHONDONTWRITEBYTECODE="1"   # 可选：避免 __pycache__ 写权限问题
python test_api_comprehensive.py
```

**预期输出**（节选）：
```
====================================================================
AI 服务接口综合测试 —— 4 大模块 / 16 用例
====================================================================

====================================================================
[统一抽象层] 动态路由（按 model 分发）
====================================================================
[统一抽象层] 动态路由：按 model 字段分发到对应适配器
  输入: model=deepseek-chat
  输出: status=200, model=deepseek-v4-flash-260425, content='来自 openai_compatible 的响应'
  输入: model=claude
  输出: status=200, model=claude-3-5-sonnet-latest, content='来自 anthropic 的响应'
  => 结果: 通过

...

====================================================================
汇总: 共 16 个用例 | 通过 16 | 失败 0
====================================================================
```

**关键特性**：
- **完全离线**：注入 `FakeProvider` 到 `ProviderRegistry`，不真发请求
- **无真实等待**：用 `mock.patch("app.call_control.asyncio.sleep")` 拦截重试退避
- **精准限流模拟**：直接操作 `model_limiter._buckets` 耗尽令牌验证 429
- **每个用例打印**：输入参数 → 实际输出 → 通过/失败

### 7.2 其他测试文件

```powershell
python test_comprehensive.py        # 内部组件综合（Adapter/Router/重试/流式/Schema/可观测）
python test_gateway.py              # 网关路由冒烟
python test_unified_output.py       # 结构化输出专项
python test_prompt_bundle.py        # 提示词 Bundle 专项
python test_routing.py              # 路由策略
python test_error_retry_rate.py     # 错误码/重试/限流
python test_trace_enhanced.py       # Trace 增强字段
python test_loop_trace.py           # 循环 + Trace
python test_agent_loop.py           # 智能体循环
```

### 7.3 测试技巧

- 设置 `PYTHONDONTWRITEBYTECODE=1` 跳过 `__pycache__` 写入（在沙箱/只读环境有用）
- 调整 `MockTransport` / `FakeProvider` 行为以覆盖更多边界场景

---

## 8. 常见问题解答（FAQ）

### Q1：启动时报 `KeyError: 'DB_API_KEY'` 或模型 `api_key` 解析失败？
**A**：`config/models.json` 中的 `{env:XXX}` 占位符会在 `Settings().resolve()` 时读取系统环境变量。请确保：
- 启动前 `echo $env:DB_API_KEY` 能看到值
- Windows PowerShell 中使用 `$env:VAR = "value"` 设置，CMD 中用 `set VAR=value`
- 名称必须完全一致（区分大小写）

### Q2：调用 `/v1/chat/completions` 返回 404 + `model_not_found`？
**A**：请求中的 `model` 字段必须在 `config/models.json` 中存在。当前支持 `deepseek-chat`、`deepseek-chat-backup`、`claude`。如需新增模型，在 `config/models.json` 中追加一项即可。

### Q3：调用返回 400 + `request_validation_error`？
**A**：`messages` 字段缺失或格式错误。OpenAI 格式要求：
```json
{"messages": [{"role": "user", "content": "..."}]}
```
`role` 仅接受 `system` / `user` / `assistant` / `tool`。

### Q4：调用返回 429 + `rate_limit_exceeded`？
**A**：触发了限流。响应头包含 `X-RateLimit-Limit` / `X-RateLimit-Remaining` / `Retry-After`。
- 调整 `RATE_LIMIT_PER_MINUTE`（全局）或 `MODEL_RATE_LIMIT_PER_MINUTE`（按模型）
- 多 worker 部署时各进程独立计数，需要前置负载均衡

### Q5：调用返回 502 + `all_candidates_failed`？
**A**：主模型与所有 fallback 模型均失败。检查：
- 上游 API 是否可达
- `api_key` 是否有效
- 查看 `trace_id` 对应的 Trace 详情
- 调整对应阶段（CONNECTION / FIRST_TOKEN / STREAM）的 `RetryPolicy` 参数

### Q6：流式调用没看到 `usage` 事件？
**A**：只有当上游支持并将 usage 通过流式响应返回时才会出现。OpenAI 兼容协议默认在最后一个 chunk 返回 usage；Anthropic 通过 `message_delta` 事件返回。检查模型是否声明了 `supports_streaming_usage`。

### Q7：结构化输出（JSON Schema）校验失败？
**A**：
- 检查 `response_format.json_schema.schema` 是否符合 JSON Schema 规范
- 网关默认最多修复 3 次（可在 `StructuredOutputHandler` 中调整 `max_repair_attempts`）
- 校验失败时响应包含 `error.code = "structured_output_invalid"`，并附带具体校验失败原因

### Q8：提示词模板找不到？
**A**：
- 在 `prompts/` 目录下创建 `{name}.json` 文件（或在 `BUNDLE_DIR` 配置的目录下）
- 模板格式：
  ```json
  {
    "name": "greet",
    "version": "1.0.0",
    "template": "你好，{name}！",
    "description": "问候模板"
  }
  ```
- 多版本时同名文件多个 version 字段
- 模板变量未传齐时会返回 `template_render_error`

### Q9：Trace 写不进数据库？
**A**：
- 默认数据库路径 `data/gateway.db`，首次启动会自动创建目录
- 检查进程对 `data/` 目录是否有写权限
- 多 worker 共享数据库时注意 SQLite 并发写锁

### Q10：Anthropic 适配器报 `supports_json_schema: false`？
**A**：当前实现未启用 Claude 的结构化输出。设置 `response_format` 时会自动降级或返回 `model_capability_unsupported` 错误。Claude 适配器对结构化输出的支持可通过 `app/providers/anthropic.py` 扩展。

### Q11：测试中 `model_limiter._buckets` 直接访问安全吗？
**A**：测试中这是受控操作；生产代码中请通过 `TokenBucketLimiter.acquire()` 接口访问。

### Q12：如何新增一个模型供应商？
**A**：
1. 在 `app/providers/` 下新建适配器类（继承 `BaseProvider`，实现 `chat` / `stream`）
2. 在 `app/providers/registry.py` 中注册
3. 在 `app/capabilities.py` 中声明能力
4. 在 `config/models.json` 中添加模型条目（指定 `provider` 为新适配器名）

### Q13：生产部署建议？
**A**：
- 前置 nginx/网关做 TLS 终止和负载均衡
- 使用 `gunicorn -k uvicorn.workers.UvicornWorker` 启动多 worker
- Trace/审计数据库定期归档（默认 SQLite，可改 `aiosqlite` 连接外部 PG）
- 关键指标接 Prometheus / OTLP（扩展 `app/observability/metrics.py`）
- API Key 走 Secret Manager，不要明文写入 `models.json`

---

## 附录 A：错误码速查

| HTTP | code | 含义 |
|---|---|---|
| 400 | `request_validation_error` | 请求体不符合 schema |
| 400 | `model_capability_unsupported` | 模型不支持所请求的能力（如 Anthropic 不支持 json_schema） |
| 404 | `model_not_found` | model 字段未在 models.json 中 |
| 429 | `rate_limit_exceeded` | 全局或按模型限流触发 |
| 429 | `concurrency_limit_exceeded` | 并发数超过上限 |
| 502 | `all_candidates_failed` | 主模型 + 全部 fallback 失败 |
| 500 | `internal_error` | 网关内部未捕获异常 |
| 500 | `template_render_error` | 提示词模板渲染失败（变量缺失/版本不存在） |

## 附录 B：版本信息

- FastAPI 框架
- Python 3.10+
- 数据库：SQLite（默认）
- 支持供应商：OpenAI 兼容协议、Anthropic Messages API
