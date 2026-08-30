"""Pydantic 请求/响应数据模型，用于 API 入口校验与出口校验"""
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from .enums import CallStatus, StructuredFormat
from .router.models import RoutingRequest


class ContentPart(BaseModel):
    """OpenAI 多模态消息内容片段（本网关仅取 text 文本）"""
    type: str = "text"
    text: str | None = None
    image_url: dict | None = None


class ChatMessage(BaseModel):
    """单条对话消息（兼容 OpenAI 的字符串或内容数组两种形式）"""
    role: Literal["system", "user", "assistant", "tool", "function", "developer"] = "user"
    content: str | list[ContentPart]
    name: str | None = None
    tool_call_id: str | None = None     # tool 角色消息引用工具调用 ID
    tool_calls: list | None = None      # assistant 消息中的工具调用
    function_call: dict | None = None   # 旧版 function 调用


class UsageInfo(BaseModel):
    """Token 用量（内部领域模型）"""
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0       # OpenAI prompt_tokens_details.cached_tokens（缓存命中）
    reasoning_tokens: int = 0    # OpenAI completion_tokens_details.reasoning_tokens（推理）
    total_tokens: int = 0


class OpenAIChatCompletionMessage(BaseModel):
    """OpenAI 响应中的 assistant 消息"""
    role: str = "assistant"
    content: str = ""


class OpenAIChoice(BaseModel):
    """OpenAI 响应中的 choices 元素"""
    index: int = 0
    message: OpenAIChatCompletionMessage
    finish_reason: str | None = None


class OpenAIUsage(BaseModel):
    """OpenAI 风格的 token 用量（出口翻译）"""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class StructuredOutputRequest(BaseModel):
    """结构化输出请求参数"""
    format: StructuredFormat | None = None    # 不填则由系统根据模型能力自动选择
    json_schema: dict | None = None           # JSON Schema（可由 Pydantic model_json_schema 生成）
    pydantic_model: str | None = None         # 应用层 Pydantic 模型引用（"module:ClassName"），第二层独立校验
    max_repair_attempts: int = Field(3, ge=0, le=10)   # JSON 提取/修复最大尝试次数


class RetryConfig(BaseModel):
    """可配置重试策略"""
    max_retries: int = Field(2, ge=0, le=10, description="最大重试次数")
    retry_interval: float = Field(1.0, ge=0.0, description="首次重试间隔（秒）")
    backoff_factor: float = Field(2.0, ge=1.0, description="重试间隔退避系数")
    timeout: float = Field(60.0, gt=0.0, description="单次调用超时（秒）")


class PromptBundleRequest(BaseModel):
    """Prompt Bundle 调用请求（网关扩展）"""
    name: str
    version: str | None = None       # 为空时使用生产/测试中的最新版本
    variables: dict = Field(default_factory=dict)


class ChatRequest(BaseModel):
    """OpenAI Chat Completions 兼容请求体（含网关扩展字段）"""
    # ---- OpenAI 标准字段 ----
    model: str = ""                                      # 网关内模型别名（route 模式下可省略）
    messages: list[ChatMessage] = Field(default_factory=list)
    temperature: float | None = Field(None, ge=0.0, le=2.0)
    top_p: float | None = Field(None, ge=0.0, le=1.0)
    max_tokens: int | None = Field(None, ge=1)
    max_completion_tokens: int | None = Field(None, ge=1)
    n: int | None = Field(None, ge=1, le=128)
    stream: bool = False
    stop: str | list[str] | None = None
    user: str | None = None
    frequency_penalty: float | None = Field(None, ge=-2.0, le=2.0)
    presence_penalty: float | None = Field(None, ge=-2.0, le=2.0)
    logit_bias: dict[str, float] | None = None
    logprobs: bool | None = None
    top_logprobs: int | None = Field(None, ge=0, le=20)
    seed: int | None = None
    response_format: dict | None = None    # OpenAI 风格 {"type": "json_object"|"json_schema"|"text", ...}
    tools: list | None = None
    tool_choice: str | dict | None = None
    parallel_tool_calls: bool | None = None
    store: bool | None = None
    metadata: dict | None = None
    service_tier: str | None = None
    reasoning_effort: Literal["low", "medium", "high"] | None = None
    # ---- 网关扩展字段 ----
    prompt_template: str | None = None
    prompt_template_version: str | None = None
    template_variables: dict = Field(default_factory=dict)
    prompt_bundle: PromptBundleRequest | None = None   # Prompt Bundle 调用（与 prompt_template 二选一）
    # 结构化输出
    structured_output: StructuredOutputRequest | None = None
    # 重试策略（可选，覆盖全局默认）
    retry_config: RetryConfig | None = None
    # 智能路由（与 model 二选一）：按能力声明路由
    route: RoutingRequest | None = None
    # 调用链关联：Loop / Agent 多步调用场景
    run_id: str | None = None                          # 业务运行 ID（同一 run 下可有多 step）
    step_id: str | None = None                          # 步骤 ID（同 run 内唯一）

    @model_validator(mode="after")
    def _validate_request(self):
        if not self.model and not self.route:
            raise ValueError("model 与 route 至少提供其一")
        if not self.messages and not self.prompt_template and not self.prompt_bundle:
            raise ValueError("messages、prompt_template、prompt_bundle 至少提供其一")
        if self.prompt_bundle and (self.prompt_template or self.template_variables):
            raise ValueError("prompt_bundle 与 prompt_template/template_variables 不能同时提供")
        if self.template_variables and not self.prompt_template:
            raise ValueError("提供 template_variables 时必须同时指定 prompt_template")
        if self.max_tokens is not None and self.max_completion_tokens is not None:
            raise ValueError("max_tokens 与 max_completion_tokens 不能同时提供")
        if self.response_format is not None:
            rtype = self.response_format.get("type")
            if rtype not in ("text", "json_object", "json_schema"):
                raise ValueError(f"response_format.type 不支持: {rtype!r}")
        # run_id / step_id 长度与格式校验
        for name, val in (("run_id", self.run_id), ("step_id", self.step_id)):
            if val is not None:
                if len(val) > 64:
                    raise ValueError(f"{name} 长度不能超过 64 字符")
                if not val.replace("-", "").replace("_", "").isalnum():
                    raise ValueError(
                        f"{name} 仅允许字母/数字/中划线/下划线: {val!r}")
        if self.step_id and not self.run_id:
            raise ValueError("指定 step_id 时必须同时指定 run_id")
        return self


class ChatResponse(BaseModel):
    """OpenAI Chat Completions 兼容响应体（含网关扩展字段）"""
    id: str
    object: str = "chat.completion"
    created: int
    model: str                              # resolved：实际使用的上游模型
    requested_model: str                    # 调用方请求的模型别名
    choices: list[OpenAIChoice]
    usage: OpenAIUsage
    system_fingerprint: str | None = None   # OpenAI 标准字段
    # ---- 网关扩展 ----
    cost: float = 0.0
    latency_ms: float = 0.0
    retries: int = 0
    status: CallStatus = CallStatus.SUCCESS
    trace_id: str
    prompt_template: str | None = None
    prompt_template_version: str | None = None
    structured_output: dict | None = None   # 结构化输出的解析结果
    routing: dict | None = None             # 路由决策摘要（启用 route 时返回）
    # ---- 调用链关联 ----
    run_id: str | None = None               # 业务运行 ID
    step_id: str | None = None              # 步骤 ID
    decision_id: str | None = None          # 路由决策 ID（与 routing_decisions.decision_id 关联）


class OpenAIError(BaseModel):
    """OpenAI 规范错误体"""
    message: str
    type: str = "invalid_request_error"
    param: str | None = None
    code: str | None = None


class OpenAIErrorResponse(BaseModel):
    """OpenAI 规范错误响应体：{"error": {...}}"""
    error: OpenAIError


# ============================================================
# Responses API（OpenAI Responses v1 兼容）
# ============================================================

class ResponsesInputMessage(BaseModel):
    """Responses API 输入消息（简化兼容：支持 role + content）"""
    role: Literal["system", "user", "assistant", "developer"] = "user"
    content: str | list[ContentPart]


class ResponsesTextConfig(BaseModel):
    """Responses text 配置"""
    format: dict | None = None


class ResponsesRequest(BaseModel):
    """OpenAI Responses API 兼容请求体

    关键差异（与 Chat Completions 对比）：
    - 用 input 替代 messages
    - 用 model + instructions 等顶层字段
    - 响应格式不同（无 choices，直接 output_text / output 数组）

    本网关在 API Layer 将其翻译为内部 ChatRequest，复用全部执行链路。
    """
    model: str = ""
    input: str | list[ResponsesInputMessage] | None = None
    instructions: str | None = None
    text: ResponsesTextConfig | None = None
    temperature: float | None = Field(None, ge=0.0, le=2.0)
    top_p: float | None = Field(None, ge=0.0, le=1.0)
    max_output_tokens: int | None = Field(None, ge=1)
    stream: bool = False
    stop: str | list[str] | None = None
    user: str | None = None
    frequency_penalty: float | None = Field(None, ge=-2.0, le=2.0)
    presence_penalty: float | None = Field(None, ge=-2.0, le=2.0)
    seed: int | None = None
    store: bool | None = None
    metadata: dict | None = None
    reasoning_effort: Literal["low", "medium", "high"] | None = None
    # ---- 网关扩展 ----
    structured_output: StructuredOutputRequest | None = None
    retry_config: RetryConfig | None = None
    route: RoutingRequest | None = None
    run_id: str | None = None
    step_id: str | None = None

    @model_validator(mode="after")
    def _validate(self):
        if not self.model and not self.route:
            raise ValueError("model 与 route 至少提供其一")
        if self.input is None and not self.instructions:
            raise ValueError("input 或 instructions 至少提供其一")
        for name, val in (("run_id", self.run_id), ("step_id", self.step_id)):
            if val is not None:
                if len(val) > 64:
                    raise ValueError(f"{name} 长度不能超过 64 字符")
                if not val.replace("-", "").replace("_", "").isalnum():
                    raise ValueError(
                        f"{name} 仅允许字母/数字/中划线/下划线: {val!r}")
        if self.step_id and not self.run_id:
            raise ValueError("指定 step_id 时必须同时指定 run_id")
        return self


class ResponsesOutputItem(BaseModel):
    """Responses API 输出项（text 类型）"""
    type: str = "message"
    role: str = "assistant"
    content: list[dict] = Field(default_factory=list)   # [{"type": "text", "text": "..."}]


class ResponsesUsage(BaseModel):
    """Responses API 用量"""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class ResponsesResponse(BaseModel):
    """OpenAI Responses API 兼容响应体"""
    id: str
    object: str = "response"
    created: int
    model: str                              # resolved：实际使用的上游模型
    requested_model: str                    # 请求的模型别名
    status: str = "completed"               # completed / in_progress / failed / cancelled
    output: list[ResponsesOutputItem] = Field(default_factory=list)
    output_text: str = ""                   # 文本输出汇总（网关扩展，方便使用）
    usage: ResponsesUsage
    # ---- 网关扩展 ----
    cost: float = 0.0
    latency_ms: float = 0.0
    retries: int = 0
    trace_id: str
    run_id: str | None = None
    step_id: str | None = None
    structured_output: dict | None = None
    routing: dict | None = None
