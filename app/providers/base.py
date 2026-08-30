"""Provider 抽象层：定义统一的模型调用接口，隔离不同服务商差异"""
from abc import ABC, abstractmethod
from enum import Enum
from typing import AsyncIterator

from pydantic import BaseModel, Field, model_validator

from ..enums import StructuredFormat
from ..schemas import ChatMessage, UsageInfo


class StructuredOutputSpec(BaseModel):
    """内部结构化输出规格（供应商无关，由各 Provider 翻译成自家协议参数）"""
    format: StructuredFormat
    json_schema: dict | None = None


class ProviderRequest(BaseModel):
    """归一化后的模型调用请求（与具体服务商无关）"""
    model_name: str                              # 上游实际模型 ID
    messages: list[ChatMessage]
    temperature: float = 0.7
    top_p: float | None = None                   # 供应商可选的采样参数
    frequency_penalty: float | None = None       # 频率惩罚（供应商可选）
    presence_penalty: float | None = None        # 存在惩罚（供应商可选）
    logit_bias: dict | None = None               # Token 偏置（供应商可选）
    seed: int | None = None                      # 采样随机种子（供应商可选）
    max_tokens: int = 1024
    stop: str | list[str] | None = None          # 停止序列（供应商可选）
    user: str | None = None                      # 调用方标识（供应商可选）
    structured_output: StructuredOutputSpec | None = None   # 结构化输出规格
    timeout: float = 60.0


class StreamEventType(str, Enum):
    """内部流式事件类型：delta / tool_call / usage / done"""
    DELTA = "delta"           # 增量文本
    TOOL_CALL = "tool_call"   # 工具调用
    USAGE = "usage"           # 用量统计
    DONE = "done"             # 完成状态


class ToolCallEvent(BaseModel):
    """工具调用增量事件（OpenAI 风格）"""
    index: int = 0
    id: str = ""
    type: str = "function"
    function: dict = Field(default_factory=dict)   # {"name": ..., "arguments": ...}


class StreamEvent(BaseModel):
    """归一化后的流式事件：各服务商协议在此被翻译为统一领域事件。

    内部统一维护 delta / tool_call / usage / done 四类事件，
    对外再由上层统一封装为 SSE 格式。
    """
    type: StreamEventType = StreamEventType.DELTA
    delta: str = ""                              # delta 增量文本
    tool_calls: list[ToolCallEvent] | None = None   # tool_call 工具调用增量
    usage: UsageInfo | None = None               # usage 用量（通常出现在流末尾）
    done: bool = False                           # done 完成标志

    @model_validator(mode="after")
    def _infer_type(self):
        """未显式指定 type 时，根据负载自动推断事件类型（保持向后兼容）"""
        if self.type == StreamEventType.DELTA:
            if self.usage is not None:
                self.type = StreamEventType.USAGE
            elif self.tool_calls:
                self.type = StreamEventType.TOOL_CALL
            elif self.done:
                self.type = StreamEventType.DONE
        return self


class ProviderResult(BaseModel):
    """归一化后的模型调用结果"""
    content: str
    model_used: str
    usage: UsageInfo
    finish_reason: str = ""
    latency_ms: float = 0.0
    raw: dict = {}
    tool_calls: list[dict] = []           # 同步调用的工具调用结果（完整结构）
    provider_request_id: str | None = None   # 上游请求 ID（用于 trace 错误关联，可空）


class BaseProvider(ABC):
    """所有服务商 Provider 的抽象基类"""

    name: str = "base"

    def __init__(self, base_url: str, api_key: str, timeout: float = 60.0):
        self.base_url = base_url
        self.api_key = api_key
        self.timeout = timeout

    @abstractmethod
    async def chat(self, req: ProviderRequest) -> ProviderResult:
        """非流式调用：返回完整结果"""
        raise NotImplementedError

    @abstractmethod
    async def stream(self, req: ProviderRequest) -> AsyncIterator[StreamEvent]:
        """流式调用：逐块产出归一化后的领域事件 StreamEvent"""
        raise NotImplementedError
