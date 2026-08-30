"""统一执行器：普通调用执行器。

普通调用执行器是系统中最简单、最可靠的处理链路：
  接收同步请求 -> 转发上游 -> 获取完整响应 -> 统一格式输出。

它同时作为所有 fallback 机制和重试策略的基准实现（重试与备用切换由
CallController 统一负责），确保在复杂流程（如智能路由）失效时仍能提供
可靠的基础功能。
"""
import time

from .call_control import CallController, CallControlResult
from .model_config import ModelConfig
from .providers.base import ProviderRequest
from .schemas import RetryConfig
from .structured_output import StructuredOutputHandler


class ExecutedResult:
    """统一输出结果：完整文本 + 结构化解析结果 + 双层校验结果"""
    __slots__ = ("result", "structured", "validated", "schema")

    def __init__(self, result: CallControlResult, structured: dict | None,
                 validated: dict | None, schema: dict | None):
        self.result = result                 # 上游完整响应（含用量/延迟/重试信息）
        self.structured = structured         # 结构化解析结果（供应商 Schema 校验后）
        self.validated = validated           # 应用层 Pydantic 校验后的输出
        self.schema = schema


class NormalExecutor:
    """普通调用执行器：同步请求 -> 上游 -> 完整响应 -> 统一输出"""

    def __init__(self, controller: CallController,
                 structured: StructuredOutputHandler):
        self.controller = controller
        self.structured = structured

    async def execute(self, cfg: ModelConfig, req: ProviderRequest,
                      schema: dict | None = None,
                      model_ref: str | None = None,
                      max_repair_attempts: int = 3,
                      retry_cfg: RetryConfig | None = None) -> ExecutedResult:
        """执行一次同步调用并做结构化输出双层校验。

        重试与 fallback 由 CallController 统一执行（基准策略）。
        """
        start = time.perf_counter()
        result = await self.controller.call(cfg, req, retry_cfg)
        result.latency_ms = result.latency_ms or ((time.perf_counter() - start) * 1000)

        instance, validated = self.structured.validate_dual(
            result.content, schema, model_ref, max_repair_attempts)
        return ExecutedResult(result=result, structured=instance,
                              validated=validated, schema=schema)
