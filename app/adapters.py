"""多模型 Adapter 层：标准化适配器接口。

- 统一接入协议转换：各服务商差异在本层被归一化为 ProviderRequest/ProviderResult/StreamEvent
- 能力声明：每个适配器明确声明支持的能力集（供能力注册表与路由引擎使用）
- 同步 / 异步双调用模式：异步为本（FastAPI 环境），同步为面向脚本 / CLI / 测试
"""
import asyncio
from typing import AsyncIterator

from .capabilities import (AdapterCapabilities, Capability, CapabilitySpec,
                           CapabilitySupport, build_adapter_capabilities)
from .providers.base import (BaseProvider, ProviderRequest, ProviderResult,
                             StreamEvent)


class ModelAdapter(BaseProvider):
    """标准化模型适配器基类。

    子类需实现 chat()/stream()（异步模式）并声明 declared_capabilities 能力集。
    """

    # 能力声明：{能力名: "full"/"partial"/"none" 或 {"support", "version", "constraints"}}
    declared_capabilities: dict = {}

    # ---- 能力声明 ----
    def capabilities_declaration(self) -> AdapterCapabilities:
        return build_adapter_capabilities(self.name, self.declared_capabilities)

    # ---- 同步调用模式（面向非异步环境：脚本 / CLI / 测试） ----
    def chat_sync(self, req: ProviderRequest) -> ProviderResult:
        """同步调用：阻塞等待完整结果（不能在已运行的事件循环中调用）"""
        return asyncio.run(self.chat(req))

    def stream_sync(self, req: ProviderRequest) -> list[StreamEvent]:
        """同步流式：一次性收集全部事件后返回"""
        return asyncio.run(self._collect_stream(req))

    async def _collect_stream(self, req: ProviderRequest) -> list[StreamEvent]:
        return [evt async for evt in self.stream(req)]
