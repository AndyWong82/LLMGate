"""能力注册表系统：能力模型、适配器能力声明、多维检索与元数据管理"""
from enum import Enum

from pydantic import BaseModel, Field


class Capability(str, Enum):
    """系统支持的能力类型（可扩展其他特定领域能力）"""
    STREAMING = "streaming"                    # 流式响应
    STRUCTURED_OUTPUT = "structured_output"   # 结构化输出（通用）
    JSON_SCHEMA = "json_schema"                # JSON Schema 严格结构化
    JSON_OBJECT = "json_object"                # JSON 对象输出
    TOOL_CALLING = "tool_calling"              # 工具调用
    FUNCTION_CALLING = "function_calling"      # 旧版函数调用
    VISION = "vision"                          # 多模态视觉
    EMBEDDINGS = "embeddings"                  # 向量化
    LONG_CONTEXT = "long_context"              # 长上下文


class CapabilitySupport(str, Enum):
    """能力支持程度"""
    FULL = "full"        # 完整支持
    PARTIAL = "partial"  # 部分支持（有约束）
    NONE = "none"        # 不支持


class CapabilitySpec(BaseModel):
    """单一能力的元数据：版本、支持程度与约束条件"""
    capability: Capability
    version: str = "1.0"
    support: CapabilitySupport = CapabilitySupport.FULL
    constraints: dict = Field(default_factory=dict)   # 约束，如 max_tokens、上下文窗口等


class AdapterCapabilities(BaseModel):
    """一个适配器（模型）声明的完整能力集"""
    adapter: str
    capabilities: dict[Capability, CapabilitySpec] = Field(default_factory=dict)

    def supports(self, cap: Capability) -> CapabilitySupport:
        spec = self.capabilities.get(cap)
        return spec.support if spec else CapabilitySupport.NONE

    def spec(self, cap: Capability) -> CapabilitySpec | None:
        return self.capabilities.get(cap)


def build_adapter_capabilities(adapter_name: str,
                               declared: dict) -> AdapterCapabilities:
    """由适配器声明的 {capability: 级别或配置} 字典构建 AdapterCapabilities"""
    caps: dict[Capability, CapabilitySpec] = {}
    for key, val in declared.items():
        try:
            cap = Capability(key)
        except ValueError:
            continue
        if isinstance(val, str):
            support, version, constraints = val, "1.0", {}
        else:
            support = val.get("support", "full")
            version = val.get("version", "1.0")
            constraints = val.get("constraints", {})
        caps[cap] = CapabilitySpec(capability=cap, support=CapabilitySupport(support),
                                   version=version, constraints=constraints)
    return AdapterCapabilities(adapter=adapter_name, capabilities=caps)


class CapabilityRegistry:
    """结构化能力注册表：适配器类型 -> 能力声明；支持按能力/支持程度多维检索"""

    def __init__(self):
        self._adapters: dict[str, AdapterCapabilities] = {}

    def register(self, caps: AdapterCapabilities) -> None:
        self._adapters[caps.adapter] = caps

    def get(self, adapter: str) -> AdapterCapabilities | None:
        return self._adapters.get(adapter)

    def all(self) -> list[AdapterCapabilities]:
        return list(self._adapters.values())

    def query(self, capability: Capability | None = None,
              support: CapabilitySupport | None = None,
              adapter: str | None = None) -> list[dict]:
        """按能力类型 / 支持程度 / 适配器名多维检索"""
        rows = []
        for name, caps in self._adapters.items():
            if adapter and name != adapter:
                continue
            for cap, spec in caps.capabilities.items():
                if capability is not None and cap != capability:
                    continue
                if support is not None and spec.support != support:
                    continue
                rows.append({
                    "adapter": name,
                    "capability": cap.value,
                    "version": spec.version,
                    "support": spec.support.value,
                    "constraints": spec.constraints,
                })
        return rows
