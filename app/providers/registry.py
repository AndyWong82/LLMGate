"""Provider 注册表：根据 ModelConfig.provider 类型创建对应的 Provider 实例"""
from typing import Type

from ..model_config import ModelConfig
from .anthropic import AnthropicProvider
from .base import BaseProvider
from .openai_compatible import OpenAICompatibleProvider


class ProviderRegistry:
    """提供商类型 -> Provider 类的映射；新增服务商只需在此注册"""

    _providers: dict[str, Type[BaseProvider]] = {
        "openai_compatible": OpenAICompatibleProvider,
        "anthropic": AnthropicProvider,
    }

    def register(self, provider_type: str, provider_cls: Type[BaseProvider]) -> None:
        self._providers[provider_type] = provider_cls

    def create(self, cfg: ModelConfig) -> BaseProvider:
        try:
            cls = self._providers[cfg.provider]
        except KeyError:
            raise ValueError(f"未注册的 Provider 类型: {cfg.provider}")
        return cls(base_url=cfg.base_url, api_key=cfg.api_key, timeout=cfg.timeout)
