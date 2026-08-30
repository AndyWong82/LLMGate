"""ModelConfig 配置模块：模型名称、API 地址、密钥、备用模型等集中管理"""
import json
import os
from pathlib import Path

from pydantic import BaseModel, Field

from .schemas import RetryConfig


class ModelConfig(BaseModel):
    """单个模型的网关内配置"""
    name: str                                   # 网关内别名（调用方使用）
    provider: str = "openai_compatible"         # 提供商类型（对应 Provider 注册表）
    model_name: str                             # 上游实际模型 ID
    base_url: str                               # API 地址
    api_key: str = ""                           # 访问密钥（支持 {env:VAR} 引用环境变量）
    temperature: float = 0.7
    max_tokens: int = 1024
    timeout: float = 60.0
    # 结构化输出能力标识
    supports_json_schema: bool = True           # 支持 json_schema 格式
    supports_json_object: bool = True           # 支持 json_object 格式
    # 备用模型（网关内别名），主模型失败时按序切换
    fallback_models: list[str] = Field(default_factory=list)
    # 路由优先级（数值越大越优先；路由决策时使用）
    priority: int = 0
    # 能力覆盖/补充声明：{能力名: "full"/"partial"/"none"}，覆盖适配器默认声明
    capabilities: dict[str, str] = Field(default_factory=dict)
    # 计费（每百万 Token 成本，元）
    input_price_per_million: float = 0.0
    output_price_per_million: float = 0.0
    # 模型级重试配置（None 表示使用全局默认）
    retry_config: RetryConfig | None = None

    def calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """根据用量与单价计算本次调用成本"""
        return (input_tokens / 1_000_000) * self.input_price_per_million + \
               (output_tokens / 1_000_000) * self.output_price_per_million


def _resolve_env(value: str) -> str:
    """将 {env:VAR} 形式的字符串替换为环境变量值"""
    if isinstance(value, str) and value.startswith("{env:") and value.endswith("}"):
        return os.getenv(value[5:-1], "")
    return value


class ModelConfigManager:
    """从配置文件加载/管理全部模型配置"""

    def __init__(self, config_file: Path):
        self.config_file = Path(config_file)
        self._models: dict[str, ModelConfig] = {}

    def load(self) -> "ModelConfigManager":
        """加载配置文件中的模型列表"""
        if not self.config_file.exists():
            raise FileNotFoundError(f"模型配置文件不存在: {self.config_file}")
        data = json.loads(self.config_file.read_text(encoding="utf-8"))
        for item in data.get("models", []):
            cfg = ModelConfig(**item)
            cfg.api_key = _resolve_env(cfg.api_key)
            self._models[cfg.name] = cfg
        return self

    def get(self, name: str) -> ModelConfig:
        """按网关内别名获取模型配置"""
        try:
            return self._models[name]
        except KeyError:
            raise KeyError(f"模型不存在: {name}")

    def all(self) -> list[ModelConfig]:
        return list(self._models.values())

    def register(self, cfg: ModelConfig) -> None:
        self._models[cfg.name] = cfg
