"""全局配置：文件路径、默认参数等"""
import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent  # lesson1-6/


def _resolve_env(value: str) -> str:
    """将 {env:VAR} 形式的字符串替换为环境变量值"""
    if isinstance(value, str) and value.startswith("{env:") and value.endswith("}"):
        return os.getenv(value[5:-1], "")
    return value


@dataclass
class Settings:
    """网关运行配置"""
    models_file: Path = BASE_DIR / "config" / "models.json"      # 模型集中配置
    prompt_dir: Path = BASE_DIR / "config" / "prompts"           # Prompt 模板目录
    bundle_dir: Path = BASE_DIR / "config" / "bundles"           # Prompt Bundle 目录
    db_path: Path = BASE_DIR / "data" / "traces.db"              # Trace 持久化数据库
    default_timeout: float = 60.0                                # 默认调用超时（秒）
    # ---- 安全机制 ----
    gateway_api_key: str = "{env:GATEWAY_API_KEY}"   # 网关自身鉴权 Key；为空则不校验
    rate_limit_enabled: bool = True                  # 是否启用限流
    rate_limit_per_minute: int = 60                  # 每分钟每客户端最大请求数
    model_rate_limit_per_minute: int = 120           # 每分钟每个模型的最大请求数（按模型独立限流）

    def resolve(self) -> "Settings":
        """将 {env:VAR} 形式的字段解析为环境变量值"""
        self.gateway_api_key = _resolve_env(self.gateway_api_key)
        return self
