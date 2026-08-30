"""全局枚举定义"""
from enum import Enum


class CallStatus(str, Enum):
    """一次模型调用的最终状态"""
    SUCCESS = "success"      # 主模型调用成功
    FALLBACK = "fallback"    # 主模型失败，已切换备用模型成功
    FAILED = "failed"        # 全部失败
    TIMEOUT = "timeout"      # 超时


class StructuredFormat(str, Enum):
    """结构化输出格式"""
    JSON_SCHEMA = "json_schema"   # 支持 JSON Schema 的严格结构化输出
    JSON_OBJECT = "json_object"   # 仅保证输出合法 JSON 对象
    NONE = "none"                 # 不要求结构化输出
