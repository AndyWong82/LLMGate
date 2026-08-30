"""Prompt Bundle 数据模型：超越简单字符串存储的完整模板组成架构。

9 大组成部分：
1. System Prompt 模板（template）
2. 输入变量 Schema（input_schema）
3. Few-shot 示例集（few_shot）
4. 输出 JSON Schema（output_json_schema）
5. 工具定义版本（tool_version）
6. 默认逻辑模型和生成参数（default_model / generation_params）
7. Context 预算管理（context_budget）
8. Eval 集与通过门槛（eval_set / eval_thresholds）
9. 变更说明和状态（changes / status）
"""
import time
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class BundleStatus(str, Enum):
    """Prompt Bundle 生命周期状态"""
    DRAFT = "draft"              # 草稿
    TEST = "test"                # 测试
    PRODUCTION = "production"    # 生产
    DEPRECATED = "deprecated"    # 废弃


class InputVariableSchema(BaseModel):
    """输入变量定义：类型、长度限制、格式要求、默认值"""
    name: str
    type: Literal["string", "integer", "number", "boolean", "array", "object"] = "string"
    required: bool = True
    min_length: int | None = None       # string 长度 / array 元素数下限
    max_length: int | None = None       # string 长度 / array 元素数上限
    min_value: float | None = None      # number/integer 下限
    max_value: float | None = None      # number/integer 上限
    pattern: str | None = None          # string 正则格式
    enum: list[Any] | None = None       # 允许取值
    default: Any | None = None
    description: str = ""


class FewShotExample(BaseModel):
    """Few-shot 示例：输入输出配对及必要说明"""
    input: dict = Field(default_factory=dict)
    output: str = ""
    description: str = ""


class ToolVersionRef(BaseModel):
    """工具定义版本标识，确保兼容性"""
    spec_version: str = "1.0"
    tools: list[str] = Field(default_factory=list)


class ContextBudget(BaseModel):
    """Context 预算管理：上下文窗口分配策略"""
    total_tokens: int = 8192
    history_ratio: float = 0.4       # 历史对话空间占比
    tool_result_ratio: float = 0.2   # 工具返回结果空间占比
    output_ratio: float = 0.2        # 输出空间占比
    reserved_ratio: float = 0.2      # 保留空间占比

    def allocation(self) -> dict[str, int]:
        total = max(self.total_tokens, 1)
        return {
            "history_tokens": int(total * self.history_ratio),
            "tool_result_tokens": int(total * self.tool_result_ratio),
            "output_tokens": int(total * self.output_ratio),
            "reserved_tokens": int(total * self.reserved_ratio),
        }


class EvalCase(BaseModel):
    """评估用例：输入 + 期望输出"""
    id: str
    input: dict = Field(default_factory=dict)
    expected: str | dict | None = None


class EvalThresholds(BaseModel):
    """Eval 通过门槛：量化性能标准"""
    accuracy: float | None = None     # 准确率
    recall: float | None = None       # 召回率
    f1: float | None = None
    pass_rate: float | None = None    # 通过率


class ChangeNote(BaseModel):
    """变更说明"""
    version: str
    date: str
    notes: str


class PromptBundle(BaseModel):
    """完整的 Prompt Bundle 定义"""
    name: str
    version: str
    description: str = ""
    status: BundleStatus = BundleStatus.DRAFT
    # 1. System Prompt 模板（支持 {{variable}} 与 {% if %} 语法）
    template: str
    # 2. 输入变量 Schema
    input_schema: list[InputVariableSchema] = Field(default_factory=list)
    # 3. Few-shot 示例集
    few_shot: list[FewShotExample] = Field(default_factory=list)
    # 4. 输出 JSON Schema
    output_json_schema: dict | None = None
    # 5. 工具定义版本
    tool_version: ToolVersionRef | None = None
    # 6. 默认逻辑模型和生成参数
    default_model: str | None = None
    generation_params: dict = Field(default_factory=dict)   # temperature / max_tokens 等
    # 7. Context 预算管理
    context_budget: ContextBudget = Field(default_factory=ContextBudget)
    # 8. Eval 集与通过门槛
    eval_set: list[EvalCase] = Field(default_factory=list)
    eval_thresholds: EvalThresholds = Field(default_factory=EvalThresholds)
    # 9. 变更说明和状态
    changes: list[ChangeNote] = Field(default_factory=list)
    created_at: str = Field(
        default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))
