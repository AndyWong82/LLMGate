"""输入变量校验：依据 InputVariableSchema 在模板渲染前严格校验。

硬拒绝策略：
- 缺失必填变量 -> 拒绝
- 类型不匹配 / 超出长度限制 / 违反格式与取值约束 -> 拒绝
- 校验失败返回明确错误信息（具体违规变量名 + 约束要求），不进入上游请求
"""
import re

from ..errors import TemplateError
from .models import InputVariableSchema


def validate_input_variables(schema: list[InputVariableSchema],
                             variables: dict) -> dict:
    """校验输入变量；对缺失的可选变量应用默认值。失败抛出含违规明细的错误。"""
    errors: list[str] = []
    out = dict(variables)
    for field in schema:
        present = field.name in variables and variables[field.name] is not None
        if field.required and not present:
            errors.append(
                f"缺失必填变量 '{field.name}'（类型 {field.type}）")
            continue
        if not present:
            if field.default is not None:
                out[field.name] = field.default
            continue
        err = _check_field(field, variables[field.name])
        if err:
            errors.append(f"变量 '{field.name}': {err}")
    if errors:
        raise TemplateError(
            "输入变量校验失败: " + "；".join(errors),
            status_code=422, code="variable_validation_failed")
    return out


def _check_field(field: InputVariableSchema, value) -> str | None:
    """返回违规描述；合法返回 None"""
    t = field.type
    if t == "string":
        if not isinstance(value, str):
            return f"类型应为 string，实际 {type(value).__name__}"
        if field.min_length is not None and len(value) < field.min_length:
            return f"长度小于最小限制 {field.min_length}"
        if field.max_length is not None and len(value) > field.max_length:
            return f"长度超过最大限制 {field.max_length}"
        if field.pattern and not re.fullmatch(field.pattern, value):
            return f"不匹配格式约束 {field.pattern}"
    elif t == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            return f"类型应为 integer，实际 {type(value).__name__}"
        if field.min_value is not None and value < field.min_value:
            return f"小于最小值 {field.min_value:g}"
        if field.max_value is not None and value > field.max_value:
            return f"大于最大值 {field.max_value:g}"
    elif t == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"类型应为 number，实际 {type(value).__name__}"
        if field.min_value is not None and value < field.min_value:
            return f"小于最小值 {field.min_value:g}"
        if field.max_value is not None and value > field.max_value:
            return f"大于最大值 {field.max_value:g}"
    elif t == "boolean":
        if not isinstance(value, bool):
            return f"类型应为 boolean，实际 {type(value).__name__}"
    elif t == "array":
        if not isinstance(value, list):
            return f"类型应为 array，实际 {type(value).__name__}"
        if field.min_length is not None and len(value) < field.min_length:
            return f"元素数小于最小限制 {field.min_length}"
        if field.max_length is not None and len(value) > field.max_length:
            return f"元素数超过最大限制 {field.max_length}"
    elif t == "object":
        if not isinstance(value, dict):
            return f"类型应为 object，实际 {type(value).__name__}"
    if field.enum is not None and value not in field.enum:
        return f"取值不在允许范围 {field.enum}"
    return None
