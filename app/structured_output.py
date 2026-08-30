"""结构化输出处理：双层验证、增量解析、有限次 JSON 修复。

双层安全保障：
- 第一层（请求阶段）：json_schema 模式必须携带完整 JSON Schema
  （可直接提供，或指定 pydantic_model 由模型推导出完整 Schema）。
- 第二层（返回结果后）：使用应用层 Pydantic 模型本地严格校验。
  明确区分"供应商声称符合 Schema"与应用层安全需求——即使供应商保证，
  应用层仍执行独立验证。

Structured Streaming 边界：流式 JSON 采用增量解析（不完整片段不做 Schema 校验），
仅在流完全结束后执行最终的完整 Schema 校验。

输出修复边界控制：JSON 提取/修复为有限次尝试（max_repair_attempts），
超限返回明确错误（含失败原因与建议），禁止静默吞错或返回不完整数据。
"""
import json
import re

import jsonschema
from pydantic import BaseModel, ValidationError

from .enums import StructuredFormat
from .errors import StructuredOutputError
from .model_config import ModelConfig
from .providers.base import StructuredOutputSpec


class PydanticModelResolver:
    """解析应用层 Pydantic 模型引用（格式: "module.path:ClassName" 或注册名）"""

    def __init__(self):
        self._named: dict[str, type[BaseModel]] = {}

    def register(self, name: str, model: type[BaseModel]) -> None:
        self._named[name] = model

    def resolve(self, ref: str) -> type[BaseModel]:
        model = self._named.get(ref)
        if model is not None:
            return model
        if ":" in ref:
            mod_path, cls_name = ref.rsplit(":", 1)
            try:
                import importlib
                mod = importlib.import_module(mod_path)
                candidate = getattr(mod, cls_name)
            except Exception as e:
                raise StructuredOutputError(
                    f"无法解析 Pydantic 模型引用 {ref}: {e}",
                    status_code=422, code="pydantic_model_not_found")
            if isinstance(candidate, type) and issubclass(candidate, BaseModel):
                return candidate
            raise StructuredOutputError(
                f"{ref} 不是 Pydantic 模型",
                status_code=422, code="invalid_pydantic_model")
        raise StructuredOutputError(
            f"未知 Pydantic 模型引用: {ref}",
            status_code=422, code="pydantic_model_not_found")


class JsonRepair:
    """有限次 JSON 提取与修复：避免无限重试，超限抛出明确错误"""

    def __init__(self, max_attempts: int = 3):
        self.max_attempts = max(max_attempts, 1)

    @staticmethod
    def _strip_markdown(text: str) -> str:
        return re.sub(r"```(?:json)?\s*", "", text).strip()

    @staticmethod
    def _extract_json(text: str) -> str:
        """截取首个 { / [ 到最后一个 } / ] 之间的内容"""
        starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
        if not starts:
            return text
        s = min(starts)
        end = max(text.rfind("}"), text.rfind("]"))
        return text[s:end + 1] if end > s else text[s:]

    @staticmethod
    def _remove_trailing_commas(text: str) -> str:
        return re.sub(r",(\s*[}\]])", r"\1", text)

    @staticmethod
    def _balance_braces(text: str) -> str:
        """括号平衡：移除不匹配闭合符，补齐缺失闭合符"""
        out: list[str] = []
        stack: list[str] = []
        pairs = {")": "(", "]": "[", "}": "{"}
        closing = {"(": ")", "[": "]", "{": "}"}
        in_str, esc = False, False
        for ch in text:
            if in_str:
                out.append(ch)
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
                out.append(ch)
            elif ch in "([{":
                stack.append(ch)
                out.append(ch)
            elif ch in ")]}":
                if stack and stack[-1] == pairs[ch]:
                    stack.pop()
                    out.append(ch)
                # 不匹配的闭合符直接丢弃
            else:
                out.append(ch)
        while stack:
            out.append(closing[stack.pop()])
        return "".join(out)

    def parse(self, content: str):
        """有限次尝试解析；全部失败抛出带原因与建议的错误"""
        strategies = [
            content,
            self._strip_markdown(content),
            self._extract_json(content),
            self._remove_trailing_commas(self._extract_json(content)),
            self._balance_braces(self._remove_trailing_commas(self._extract_json(content))),
        ]
        last_err: Exception | None = None
        for cand in strategies[:self.max_attempts]:
            try:
                return json.loads(cand)
            except json.JSONDecodeError as e:
                last_err = e
        raise StructuredOutputError(
            f"JSON 修复尝试已达上限({min(self.max_attempts, len(strategies))}/{self.max_attempts})，"
            f"仍无法解析: {last_err}。请检查模型输出是否为合法 JSON；"
            f"可尝试要求模型输出纯 JSON 或使用 json_schema 严格模式。",
            status_code=502, code="json_repair_failed")


class StreamingJsonParser:
    """流式 JSON 增量解析：逐 chunk 尝试解析完整 JSON 值。

    边界规则：不完整的 JSON 片段不做任何 Schema 校验；
    仅流完全结束后由上层对完整内容执行最终的完整校验。
    """

    def __init__(self):
        self.buffer = ""
        self._preview = None

    def feed(self, chunk: str) -> None:
        self.buffer += chunk
        self._try_decode()

    def _try_decode(self) -> None:
        text = self.buffer
        starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
        if not starts:
            return
        try:
            decoded, _ = json.JSONDecoder().raw_decode(text[min(starts):])
            self._preview = decoded   # 仅记录预览，不校验
        except json.JSONDecodeError:
            pass   # 不完整/无效片段

    @property
    def complete(self) -> bool:
        return self._preview is not None

    @property
    def preview(self):
        return self._preview


class StructuredOutputHandler:
    """结构化输出处理：自动选择格式、构建内部规格、双层验证、增量解析与修复"""

    def __init__(self, resolver: PydanticModelResolver | None = None):
        self.resolver = resolver or PydanticModelResolver()

    def auto_select(self, cfg: ModelConfig, schema_provided: bool) -> "StructuredFormat":
        if schema_provided and cfg.supports_json_schema:
            return StructuredFormat.JSON_SCHEMA
        if cfg.supports_json_object:
            return StructuredFormat.JSON_OBJECT
        return StructuredFormat.NONE

    def build_spec(self, fmt, schema) -> StructuredOutputSpec | None:
        if fmt in (StructuredFormat.JSON_SCHEMA, StructuredFormat.JSON_OBJECT):
            return StructuredOutputSpec(format=fmt, json_schema=schema)
        return None

    # ---- 第一层：请求阶段 Schema 完整性验证 ----
    def validate_request_schema(self, schema: dict | None,
                                model_ref: str | None) -> dict | None:
        """请求阶段验证：json_schema 模式必须携带完整 JSON Schema。

        指定 pydantic_model 时由模型推导出完整 Schema；否则必须直接提供 schema。
        """
        resolved = schema
        if model_ref:
            model = self.resolver.resolve(model_ref)
            resolved = model.model_json_schema()
        if resolved is None:
            raise StructuredOutputError(
                "结构化输出(json_schema)必须在请求中携带完整 JSON Schema，"
                "或指定 pydantic_model 以推导完整 Schema",
                status_code=422, code="schema_required")
        try:
            jsonschema.Draft202012Validator.check_schema(resolved)
        except jsonschema.SchemaError as e:
            raise StructuredOutputError(
                f"请求中的 JSON Schema 不完整: {e.message}",
                status_code=422, code="invalid_schema")
        return resolved

    # ---- 解析（有限修复） ----
    def parse(self, content: str, max_repair_attempts: int = 3) -> dict:
        return JsonRepair(max_repair_attempts).parse(content)

    # ---- 第二层：应用层 Pydantic 严格本地校验 ----
    def validate_pydantic(self, instance, model_ref: str) -> dict:
        model = self.resolver.resolve(model_ref)
        try:
            validated = model.model_validate(instance)
        except ValidationError as e:
            raise StructuredOutputError(
                f"输出不符合应用层 Pydantic 模型({model_ref}): {e.errors()[:5]}",
                status_code=502, code="structured_output_error")
        return validated.model_dump()

    # ---- 组合：双层验证 ----
    def validate_dual(self, content: str, schema: dict | None,
                      model_ref: str | None = None,
                      max_repair_attempts: int = 3) -> tuple[dict | None, dict | None]:
        """解析(有限修复) + 供应商 Schema 校验(第一层输出保障) + Pydantic 校验(第二层)"""
        if not schema and not model_ref:
            return None, None
        instance = self.parse(content, max_repair_attempts)
        if schema:
            try:
                jsonschema.validate(instance=instance, schema=schema)
            except jsonschema.ValidationError as e:
                raise StructuredOutputError(
                    f"输出不符合供应商 JSON Schema: {e.message}",
                    status_code=502, code="structured_output_error")
        validated = self.validate_pydantic(instance, model_ref) if model_ref else None
        return instance, validated

    # ---- 兼容旧接口：单一 jsonschema 校验 ----
    def validate(self, content: str, schema: dict | None) -> dict | None:
        instance = self.parse(content)
        if schema:
            try:
                jsonschema.validate(instance=instance, schema=schema)
            except jsonschema.ValidationError as e:
                raise StructuredOutputError(
                    f"输出不符合 JSON Schema: {e.message}")
        return instance
