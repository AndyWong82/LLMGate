"""统一异常体系：10 阶段错误分类 + 策略矩阵 + 标准错误响应格式

错误阶段（ErrorStage）对应请求生命周期：
  1. AUTHENTICATION   — 认证阶段（API Key 无效、租户禁用）
  2. VALIDATION       — 请求校验阶段（参数非法、Schema 不匹配）
  3. PROMPT_BUILD     — Prompt 构建阶段（模板变量缺失、超出预算）
  4. ROUTING          — 路由阶段（无兼容模型可用）
  5. QUEUEING         — 排队阶段（并发已满、截止时间不足）
  6. CONNECTION       — 连接阶段（网络抖动、短暂 5xx）
  7. FIRST_TOKEN      — 首 Token 生成前（429 限流、超时、过载）
  8. STREAMING        — 流式输出阶段（连接中断、部分结果已返回）
  9. OUTPUT_VALIDATION— 输出校验阶段（JSON 格式错误、Schema 失败）
 10. CONTENT_SAFETY   — 内容安全阶段（触发安全策略拒答）

策略矩阵维度：
  - retryable：是否可重试
  - fallback_allowed：是否允许切换模型
  - max_retries：最大重试次数（阶段级别默认值）
  - http_status：对应 HTTP 状态码

错误响应统一格式（扩展 OpenAI 规范）：
  {
    "error": {
      "message": "错误描述",
      "type": "invalid_request_error",  # OpenAI 兼容
      "param": null,
      "code": "missing_variable",       # 稳定错误码
      "stage": "prompt_build",          # 错误阶段
      "trace_id": "abc123",             # 关联追踪 ID
      "suggestion": "请补充变量..."      # 建议操作
    }
  }
"""
import asyncio
import random
from enum import Enum

import httpx


# ============================================================
# 错误阶段
# ============================================================

class ErrorStage(str, Enum):
    """请求生命周期中的 10 个错误阶段"""
    AUTHENTICATION = "authentication"
    VALIDATION = "validation"
    PROMPT_BUILD = "prompt_build"
    ROUTING = "routing"
    QUEUEING = "queueing"
    CONNECTION = "connection"
    FIRST_TOKEN = "first_token"
    STREAMING = "streaming"
    OUTPUT_VALIDATION = "output_validation"
    CONTENT_SAFETY = "content_safety"
    UNKNOWN = "unknown"


# ============================================================
# 错误分类（与阶段对应，更粗粒度）
# ============================================================

class ErrorCategory(str, Enum):
    """错误分类：用于监控告警聚合"""
    AUTHENTICATION = "authentication_error"
    INVALID_REQUEST = "invalid_request"
    TEMPLATE_ERROR = "template_error"
    ROUTING_ERROR = "routing_error"
    RATE_LIMIT = "rate_limit"
    CONNECTION = "connection_error"
    TIMEOUT = "timeout"
    UPSTREAM_ERROR = "upstream_error"
    OUTPUT_ERROR = "output_error"
    CONTENT_SAFETY = "content_safety"
    INTERNAL = "internal_error"


# ============================================================
# 稳定错误码注册表
# ============================================================

class ErrorCode(str, Enum):
    """集中管理的稳定错误码（监控/告警/文档统一引用）"""
    # 认证
    INVALID_API_KEY = "invalid_api_key"
    TENANT_DISABLED = "tenant_disabled"
    # 校验
    INVALID_PARAMETER = "invalid_parameter"
    SCHEMA_MISMATCH = "schema_mismatch"
    MISSING_REQUIRED_FIELD = "missing_required_field"
    # Prompt 构建
    MISSING_TEMPLATE_VARIABLE = "missing_template_variable"
    CONTEXT_BUDGET_EXCEEDED = "context_budget_exceeded"
    TEMPLATE_NOT_FOUND = "template_not_found"
    BUNDLE_NOT_FOUND = "bundle_not_found"
    BUNDLE_DEPRECATED = "bundle_deprecated"
    # 路由
    NO_SUITABLE_MODEL = "no_suitable_model"
    MODEL_NOT_FOUND = "model_not_found"
    # 排队
    CONCURRENCY_LIMIT_EXCEEDED = "concurrency_limit_exceeded"
    REQUEST_DEADLINE_INSUFFICIENT = "request_deadline_insufficient"
    # 连接
    UPSTREAM_CONNECTION_FAILED = "upstream_connection_failed"
    UPSTREAM_UNAVAILABLE = "upstream_unavailable"
    # 首 Token 前
    UPSTREAM_RATE_LIMITED = "upstream_rate_limited"
    REQUEST_TIMEOUT = "request_timeout"
    UPSTREAM_OVERLOADED = "upstream_overloaded"
    # 流式
    STREAM_INTERRUPTED = "stream_interrupted"
    # 输出校验
    INVALID_JSON_FORMAT = "invalid_json_format"
    SCHEMA_VALIDATION_FAILED = "schema_validation_failed"
    REPAIR_ATTEMPTS_EXHAUSTED = "repair_attempts_exhausted"
    UPSTREAM_PROTOCOL_ERROR = "upstream_protocol_error"
    EMPTY_RESPONSE_CONTENT = "empty_response_content"
    # 内容安全
    CONTENT_VIOLATION = "content_violation"
    # 系统
    INTERNAL_ERROR = "internal_error"
    ALL_CANDIDATES_FAILED = "all_candidates_failed"
    IDEMPOTENCY_CONFLICT = "idempotency_conflict"


# ============================================================
# 建议操作指引（错误响应中返回给调用方）
# ============================================================

_SUGGESTIONS: dict[ErrorCode, str] = {
    ErrorCode.INVALID_API_KEY: "请检查 API Key 是否正确，或在管理控制台生成新的密钥",
    ErrorCode.TENANT_DISABLED: "当前租户已被禁用，请联系管理员激活账户",
    ErrorCode.INVALID_PARAMETER: "请检查请求参数，参考 API 文档修正后重试",
    ErrorCode.SCHEMA_MISMATCH: "请检查 structured_output 的 schema 定义是否与请求兼容",
    ErrorCode.MISSING_REQUIRED_FIELD: "请补充必填字段后重试",
    ErrorCode.MISSING_TEMPLATE_VARIABLE: "请补充模板所需的变量参数后重试",
    ErrorCode.CONTEXT_BUDGET_EXCEEDED: "上下文长度超出预算，请减少消息数量或缩短输入内容",
    ErrorCode.TEMPLATE_NOT_FOUND: "请确认模板名称是否正确",
    ErrorCode.BUNDLE_NOT_FOUND: "请确认 Prompt Bundle 名称是否正确",
    ErrorCode.BUNDLE_DEPRECATED: "该版本已废弃，请使用最新版本或联系管理员",
    ErrorCode.NO_SUITABLE_MODEL: "当前无满足能力要求的模型，请降低能力要求或稍后重试",
    ErrorCode.MODEL_NOT_FOUND: "请确认模型名称是否正确，或调用 /v1/models 查看可用模型列表",
    ErrorCode.CONCURRENCY_LIMIT_EXCEEDED: "系统并发已满，请稍后重试或申请更高配额",
    ErrorCode.REQUEST_DEADLINE_INSUFFICIENT: "请求截止时间不足，建议调大超时配置",
    ErrorCode.UPSTREAM_CONNECTION_FAILED: "连接上游服务失败，请稍后重试",
    ErrorCode.UPSTREAM_UNAVAILABLE: "上游服务暂不可用，建议使用备用模型或稍后重试",
    ErrorCode.UPSTREAM_RATE_LIMITED: "触发上游限流，请降低请求频率后重试",
    ErrorCode.REQUEST_TIMEOUT: "请求超时，请检查网络或调大超时配置",
    ErrorCode.UPSTREAM_OVERLOADED: "上游服务过载，请稍后重试或切换备用模型",
    ErrorCode.STREAM_INTERRUPTED: "流式响应中断，可基于已接收内容继续请求或重新发起",
    ErrorCode.INVALID_JSON_FORMAT: "输出 JSON 格式不合法，可启用自动修复或调整提示词",
    ErrorCode.SCHEMA_VALIDATION_FAILED: "输出不符合指定 Schema，请检查 Schema 定义或优化提示词",
    ErrorCode.REPAIR_ATTEMPTS_EXHAUSTED: "自动修复尝试已用尽，请优化提示词或放宽 Schema 约束",
    ErrorCode.UPSTREAM_PROTOCOL_ERROR: "上游返回协议格式异常（缺少 choices / message 等必要字段），建议切换备用模型或联系上游",
    ErrorCode.EMPTY_RESPONSE_CONTENT: "上游返回内容为空（无文本也无工具调用），可重试或切换备用模型",
    ErrorCode.CONTENT_VIOLATION: "请求内容违反安全策略，请调整输入内容后重试",
    ErrorCode.INTERNAL_ERROR: "内部错误，请稍后重试，如持续发生请联系技术支持",
    ErrorCode.ALL_CANDIDATES_FAILED: "所有候选模型均调用失败，请稍后重试",
    ErrorCode.IDEMPOTENCY_CONFLICT: "幂等键与请求参数不匹配，请使用不同的 Idempotency-Key",
}


def get_suggestion(code: str | ErrorCode) -> str:
    """获取错误对应的建议操作"""
    if isinstance(code, ErrorCode):
        return _SUGGESTIONS.get(code, "")
    return _SUGGESTIONS.get(ErrorCode(code), "") if code in {e.value for e in ErrorCode} else ""


# ============================================================
# 策略矩阵（阶段 -> 默认重试/fallback/最大重试次数/HTTP 状态码）
# ============================================================

class StagePolicy:
    """某阶段的默认处理策略"""
    __slots__ = ("stage", "category", "retryable", "fallback_allowed",
                 "max_retries", "http_status", "base_interval", "max_interval")

    def __init__(self, stage: ErrorStage, category: ErrorCategory,
                 retryable: bool, fallback_allowed: bool,
                 max_retries: int, http_status: int,
                 base_interval: float = 1.0, max_interval: float = 5.0):
        self.stage = stage
        self.category = category
        self.retryable = retryable
        self.fallback_allowed = fallback_allowed
        self.max_retries = max_retries            # 阶段级最大重试次数
        self.http_status = http_status            # 最终对外 HTTP 状态码
        self.base_interval = base_interval        # 初始重试间隔（秒
        self.max_interval = max_interval          # 最大重试间隔（秒）

    def to_dict(self) -> dict:
        return {
            "stage": self.stage.value,
            "category": self.category.value,
            "retryable": self.retryable,
            "fallback_allowed": self.fallback_allowed,
            "max_retries": self.max_retries,
            "http_status": self.http_status,
        }


# 10 阶段策略矩阵（严格对照规范）
_STAGE_POLICIES: dict[ErrorStage, StagePolicy] = {
    # 1. 认证阶段：立即终止，不重试
    ErrorStage.AUTHENTICATION: StagePolicy(
        ErrorStage.AUTHENTICATION, ErrorCategory.AUTHENTICATION,
        retryable=False, fallback_allowed=False,
        max_retries=0, http_status=401),
    # 2. 请求校验阶段：立即终止，不重试
    ErrorStage.VALIDATION: StagePolicy(
        ErrorStage.VALIDATION, ErrorCategory.INVALID_REQUEST,
        retryable=False, fallback_allowed=False,
        max_retries=0, http_status=400),
    # 3. Prompt 构建阶段：需修正参数，不重试
    ErrorStage.PROMPT_BUILD: StagePolicy(
        ErrorStage.PROMPT_BUILD, ErrorCategory.TEMPLATE_ERROR,
        retryable=False, fallback_allowed=False,
        max_retries=0, http_status=400),
    # 4. 路由阶段：无可用模型，503
    ErrorStage.ROUTING: StagePolicy(
        ErrorStage.ROUTING, ErrorCategory.ROUTING_ERROR,
        retryable=False, fallback_allowed=False,
        max_retries=0, http_status=503),
    # 5. 排队阶段：429 / 504
    ErrorStage.QUEUEING: StagePolicy(
        ErrorStage.QUEUEING, ErrorCategory.RATE_LIMIT,
        retryable=True, fallback_allowed=True,
        max_retries=2, http_status=429),
    # 6. 连接阶段：指数退避重试 3 次
    ErrorStage.CONNECTION: StagePolicy(
        ErrorStage.CONNECTION, ErrorCategory.CONNECTION,
        retryable=True, fallback_allowed=True,
        max_retries=3, http_status=502,
        base_interval=1.0, max_interval=5.0),
    # 7. 首 Token 前：有限重试 + fallback
    ErrorStage.FIRST_TOKEN: StagePolicy(
        ErrorStage.FIRST_TOKEN, ErrorCategory.UPSTREAM_ERROR,
        retryable=True, fallback_allowed=True,
        max_retries=2, http_status=502,
        base_interval=1.0, max_interval=5.0),
    # 8. 流式输出阶段：不重试，不重新生成
    ErrorStage.STREAMING: StagePolicy(
        ErrorStage.STREAMING, ErrorCategory.UPSTREAM_ERROR,
        retryable=False, fallback_allowed=False,
        max_retries=0, http_status=502),
    # 9. 输出校验阶段：修复 1 次
    ErrorStage.OUTPUT_VALIDATION: StagePolicy(
        ErrorStage.OUTPUT_VALIDATION, ErrorCategory.OUTPUT_ERROR,
        retryable=True, fallback_allowed=False,
        max_retries=1, http_status=502),
    # 10. 内容安全：严格禁止绕过
    ErrorStage.CONTENT_SAFETY: StagePolicy(
        ErrorStage.CONTENT_SAFETY, ErrorCategory.CONTENT_SAFETY,
        retryable=False, fallback_allowed=False,
        max_retries=0, http_status=403),
    # 兜底：未知错误
    ErrorStage.UNKNOWN: StagePolicy(
        ErrorStage.UNKNOWN, ErrorCategory.INTERNAL,
        retryable=False, fallback_allowed=True,
        max_retries=0, http_status=500),
}


def get_stage_policy(stage: ErrorStage) -> StagePolicy:
    """获取指定阶段的默认策略"""
    return _STAGE_POLICIES.get(stage, _STAGE_POLICIES[ErrorStage.UNKNOWN])


# ============================================================
# 异常类层次
# ============================================================

class GatewayError(Exception):
    """网关统一异常基类

    所有内部异常均继承此类，携带：
    - 稳定错误码（ErrorCode）
    - 错误阶段（ErrorStage）
    - HTTP 状态码
    - 追踪 ID（trace_id）
    - 建议操作（suggestion）
    - 重试/fallback 策略标记
    """

    def __init__(self, message: str,
                 status_code: int = 500,
                 code: str | ErrorCode = ErrorCode.INTERNAL_ERROR,
                 stage: ErrorStage = ErrorStage.UNKNOWN,
                 retryable: bool = False,
                 fallback_allowed: bool = False,
                 trace_id: str | None = None,
                 suggestion: str | None = None,
                 detail: dict | None = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code.value if isinstance(code, ErrorCode) else code
        self.stage = stage
        self.retryable = retryable
        self.fallback_allowed = fallback_allowed
        self.trace_id = trace_id
        self.suggestion = suggestion or get_suggestion(code)
        self.detail = detail or {}                 # 附加细节（如违规变量名、超时时间等）

    def with_trace(self, trace_id: str) -> "GatewayError":
        """设置 trace_id 并返回自身（链式调用）"""
        self.trace_id = trace_id
        return self

    def __str__(self):
        return f"[{self.code}] {self.message}"


class ProviderError(GatewayError):
    """上游模型服务提供商返回的异常

    自动根据 HTTP 状态码推导阶段与策略：
    - 401/403 -> 认证阶段
    - 400/422 -> 校验阶段
    - 429 -> 首 Token 前（限流）
    - 408/504 -> 首 Token 前（超时）
    - 5xx -> 连接/首 Token 前（根据调用阶段由外部标记）
    """

    def __init__(self, message: str, status_code: int = 500,
                 code: str | ErrorCode = ErrorCode.UPSTREAM_UNAVAILABLE,
                 stage: ErrorStage | None = None,
                 retry_after: float | None = None,
                 provider_request_id: str | None = None,
                 retryable: bool | None = None,
                 fallback_allowed: bool | None = None,
                 detail: dict | None = None):
        # 自动推导阶段
        if stage is None:
            if status_code in (401, 403):
                stage = ErrorStage.AUTHENTICATION
            elif status_code in (400, 422):
                stage = ErrorStage.VALIDATION
            elif status_code == 429:
                stage = ErrorStage.FIRST_TOKEN
                code = ErrorCode.UPSTREAM_RATE_LIMITED
            elif status_code in (408, 504):
                stage = ErrorStage.FIRST_TOKEN
                code = ErrorCode.REQUEST_TIMEOUT
            elif status_code >= 500:
                stage = ErrorStage.CONNECTION
            else:
                stage = ErrorStage.UNKNOWN
        policy = get_stage_policy(stage)
        super().__init__(
            message, status_code=status_code, code=code, stage=stage,
            # 显式覆盖优先，否则沿用阶段策略默认值
            retryable=policy.retryable if retryable is None else retryable,
            fallback_allowed=(
                policy.fallback_allowed if fallback_allowed is None
                else fallback_allowed),
            detail=detail or {})
        self.retry_after = retry_after         # 上游 Retry-After 秒数
        self.provider_request_id = provider_request_id


class AllCandidatesFailed(GatewayError):
    """主模型与所有备用模型均调用失败

    若 last_error 是不可 fallback 的 GatewayError（如内容安全、参数错误），
    则保留原错误的 status_code / code / stage / suggestion，保证语义不被淹没。
    """

    def __init__(self, errors: list[str], decision=None,
                 last_error: GatewayError | None = None):
        if last_error is not None and not last_error.fallback_allowed:
            # 不可绕过错误：保留原错误码、状态码、阶段、建议
            super().__init__(
                f"{last_error.message}（{'; '.join(errors[:2])}）",
                status_code=last_error.status_code,
                code=last_error.code,
                stage=last_error.stage,
                retryable=False,
                fallback_allowed=False,
                trace_id=last_error.trace_id,
                suggestion=last_error.suggestion,
                detail={**last_error.detail, "errors": errors})
            self.last_error = last_error
        else:
            super().__init__(
                f"所有模型调用均失败: {'; '.join(errors)}",
                status_code=502,
                code=ErrorCode.ALL_CANDIDATES_FAILED,
                stage=ErrorStage.FIRST_TOKEN,
                retryable=True,
                fallback_allowed=False,
                detail={"errors": errors},
            )
            self.last_error = last_error
        self.decision = decision


class TemplateError(GatewayError):
    """Prompt 模板相关错误"""

    def __init__(self, message: str, status_code: int = 400,
                 code: str | ErrorCode = ErrorCode.MISSING_TEMPLATE_VARIABLE):
        super().__init__(message, status_code=status_code, code=code,
                         stage=ErrorStage.PROMPT_BUILD,
                         retryable=False, fallback_allowed=False)


class StructuredOutputError(GatewayError):
    """结构化输出解析/校验失败"""

    def __init__(self, message: str, status_code: int = 502,
                 code: str | ErrorCode = ErrorCode.SCHEMA_VALIDATION_FAILED):
        super().__init__(message, status_code=status_code, code=code,
                         stage=ErrorStage.OUTPUT_VALIDATION,
                         retryable=True, fallback_allowed=False)


class ContentSafetyError(GatewayError):
    """内容安全策略触发"""

    def __init__(self, message: str = "请求内容违反安全策略"):
        super().__init__(message, status_code=403,
                         code=ErrorCode.CONTENT_VIOLATION,
                         stage=ErrorStage.CONTENT_SAFETY,
                         retryable=False, fallback_allowed=False)


class ConcurrencyLimitError(GatewayError):
    """并发限制超限"""

    def __init__(self, message: str = "系统并发已满，请稍后重试"):
        super().__init__(message, status_code=429,
                         code=ErrorCode.CONCURRENCY_LIMIT_EXCEEDED,
                         stage=ErrorStage.QUEUEING,
                         retryable=True, fallback_allowed=True)


# ============================================================
# OpenAI 规范错误响应（扩展字段）
# ============================================================

_OPENAI_ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "invalid_request_error",
    408: "timeout_error",
    409: "conflict_error",
    422: "invalid_request_error",
    429: "rate_limit_error",
    500: "server_error",
    502: "server_error",
    503: "service_unavailable",
    504: "timeout_error",
}


def to_openai_error(status_code: int, message: str,
                    code: str | None = None,
                    stage: str | None = None,
                    trace_id: str | None = None,
                    suggestion: str | None = None,
                    param: str | None = None) -> dict:
    """将内部错误转换为 OpenAI 规范 + 扩展字段的错误响应体

    基础字段（OpenAI 兼容）：message / type / param / code
    扩展字段（网关增强）：stage / trace_id / suggestion
    """
    error_obj = {
        "message": message,
        "type": _OPENAI_ERROR_TYPES.get(status_code, "api_error"),
        "param": param,
        "code": code,
    }
    # 扩展字段（不破坏 OpenAI 兼容性，客户端可选择性读取）
    if stage:
        error_obj["stage"] = stage
    if trace_id:
        error_obj["trace_id"] = trace_id
    if suggestion:
        error_obj["suggestion"] = suggestion
    return {"error": error_obj}


def error_from_gateway(err: GatewayError) -> dict:
    """从 GatewayError 构造标准错误响应"""
    return to_openai_error(
        status_code=err.status_code,
        message=err.message,
        code=err.code,
        stage=err.stage.value if isinstance(err.stage, ErrorStage) else err.stage,
        trace_id=err.trace_id,
        suggestion=err.suggestion,
    )


# ============================================================
# 错误分类：将任意异常映射为阶段 + 策略
# ============================================================

def classify_error(exc: Exception,
                   stage_hint: ErrorStage = ErrorStage.CONNECTION) -> StagePolicy:
    """将异常归类到阶段策略，用于决定重试 / fallback 行为

    stage_hint：调用上下文提供的阶段提示（连接/首 Token 前/流式中），
    用于 5xx 等需要结合阶段判断策略的情况。
    """
    if isinstance(exc, GatewayError):
        policy = get_stage_policy(exc.stage)
        # ProviderError 带具体 HTTP 状态码（429/408/504/500），优先使用实际码
        if isinstance(exc, ProviderError):
            # 返回一个浅拷贝，避免修改全局单例
            return StagePolicy(
                policy.stage, policy.category,
                policy.retryable, policy.fallback_allowed,
                policy.max_retries, exc.status_code,
                policy.base_interval, policy.max_interval)
        return policy
    if isinstance(exc, asyncio.TimeoutError):
        # 超时独立分类与策略（首 Token 前阶段，分类 TIMEOUT）
        return StagePolicy(
            ErrorStage.FIRST_TOKEN, ErrorCategory.TIMEOUT,
            retryable=True, fallback_allowed=True,
            max_retries=2, http_status=504,
            base_interval=1.0, max_interval=5.0)
    if isinstance(exc, httpx.ConnectError):
        return get_stage_policy(ErrorStage.CONNECTION)
    if isinstance(exc, httpx.TimeoutException):
        return StagePolicy(
            ErrorStage.FIRST_TOKEN, ErrorCategory.TIMEOUT,
            retryable=True, fallback_allowed=True,
            max_retries=2, http_status=504,
            base_interval=1.0, max_interval=5.0)
    if isinstance(exc, httpx.HTTPError):
        return get_stage_policy(stage_hint)
    # 未知异常归类为内部错误
    return get_stage_policy(ErrorStage.UNKNOWN)


# ============================================================
# 退避计算：指数退避 + 抖动 + 最大间隔限制
# ============================================================

def calc_backoff(attempt: int, base_interval: float = 1.0,
                 max_interval: float = 5.0,
                 jitter: bool = True) -> float:
    """计算第 attempt 次重试的等待时间

    - 指数退避：base_interval * (backoff_factor ** attempt)
    - 最大间隔不超过 max_interval（规范要求）
    - jitter=True 时增加 0~50% 随机抖动，避免重试风暴

    attempt 从 1 开始（第 1 次重试）
    """
    interval = base_interval * (2 ** attempt)
    if jitter:
        interval *= (1.0 + random.random() * 0.5)  # 先加抖动 1.0~1.5 倍
    interval = min(interval, max_interval)        # 再保证不超过最大间隔（规范要求）
    return interval
