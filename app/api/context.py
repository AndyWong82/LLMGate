"""网关运行时上下文：挂载到 app.state.gateway，供路由共享"""
from dataclasses import dataclass, field

from ..call_control import CallController
from ..capabilities import CapabilityRegistry
from ..config import Settings
from ..executors import NormalExecutor
from ..model_config import ModelConfigManager
from ..prompt_manager import PromptManager
from ..prompts.manager import PromptBundleManager
from ..providers.registry import ProviderRegistry
from ..router.caller import RoutingCaller
from ..router.engine import RoutingEngine
from ..router.health import HealthTracker
from ..router.store import RoutingLogStore
from ..security import (ConcurrencyLimiter, SlidingWindowLimiter,
                        TokenBucketLimiter)
from ..structured_output import StructuredOutputHandler
from ..trace_logger import TraceLogger
from ..idempotency import IdempotencyStore
from ..audit import AuditLogger


@dataclass
class GatewayContext:
    models: ModelConfigManager
    registry: ProviderRegistry
    prompts: PromptManager
    traces: TraceLogger
    controller: CallController
    structured: StructuredOutputHandler
    settings: Settings = None
    # ---- 限流子系统（多维度） ----
    rate_limiter: SlidingWindowLimiter = None           # 旧版滑动窗口（向后兼容）
    request_limiter: TokenBucketLimiter = None           # 请求数限流（令牌桶）
    token_limiter: TokenBucketLimiter = None             # Token 限流（令牌桶）
    concurrency_limiter: ConcurrencyLimiter = None       # 并发数限制
    model_limiter: TokenBucketLimiter = None             # 按模型独立限流（令牌桶）
    # ---- 幂等性 ----
    idempotency_store: IdempotencyStore = None
    # ---- 安全审计 ----
    audit_logger: AuditLogger = None
    # ---- 统一输出/流式/结构化子系统 ----
    normal_executor: NormalExecutor = None
    # ---- 多模型适配与路由子系统 ----
    capabilities: CapabilityRegistry = None
    health: HealthTracker = None
    routing_engine: RoutingEngine = None
    routing_caller: RoutingCaller = None
    routing_store: RoutingLogStore = None
    # ---- Prompt Bundle 管理子系统 ----
    prompt_bundles: PromptBundleManager = None
