"""调用控制策略：可配置重试 + 备用模型 fallback。

设计说明：Provider 层不做任何重试（SDK 隐式重试已显式关闭），
所有重试与切换策略集中在 CallController 中统一执行。

重试系统升级（基于 ErrorStage 10 阶段 + StagePolicy）：
- classify_error(exc, stage_hint) 自动推导阶段策略
- 阶段策略决定是否重试、是否 fallback、最大重试次数
- 指数退避 + 抖动 + 最大间隔 5s（calc_backoff）
- 配置优先级：请求级 > 模型级 > 全局默认
"""
import asyncio

from pydantic import BaseModel

from .enums import CallStatus
from .errors import (
    AllCandidatesFailed,
    ErrorCode,
    ErrorStage,
    ProviderError,
    StagePolicy,
    calc_backoff,
    classify_error,
)
from .model_config import ModelConfig, ModelConfigManager
from .providers.base import ProviderRequest
from .providers.registry import ProviderRegistry
from .schemas import RetryConfig, UsageInfo

# 指数退避最大间隔（严格遵循规范：5 秒）
_MAX_BACKOFF_INTERVAL = 5.0


class CallControlResult(BaseModel):
    """调用控制层输出（含重试次数、最终状态、各步错误）"""
    content: str
    model_used: str
    usage: UsageInfo
    latency_ms: float = 0.0
    retries: int = 0
    status: CallStatus = CallStatus.SUCCESS
    errors: list[str] = []
    finish_reason: str = ""
    raw: dict = {}
    # ---- 增强字段 ----
    attempts: int = 0                       # 实际总尝试次数
    fallbacks: int = 0                      # 实际 fallback 次数
    error_code: str | None = None           # 最终错误码（成功时为 None）
    error_stage: str | None = None          # 最终错误阶段（成功时为 None）
    provider_request_id: str | None = None  # 上游请求 ID（用于追踪）


class CallController:
    """执行 重试 + fallback 的模型调用控制"""

    def __init__(self, registry: ProviderRegistry,
                 model_manager: ModelConfigManager,
                 default_retry: RetryConfig | None = None):
        self.registry = registry
        self.models = model_manager
        self.default_retry = default_retry or RetryConfig()

    def _resolve_retry_config(self, cfg: ModelConfig,
                              req_cfg: RetryConfig | None) -> RetryConfig:
        """按优先级返回生效的重试配置：请求级 > 模型级 > 全局默认"""
        if req_cfg is not None:
            return req_cfg
        if cfg.retry_config is not None:
            return cfg.retry_config
        return self.default_retry

    async def call(self, cfg: ModelConfig, req: ProviderRequest,
                   retry_cfg: RetryConfig | None = None,
                   stage_hint: ErrorStage = ErrorStage.CONNECTION) -> CallControlResult:
        """按 [主模型] -> [fallback_models 列表] 依次尝试，每个模型内执行可配置重试。

        Args:
            cfg: 主模型配置
            req: 归一化请求
            retry_cfg: 请求级重试配置（优先级最高）
            stage_hint: 当前调用阶段提示（CONNECTION / FIRST_TOKEN / STREAMING），
                        用于 classify_error 对 5xx 等状态码的策略判定。
        """
        # 构造候选模型列表
        candidates: list[ModelConfig] = [cfg]
        for fb in cfg.fallback_models:
            try:
                candidates.append(self.models.get(fb))
            except KeyError:
                pass  # 备用模型不存在则跳过

        errors: list[str] = []
        total_retries = 0
        total_attempts = 0
        total_fallbacks = 0
        last_error_code: str | None = None
        last_error_stage: str | None = None
        last_error_obj: GatewayError | None = None

        for idx, cand in enumerate(candidates):
            # 每个候选模型独立解析其重试配置
            # 优先级：请求级 > 模型级 > 全局默认
            cand_retry_cfg = self._resolve_retry_config(cand, retry_cfg)

            provider = self.registry.create(cand)

            # 上一个候选失败后，fallback 计数 +1
            if idx > 0:
                total_fallbacks += 1

            attempt = 0
            while True:
                total_attempts += 1
                if attempt > 0:
                    total_retries += 1

                req_c = req.model_copy(update={"model_name": cand.model_name})
                try:
                    result = await asyncio.wait_for(
                        provider.chat(req_c), timeout=cand_retry_cfg.timeout)
                    status = CallStatus.FALLBACK if idx > 0 else CallStatus.SUCCESS
                    return CallControlResult(
                        content=result.content,
                        model_used=result.model_used,
                        usage=result.usage,
                        latency_ms=result.latency_ms,
                        retries=total_retries,
                        status=status,
                        errors=errors,
                        finish_reason=result.finish_reason,
                        raw=result.raw,
                        attempts=total_attempts,
                        fallbacks=total_fallbacks,
                        error_code=None,
                        error_stage=None,
                        provider_request_id=result.provider_request_id,
                    )
                except asyncio.TimeoutError as e:
                    policy = classify_error(e, stage_hint=stage_hint)
                    errors.append(f"模型 {cand.name} 第 {attempt + 1} 次尝试超时")
                    last_error_code = "request_timeout"
                    last_error_stage = policy.stage.value
                    last_error_obj = GatewayError(
                        str(e), status_code=504, code=ErrorCode.REQUEST_TIMEOUT,
                        stage=ErrorStage.FIRST_TOKEN, retryable=True,
                        fallback_allowed=True)
                    retry_after = None
                except ProviderError as e:
                    policy = classify_error(e, stage_hint=stage_hint)
                    errors.append(f"模型 {cand.name}: {e.message}")
                    last_error_code = e.code
                    last_error_stage = (
                        policy.stage.value if isinstance(policy.stage, ErrorStage)
                        else str(policy.stage)
                    )
                    last_error_obj = e
                    retry_after = e.retry_after
                except GatewayError as e:
                    policy = classify_error(e, stage_hint=stage_hint)
                    errors.append(f"模型 {cand.name}: {e.message}")
                    last_error_code = e.code
                    last_error_stage = (
                        policy.stage.value if isinstance(policy.stage, ErrorStage)
                        else str(policy.stage)
                    )
                    last_error_obj = e
                    retry_after = None
                except Exception as e:
                    policy = classify_error(e, stage_hint=stage_hint)
                    errors.append(f"模型 {cand.name}: {e}")
                    last_error_code = "internal_error"
                    last_error_stage = (
                        policy.stage.value if isinstance(policy.stage, ErrorStage)
                        else str(policy.stage)
                    )
                    last_error_obj = GatewayError(
                        str(e), status_code=500, code=ErrorCode.INTERNAL_ERROR,
                        stage=ErrorStage.UNKNOWN, retryable=False,
                        fallback_allowed=True)
                    retry_after = None

                # ---- 基于阶段策略决策 ----
                max_retries = self._effective_max_retries(policy, cand_retry_cfg)

                # 不可重试错误：立即切换候选或抛错
                if not policy.retryable:
                    break

                # 已达最大重试次数：切换候选或抛错
                if attempt >= max_retries:
                    break

                # 计算退避间隔（retry_after 优先，否则指数退避+抖动）
                wait = self._calc_wait_interval(
                    policy, attempt + 1,
                    cand_retry_cfg.retry_interval,
                    retry_after=retry_after,
                )
                await asyncio.sleep(wait)
                attempt += 1

            # ---- 当前候选耗尽 ----
            # 不可 fallback：立即失败，不再尝试后续候选
            if not policy.fallback_allowed:
                break

        # 所有候选均失败（或遇到不可 fallback 错误）
        raise AllCandidatesFailed(
            errors,
            decision=AllCandidatesFailed.__class__.__name__,
            last_error=last_error_obj,
        )

    # ------------------------------------------------------------------
    # 内部辅助方法
    # ------------------------------------------------------------------

    @staticmethod
    def _effective_max_retries(policy: StagePolicy,
                               retry_cfg: RetryConfig) -> int:
        """计算生效的最大重试次数：阶段策略优先，其次 RetryConfig。"""
        return policy.max_retries if policy.max_retries is not None \
            else retry_cfg.max_retries

    @staticmethod
    def _calc_wait_interval(policy: StagePolicy, attempt: int,
                            base_interval: float,
                            retry_after: float | None = None) -> float:
        """计算本次重试的等待间隔（秒）。

        - ProviderError 带 retry_after 时优先使用（不小于 0.5s，上限 5s）
        - 否则使用 calc_backoff：指数退避 + 抖动 + 最大 5s
        """
        if retry_after is not None and retry_after > 0:
            return max(0.5, min(retry_after, _MAX_BACKOFF_INTERVAL))
        base = base_interval if base_interval and base_interval > 0 else 1.0
        return calc_backoff(
            attempt,
            base_interval=base,
            max_interval=_MAX_BACKOFF_INTERVAL,
            jitter=True,
        )
