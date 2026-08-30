"""路由调用器：基于路由决策执行同步 / 流式调用。

首 Token 边界控制（严格）：
- 仅允许在首 Token 发送前执行模型切换与 Fallback
- 一旦首 Token 已发送，发生错误时立即终止当前流，禁止不同模型响应结果的拼接

错误分类：使用 errors.classify_error 为不同错误类型提供明确处理策略
（连接/超时/限流/5xx 可重试可 fallback；4xx/鉴权 不重试不 fallback）。
"""
import asyncio
import time
from typing import AsyncIterator, Callable

from ..call_control import CallControlResult
from ..enums import CallStatus
from ..errors import (AllCandidatesFailed, GatewayError, classify_error)
from ..model_config import ModelConfig
from ..providers.base import ProviderRequest, ProviderResult, StreamEvent
from ..providers.registry import ProviderRegistry
from ..schemas import RetryConfig
from .engine import RoutingEngine
from .health import HealthTracker
from .models import RoutingDecision, RoutingRequest


class NoSuitableModel(GatewayError):
    """没有任何候选模型满足能力要求"""
    def __init__(self, decision: RoutingDecision):
        super().__init__(f"无满足路由条件的模型: {decision.summary}",
                         status_code=400, code="no_suitable_model")
        self.decision = decision


class StreamTerminatedError(GatewayError):
    """流式调用在首 Token 后发生错误：终止当前流，禁止拼接不同模型结果"""
    def __init__(self, message: str, status_code: int = 500):
        super().__init__(message, status_code=status_code, code="stream_terminated")


def _attach_decision(exc: Exception, decision: RoutingDecision) -> Exception:
    exc.decision = decision
    return exc


class RoutingCaller:
    """路由执行器：规划(纯计算) -> 同步/流式执行（含边界控制与健康上报）"""

    def __init__(self, engine: RoutingEngine, registry: ProviderRegistry,
                 health: HealthTracker, default_retry: RetryConfig | None = None):
        self.engine = engine
        self.registry = registry
        self.health = health
        self.default_retry = default_retry or RetryConfig()

    def plan(self, req: RoutingRequest) -> RoutingDecision:
        """路由规划：纯计算，不发起任何调用"""
        return self.engine.evaluate(req)

    def _cfg(self, name: str) -> ModelConfig:
        return self.engine.models.get(name)

    @staticmethod
    def _top_n(decision: RoutingDecision) -> int:
        return int(decision.request.get("top_n") or 10)

    # ---- 同步调用 ----
    async def execute_sync(self, decision: RoutingDecision,
                           build_provider_req: Callable[[ModelConfig], ProviderRequest],
                           retry_cfg: RetryConfig | None = None,
                           ) -> tuple[CallControlResult, RoutingDecision]:
        retry_cfg = retry_cfg or self.default_retry
        ordered = [c.model for c in decision.candidates if not c.excluded][:self._top_n(decision)]
        if not ordered:
            raise NoSuitableModel(decision)

        errors: list[str] = []
        total_retries = 0
        start = time.perf_counter()
        for idx, name in enumerate(ordered):
            cfg = self._cfg(name)
            provider = self.registry.create(cfg)
            for attempt in range(retry_cfg.max_retries + 1):
                if attempt:
                    total_retries += 1
                req_c = build_provider_req(cfg)
                t0 = time.perf_counter()
                try:
                    result: ProviderResult = await asyncio.wait_for(
                        provider.chat(req_c), timeout=retry_cfg.timeout)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    lat = (time.perf_counter() - t0) * 1000
                    self.health.record(name, False, lat)
                    policy = classify_error(e, getattr(e, "status_code", None))
                    errors.append(f"{name}: [{policy.category.value}] {e}")
                    decision.summary += f"；{name} 失败({policy.category.value})"
                    if not policy.fallback_allowed:
                        decision.outcome = "failed"
                        raise _attach_decision(AllCandidatesFailed(errors), decision)
                    if policy.retryable and attempt < retry_cfg.max_retries:
                        await asyncio.sleep(
                            retry_cfg.retry_interval * (retry_cfg.backoff_factor ** attempt))
                        continue
                    break  # 重试耗尽或不可重试 -> 切换下一个候选
                else:
                    lat = (time.perf_counter() - t0) * 1000
                    self.health.record(name, True, lat)
                    decision.chosen = name
                    decision.model_used = result.model_used
                    decision.outcome = "success"
                    decision.latency_ms = lat
                    return CallControlResult(
                        content=result.content, model_used=result.model_used,
                        usage=result.usage, latency_ms=lat,
                        retries=total_retries,
                        status=CallStatus.FALLBACK if idx > 0 else CallStatus.SUCCESS,
                        errors=errors,
                        finish_reason=result.finish_reason, raw=result.raw,
                        provider_request_id=result.provider_request_id,
                    ), decision

        decision.outcome = "failed"
        decision.latency_ms = (time.perf_counter() - start) * 1000
        raise _attach_decision(AllCandidatesFailed(errors), decision)

    # ---- 流式调用（首 Token 边界控制） ----
    async def stream(self, decision: RoutingDecision,
                     build_provider_req: Callable[[ModelConfig], ProviderRequest],
                     retry_cfg: RetryConfig | None = None,
                     ) -> AsyncIterator[StreamEvent]:
        retry_cfg = retry_cfg or self.default_retry
        ordered = [c.model for c in decision.candidates if not c.excluded][:self._top_n(decision)]
        if not ordered:
            raise NoSuitableModel(decision)

        errors: list[str] = []
        start = time.perf_counter()
        for name in ordered:
            cfg = self._cfg(name)
            provider = self.registry.create(cfg)
            for attempt in range(retry_cfg.max_retries + 1):
                req_c = build_provider_req(cfg)
                try:
                    stream = provider.stream(req_c)
                    # 首 Token 前：该 __anext__ 触发上游请求；失败即允许切换候选
                    first = await stream.__anext__()
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    self.health.record(name, False, 0.0)
                    policy = classify_error(e, getattr(e, "status_code", None))
                    errors.append(f"{name}: [{policy.category.value}] {e}")
                    decision.summary += f"；{name} 首Token前失败({policy.category.value})"
                    if not policy.fallback_allowed:
                        decision.outcome = "failed"
                        raise _attach_decision(AllCandidatesFailed(errors), decision)
                    if policy.retryable and attempt < retry_cfg.max_retries:
                        await asyncio.sleep(
                            retry_cfg.retry_interval * (retry_cfg.backoff_factor ** attempt))
                        continue
                    break  # 下一个候选
                else:
                    # 首 Token 已到达 -> 提交该模型，此后禁止切换与拼接
                    self.health.record(name, True, 0.0)
                    decision.chosen = name
                    decision.model_used = cfg.model_name
                    decision.outcome = "success"
                    yield first
                    try:
                        async for evt in stream:
                            yield evt
                    except asyncio.CancelledError:
                        raise
                    except Exception as e:
                        # 首 Token 后错误：立即终止当前流（不 fallback、不拼接）
                        policy = classify_error(e, getattr(e, "status_code", None))
                        decision.outcome = "failed"
                        decision.latency_ms = (time.perf_counter() - start) * 1000
                        raise StreamTerminatedError(
                            f"流式调用在首 Token 后失败({policy.category.value}): {e}",
                            status_code=getattr(e, "status_code", 500))
                    return

        decision.outcome = "failed"
        decision.latency_ms = (time.perf_counter() - start) * 1000
        raise _attach_decision(AllCandidatesFailed(errors), decision)
