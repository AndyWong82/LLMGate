"""智能模型路由引擎：基于能力声明（而非模型名称/参数量）的路由决策。

决策因素与权重：
- 能力匹配度（首要，硬门槛：必需能力不满足则排除）
- 模型优先级（可配置：请求级 model_priority 或模型配置 priority）
- 调用成本（输入+输出单价）
- 模型健康状态（成功率 + 平均延迟）

明确禁止仅基于模型参数量或简单性能指标做路由决策。
"""
import time
import uuid

from ..capabilities import (Capability, CapabilityRegistry, CapabilitySpec,
                            CapabilitySupport)
from ..model_config import ModelConfig, ModelConfigManager
from .health import HealthTracker
from .models import CandidateEval, RoutingDecision, RoutingRequest

# 默认打分权重（可配置）
DEFAULT_WEIGHTS = {"capability": 0.50, "priority": 0.20, "cost": 0.15, "health": 0.15}
_LATENCY_BASELINE_MS = 2000.0   # 平均延迟基准（毫秒），用于健康分
_ORDER = {CapabilitySupport.NONE: 0, CapabilitySupport.PARTIAL: 1,
          CapabilitySupport.FULL: 2}


def _capability_score(support: CapabilitySupport,
                      required: CapabilitySupport) -> float:
    """能力匹配分：full=1.0, partial=0.5；低于所需支持程度为 0（硬门槛）"""
    have, need = _ORDER[support], _ORDER[required]
    if have == 0 or have < need:
        return 0.0
    return have / 2.0


class RoutingEngine:
    """路由决策引擎：evaluate() 产出带解释的 RoutingDecision"""

    def __init__(self, models: ModelConfigManager,
                 cap_registry: CapabilityRegistry,
                 health: HealthTracker,
                 weights: dict | None = None):
        self.models = models
        self.cap_registry = cap_registry
        self.health = health
        self.weights = {**DEFAULT_WEIGHTS, **(weights or {})}

    # ---- 模型能力解析：适配器声明 + 旧字段兼容 + 配置覆盖 ----
    def model_capabilities(self, cfg: ModelConfig) -> dict[Capability, CapabilitySpec]:
        base = self.cap_registry.get(cfg.provider)
        caps: dict[Capability, CapabilitySpec] = dict(base.capabilities) if base else {}
        if not cfg.supports_json_schema:
            caps[Capability.JSON_SCHEMA] = CapabilitySpec(
                capability=Capability.JSON_SCHEMA, support=CapabilitySupport.NONE)
        if not cfg.supports_json_object:
            caps[Capability.JSON_OBJECT] = CapabilitySpec(
                capability=Capability.JSON_OBJECT, support=CapabilitySupport.NONE)
        for name, level in (cfg.capabilities or {}).items():
            try:
                caps[Capability(name)] = CapabilitySpec(
                    capability=Capability(name), support=CapabilitySupport(level))
            except ValueError:
                continue  # 未知能力名忽略
        return caps

    def evaluate(self, req: RoutingRequest) -> RoutingDecision:
        required_support = CapabilitySupport(req.required_support)
        cfgs = [c for c in self.models.all() if c.name not in req.excluded_models]

        # 成本：输入+输出单价（元/百万 token）
        cost_of = {c.name: c.input_price_per_million + c.output_price_per_million
                   for c in cfgs}
        max_cost_val = max(cost_of.values()) if cost_of else 1.0

        # 优先级：请求级白名单 > 模型配置 priority
        if req.model_priority:
            rank_of = {name: len(req.model_priority) - i
                       for i, name in enumerate(req.model_priority)}
            pri_of = lambda n: rank_of.get(n, 0)
            pri_max = max(pri_of(c.name) for c in cfgs) or 1
        else:
            pri_of = lambda n: next((c.priority for c in cfgs if c.name == n), 0)
            pri_max = max(pri_of(c.name) for c in cfgs) or 1

        evals: list[CandidateEval] = []
        for cfg in cfgs:
            capmap = self.model_capabilities(cfg)
            mismatches: list[str] = []
            cap_scores: list[float] = []
            for cap in req.required_capabilities:
                spec = capmap.get(cap)
                support = spec.support if spec else CapabilitySupport.NONE
                s = _capability_score(support, required_support)
                if s <= 0:
                    mismatches.append(f"{cap.value}: {support.value}（需≥{required_support.value}）")
                cap_scores.append(s)
            capability_score = (sum(cap_scores) / len(cap_scores)) if cap_scores else 1.0

            cost = cost_of[cfg.name]
            if req.max_cost_per_million is not None and cost > req.max_cost_per_million:
                mismatches.append(f"成本 {cost} 元/M 超上限 {req.max_cost_per_million}")

            health = self.health.metrics(cfg.name) if req.include_health else {}
            if req.include_health and health.get("sample_count", 0) > 0:
                sr = health["success_rate"]
                latency_score = max(0.0, 1.0 - health["avg_latency_ms"] / _LATENCY_BASELINE_MS)
                health_score = 0.6 * sr + 0.4 * latency_score
            else:
                health_score = 1.0  # 无样本时不惩罚

            priority_score = (pri_of(cfg.name) / pri_max) if pri_max else 1.0
            cost_score = 1.0 - (cost / max_cost_val) if max_cost_val > 0 else 1.0

            excluded = bool(mismatches)
            w = self.weights
            total = 0.0 if excluded else (
                w["capability"] * capability_score +
                w["priority"] * priority_score +
                w["cost"] * cost_score +
                w["health"] * health_score)

            reasons = ([f"能力/约束不满足: {m}" for m in mismatches] if excluded else
                       [f"能力匹配 {capability_score:.2f}", f"优先级 {priority_score:.2f}",
                        f"成本 {cost_score:.2f}", f"健康 {health_score:.2f}"])

            evals.append(CandidateEval(
                model=cfg.name, score=round(total, 4),
                capability_score=round(capability_score, 4),
                priority_score=round(priority_score, 4),
                cost_score=round(cost_score, 4),
                health_score=round(health_score, 4),
                cost=cost, health=health,
                capability_mismatch=mismatches,
                reasons=reasons, excluded=excluded,
            ))

        # 排序：未排除的按得分降序，被排除的排最后
        evals.sort(key=lambda e: (e.excluded, -e.score))
        for i, e in enumerate(evals):
            e.priority_rank = i + 1

        eligible = [e for e in evals if not e.excluded]
        chosen = eligible[0].model if eligible else None
        for e in evals:
            e.selected = (e.model == chosen)

        parts = [f"候选 {len(evals)} 个"]
        parts.append(f"选中 {chosen}" if chosen else "无满足条件模型")
        for e in evals:
            if e.excluded:
                parts.append(f"排除 {e.model}（{'; '.join(e.capability_mismatch)}）")

        return RoutingDecision(
            decision_id=uuid.uuid4().hex[:16],
            ts=time.strftime("%Y-%m-%d %H:%M:%S"),
            required_capabilities=req.required_capabilities,
            required_support=req.required_support,
            request=req.model_dump(mode="json", exclude_none=True),
            candidates=evals, chosen=chosen,
            weights=dict(self.weights),
            summary="；".join(parts),
        )
