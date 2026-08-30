"""路由系统数据模型：路由请求、候选评估、路由决策（可解释 / 可回放 / 可持久化）"""
import time
import uuid

from pydantic import BaseModel, Field

from ..capabilities import Capability


class RoutingRequest(BaseModel):
    """一次路由请求的约束条件（能力优先，禁止按参数量/名称路由）"""
    required_capabilities: list[Capability] = Field(default_factory=list)
    required_support: str = "full"        # 必需能力的最低支持程度：full / partial
    excluded_models: list[str] = Field(default_factory=list)
    model_priority: list[str] = Field(default_factory=list)   # 显式优先级白名单（可选）
    max_cost_per_million: float | None = None                  # 成本上限（元/百万 token）
    include_health: bool = True
    top_n: int = 5                        # 执行/展示的最大候选数


class CandidateEval(BaseModel):
    """单个候选模型的评估结果（含拒绝/降权原因与各项指标）"""
    model: str
    score: float = 0.0
    capability_score: float = 0.0
    priority_score: float = 0.0
    cost_score: float = 0.0
    health_score: float = 0.0
    cost: float = 0.0                     # 估算成本（元/百万 token）
    health: dict = Field(default_factory=dict)
    priority_rank: int = 0
    capability_mismatch: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    excluded: bool = False                # 是否因能力/约束硬门槛被排除
    selected: bool = False


class RoutingDecision(BaseModel):
    """一次完整路由决策记录（含决策因子、权重，供解释与评估回放）"""
    decision_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    ts: str = Field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))
    required_capabilities: list[Capability] = Field(default_factory=list)
    required_support: str = "full"
    request: dict = Field(default_factory=dict)               # 请求摘要（不含敏感信息）
    candidates: list[CandidateEval] = Field(default_factory=list)  # 按得分降序
    chosen: str | None = None
    weights: dict = Field(default_factory=dict)               # 打分权重（可解释）
    summary: str = ""
    # ---- 执行结果（供 Eval 回放） ----
    outcome: str | None = None            # success / failed
    latency_ms: float | None = None
    model_used: str | None = None
    # ---- 与 traces 表互引（Gateway 调用链关联） ----
    trace_id: str | None = None          # 关联到 traces.trace_id
    run_id: str | None = None            # 业务运行 ID
    step_id: str | None = None           # 步骤 ID
