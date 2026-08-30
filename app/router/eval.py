"""路由策略离线评估：回放路由决策日志，统计关键指标。

标准化接口：输入为 RoutingLogStore.list() 产出的原始记录（dict 列表），
输出为结构化评估指标，支持路由策略的离线评估与优化。
"""
from typing import Iterable


def evaluate_decision_log(records: Iterable[dict]) -> dict:
    """对路由决策日志做离线统计。

    指标：
    - total: 决策总数
    - routed: 有选中模型的比例
    - no_suitable: 无满足条件模型的比例
    - fallback_rate: 实际选中非得分最高候选的比例（体现 fallback 使用）
    - success_rate: 执行成功（outcome=success）的比例
    - avg_latency_ms: 平均延迟
    - excluded_by_capability: 因能力不匹配被排除的候选数
    - avg_candidates: 平均候选数
    """
    records = list(records)
    total = len(records)
    if not total:
        return {"total": 0}

    routed = 0
    no_suitable = 0
    fallback = 0
    success = 0
    latency_sum = 0.0
    latency_n = 0
    cap_excluded = 0
    cand_total = 0

    for rec in records:
        chosen = rec.get("chosen")
        candidates = rec.get("candidates") or []
        cand_total += len(candidates)
        cap_excluded += sum(1 for c in candidates if c.get("excluded"))
        if chosen:
            routed += 1
            top = candidates[0].get("model") if candidates else None
            if top and top != chosen:
                fallback += 1
        else:
            no_suitable += 1
        if rec.get("outcome") == "success":
            success += 1
        if rec.get("latency_ms") is not None:
            latency_sum += rec["latency_ms"]
            latency_n += 1

    return {
        "total": total,
        "routed": round(routed / total, 4),
        "no_suitable": round(no_suitable / total, 4),
        "fallback_rate": round(fallback / max(routed, 1), 4),
        "success_rate": round(success / total, 4),
        "avg_latency_ms": round(latency_sum / latency_n, 2) if latency_n else 0.0,
        "excluded_by_capability": cap_excluded,
        "avg_candidates": round(cand_total / total, 2),
    }
