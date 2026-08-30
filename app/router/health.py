"""模型健康状态跟踪：成功率、延迟分位数等实时指标（供路由决策使用）"""
import math
import threading
from collections import deque


class ModelHealth:
    """单个模型的滑动窗口健康状态"""

    def __init__(self, window: int = 200):
        self._successes = 0
        self._failures = 0
        self._latencies: deque[float] = deque(maxlen=window)
        self._lock = threading.Lock()

    def record(self, ok: bool, latency_ms: float) -> None:
        with self._lock:
            if ok:
                self._successes += 1
            else:
                self._failures += 1
            self._latencies.append(latency_ms)

    @property
    def success_rate(self) -> float:
        total = self._successes + self._failures
        return (self._successes / total) if total else 1.0

    @property
    def avg_latency(self) -> float:
        return (sum(self._latencies) / len(self._latencies)) if self._latencies else 0.0

    @property
    def p95_latency(self) -> float:
        if not self._latencies:
            return 0.0
        vals = sorted(self._latencies)
        return vals[min(len(vals) - 1, int(math.ceil(0.95 * len(vals)) - 1))]

    @property
    def sample_count(self) -> int:
        return self._successes + self._failures

    def metrics(self) -> dict:
        return {
            "success_rate": round(self.success_rate, 4),
            "avg_latency_ms": round(self.avg_latency, 2),
            "p95_latency_ms": round(self.p95_latency, 2),
            "sample_count": self.sample_count,
        }


class HealthTracker:
    """多模型健康状态容器：按模型名记录与查询"""

    def __init__(self):
        self._models: dict[str, ModelHealth] = {}

    def _get(self, model: str) -> ModelHealth:
        h = self._models.get(model)
        if h is None:
            h = ModelHealth()
            self._models[model] = h
        return h

    def record(self, model: str, ok: bool, latency_ms: float) -> None:
        self._get(model).record(ok, latency_ms)

    def metrics(self, model: str) -> dict:
        return self._get(model).metrics()

    def reset(self, model: str | None = None) -> None:
        if model:
            self._models.pop(model, None)
        else:
            self._models.clear()
