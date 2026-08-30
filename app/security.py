"""安全机制：网关 API Key 鉴权 + 令牌桶多维度限流 + 并发控制

本模块提供：
- SlidingWindowLimiter（已废弃，保留用于向后兼容）
- TokenBucketLimiter：令牌桶限流算法
- ConcurrencyLimiter：并发数限制
- 多维度限流：request_limiter + token_limiter + concurrency_limiter
- 标准限流响应头：X-RateLimit-Limit / X-RateLimit-Remaining / X-RateLimit-Reset / Retry-After
"""
import threading
import time
import warnings

from fastapi import HTTPException, Request

from .errors import ConcurrencyLimitError


# ============================================================
# 1. 令牌桶限流算法
# ============================================================

class TokenBucketLimiter:
    """令牌桶限流器（进程内内存实现）

    - 惰性补充令牌：每次调用 allow 时按时间差补充
    - 每个 key 独立一个桶状态
    - 线程安全（threading.Lock）
    """

    def __init__(self, rate_per_second: float, capacity: float | None = None):
        """
        Args:
            rate_per_second: 每秒生成令牌数（持续速率）
            capacity: 桶容量（峰值容量），默认 = rate_per_second * 60
        """
        self.rate_per_second = rate_per_second
        self.capacity = capacity if capacity is not None else rate_per_second * 60
        self._buckets: dict[str, dict] = {}
        self._lock = threading.Lock()

    def _refill(self, key: str) -> None:
        """惰性补充令牌（调用方需持有锁）"""
        now = time.monotonic()
        bucket = self._buckets.get(key)
        if bucket is None:
            self._buckets[key] = {
                "_tokens": self.capacity,
                "_last_refill": now,
            }
            return
        elapsed = now - bucket["_last_refill"]
        if elapsed > 0:
            new_tokens = elapsed * self.rate_per_second
            bucket["_tokens"] = min(self.capacity, bucket["_tokens"] + new_tokens)
            bucket["_last_refill"] = now

    def allow(self, key: str, tokens: float = 1.0) -> tuple[bool, dict]:
        """尝试消耗指定数量的令牌

        Args:
            key: 限流键（如客户端标识）
            tokens: 需要消耗的令牌数

        Returns:
            (是否通过, 限流信息字典{limit, remaining, reset})
        """
        with self._lock:
            self._refill(key)
            bucket = self._buckets[key]
            current_tokens = bucket["_tokens"]
            info = {
                "limit": self.capacity,
                "remaining": max(0.0, current_tokens - tokens),
                "reset": self._calc_reset_time(current_tokens, tokens),
            }
            if current_tokens >= tokens:
                bucket["_tokens"] = current_tokens - tokens
                info["remaining"] = bucket["_tokens"]
                return True, info
            return False, info

    def _calc_reset_time(self, current_tokens: float, requested: float) -> float:
        """计算补齐所需令牌的重置时间（Unix 时间戳秒数）"""
        deficit = max(0.0, requested - current_tokens)
        if deficit <= 0:
            return time.time()
        seconds_needed = deficit / self.rate_per_second if self.rate_per_second > 0 else float("inf")
        return time.time() + seconds_needed

    def reset(self) -> None:
        """清空所有桶状态"""
        with self._lock:
            self._buckets.clear()


# ============================================================
# 2. 并发数限制
# ============================================================

class ConcurrencyLimiter:
    """并发数限制器（信号量计数模式）

    用于限制同一 key 的最大并发请求数，超限抛 ConcurrencyLimitError。
    线程安全。
    """

    def __init__(self, max_concurrent: int = 100):
        self._max = max_concurrent
        self._current: dict[str, int] = {}
        self._lock = threading.Lock()

    def acquire(self, key: str) -> bool:
        """尝试进入，成功返回 True（并发数 +1），超限返回 False"""
        with self._lock:
            current = self._current.get(key, 0)
            if current >= self._max:
                return False
            self._current[key] = current + 1
            return True

    def release(self, key: str) -> None:
        """离开（并发数 -1）"""
        with self._lock:
            current = self._current.get(key, 0)
            if current > 0:
                self._current[key] = current - 1
                if self._current[key] == 0:
                    del self._current[key]

    @property
    def max_concurrent(self) -> int:
        return self._max

    def current_count(self, key: str) -> int:
        """获取当前并发数"""
        with self._lock:
            return self._current.get(key, 0)


# ============================================================
# 3. 滑动窗口限流（保留，标记 deprecated）
# ============================================================

class SlidingWindowLimiter:
    """按 key 的滑动窗口限流器（进程内内存实现）

    .. deprecated::
        使用 TokenBucketLimiter 替代。保留用于向后兼容。
    """

    def __init__(self, max_requests: int = 60, window_seconds: float = 60.0):
        warnings.warn(
            "SlidingWindowLimiter is deprecated, use TokenBucketLimiter instead",
            DeprecationWarning,
            stacklevel=2,
        )
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        """记录一次命中并判断是否放行；超过窗口阈值返回 False"""
        now = time.monotonic()
        window_start = now - self.window_seconds
        with self._lock:
            hits = [t for t in self._hits.get(key, []) if t > window_start]
            if len(hits) >= self.max_requests:
                self._hits[key] = hits
                return False
            hits.append(now)
            self._hits[key] = hits
            return True

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


# ============================================================
# 4. 多维度限流默认实例（模块级单例，供 context 使用）
# ============================================================

def _client_key(request: Request) -> str:
    """限流 key：优先使用 API Key，其次客户端 IP"""
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Bearer "):
        return f"key:{auth[7:]}"
    host = request.client.host if request.client else "unknown"
    return f"ip:{host}"


def require_api_key(request: Request) -> None:
    """网关鉴权：校验 Authorization: Bearer <key>；未配置 gateway_api_key 时不启用"""
    settings = request.app.state.gateway.settings
    if not settings.gateway_api_key:
        return
    auth = request.headers.get("Authorization", "")
    token = auth[7:] if auth.startswith("Bearer ") else ""
    if token != settings.gateway_api_key:
        raise HTTPException(status_code=401,
                            detail={"message": "Invalid API key",
                                    "code": "invalid_api_key"})


def rate_limit(request: Request, estimated_tokens: int = 0) -> None:
    """多维度限流：同时检查请求数和 Token 两个维度（任一超限都返回 429）

    无论通过还是超限，都会在 request.state.rate_limit_info 中设置限流信息，
    供响应中间件或异常处理器设置标准响应头。

    Args:
        request: FastAPI Request 对象
        estimated_tokens: 预估 Token 数，用于 token 维度扣减
    """
    settings = request.app.state.gateway.settings
    ctx = request.app.state.gateway
    if not settings.rate_limit_enabled:
        return

    key = _client_key(request)

    # 1) 请求数限流
    request_limiter = getattr(ctx, "request_limiter", None)
    if request_limiter is None:
        # 回退到旧的 rate_limiter（SlidingWindowLimiter），保持兼容
        limiter = getattr(ctx, "rate_limiter", None)
        if limiter is not None and isinstance(limiter, SlidingWindowLimiter):
            limiter.max_requests = settings.rate_limit_per_minute
            if not limiter.allow(key):
                raise HTTPException(status_code=429,
                                    detail={"message": "Too many requests",
                                            "code": "rate_limit_exceeded"})
            return
        return

    # 动态同步配置（支持运行时调整 rate_limit_per_minute）
    expected_rate = settings.rate_limit_per_minute / 60.0
    if abs(request_limiter.rate_per_second - expected_rate) > 1e-9:
        request_limiter.rate_per_second = expected_rate
        request_limiter.capacity = settings.rate_limit_per_minute
        request_limiter.reset()  # 重置桶状态，避免旧数据干扰

    ok_req, info_req = request_limiter.allow(key, tokens=1.0)
    request.state.rate_limit_info = info_req

    if not ok_req:
        _raise_rate_limit(info_req)

    # 2) Token 限流
    token_limiter = getattr(ctx, "token_limiter", None)
    if token_limiter is not None and estimated_tokens > 0:
        ok_token, info_token = token_limiter.allow(key, tokens=estimated_tokens)
        # 响应头以更严格的维度为准
        if info_token["remaining"] < info_req.get("remaining", 0):
            request.state.rate_limit_info = info_token
        if not ok_token:
            _raise_rate_limit(info_token)

    # 3) 并发数限制
    concurrency_limiter = getattr(ctx, "concurrency_limiter", None)
    if concurrency_limiter is not None:
        if not concurrency_limiter.acquire(key):
            raise ConcurrencyLimitError()
        # 将 key 记录到 request.state，便于后续 release
        request.state.concurrency_key = key


def raise_model_rate_limit(ctx, model: str, tokens: float = 1.0) -> None:
    """按模型维度独立限流：每个 model 独立令牌桶，超限抛 429。

    与客户端级限流（rate_limit）互不干扰；key 为 "model:<name>"。
    在确定实际调用模型后（解析 cfg 或路由选中后）调用。

    Args:
        ctx: 网关上下文（request.app.state.gateway）
        model: 模型名（作为限流 key）
        tokens: 单次调用消耗的令牌数
    """
    settings = getattr(ctx, "settings", None)
    if settings is None or not settings.rate_limit_enabled:
        return
    limiter = getattr(ctx, "model_limiter", None)
    if limiter is None or not model:
        return
    ok, info = limiter.allow(f"model:{model}", tokens=tokens)
    if not ok:
        _raise_rate_limit(info, message=f"模型 {model} 请求超限")


def _raise_rate_limit(info: dict, message: str = "Too many requests") -> None:
    """抛出 429 限流异常，附带限流信息到 detail"""
    retry_after = max(1, int(info["reset"] - time.time()))
    raise HTTPException(
        status_code=429,
        detail={
            "message": message,
            "code": "rate_limit_exceeded",
            "rate_limit": {
                "limit": info["limit"],
                "remaining": info["remaining"],
                "reset": info["reset"],
                "retry_after": retry_after,
            },
        },
    )
