"""幂等性支持：基于内存字典的幂等键存储与校验

使用方式：
1. 调用方从请求头读取 Idempotency-Key
2. 调用方计算请求体的 sha256 作为 request_hash
3. 调用 check()：
   - 返回 None  -> 首次请求，继续处理，处理完调用 save()
   - 返回 dict  -> 命中缓存，直接返回缓存响应
   - 抛 IdempotencyConflict -> key 存在但请求体不匹配
"""
import hashlib
import threading
import time

from .errors import ErrorCode, GatewayError, ErrorStage


class IdempotencyConflict(GatewayError):
    """幂等键冲突：同一个 key 对应不同的请求体"""

    def __init__(self, message: str = "幂等键与请求参数不匹配"):
        super().__init__(
            message,
            status_code=409,
            code=ErrorCode.IDEMPOTENCY_CONFLICT,
            stage=ErrorStage.VALIDATION,
            retryable=False,
            fallback_allowed=False,
        )


class IdempotencyStore:
    """内存幂等性存储

    存储结构：key -> {"request_hash": str, "response": dict, "expire_at": float}
    """

    def __init__(self):
        self._store: dict[str, dict] = {}
        self._lock = threading.Lock()

    def check(self, key: str, request_hash: str) -> dict | None:
        """检查幂等键

        Args:
            key: 幂等键（Idempotency-Key）
            request_hash: 请求体的 sha256 哈希

        Returns:
            None: key 不存在（首次请求，可继续）
            dict: 缓存的响应（直接返回）

        Raises:
            IdempotencyConflict: key 存在但 request_hash 不匹配
        """
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            # 检查是否过期
            if entry["expire_at"] < time.time():
                del self._store[key]
                return None
            if entry["request_hash"] != request_hash:
                raise IdempotencyConflict()
            return entry["response"]

    def save(self, key: str, request_hash: str, response: dict,
             ttl: float = 86400) -> None:
        """保存幂等结果

        Args:
            key: 幂等键
            request_hash: 请求体的 sha256 哈希
            response: 响应数据（dict 形式）
            ttl: 过期时间（秒），默认 24 小时
        """
        with self._lock:
            self._store[key] = {
                "request_hash": request_hash,
                "response": response,
                "expire_at": time.time() + ttl,
            }

    def cleanup(self) -> int:
        """清理过期条目，返回清理的条目数"""
        with self._lock:
            now = time.time()
            expired_keys = [k for k, v in self._store.items() if v["expire_at"] < now]
            for k in expired_keys:
                del self._store[k]
            return len(expired_keys)


def compute_request_hash(body: bytes | str) -> str:
    """计算请求体的 sha256 哈希

    Args:
        body: 请求体（bytes 或 str）

    Returns:
        十六进制哈希字符串
    """
    if isinstance(body, str):
        body = body.encode("utf-8")
    return hashlib.sha256(body).hexdigest()
