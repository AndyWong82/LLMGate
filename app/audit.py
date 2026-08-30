"""安全审计日志：记录认证、限流、并发、幂等、内容安全等安全事件到 SQLite

事件类型（event_type）：
- auth_success: 认证成功
- auth_failure: 认证失败
- rate_limit_triggered: 触发限流
- concurrency_denied: 并发限制拒绝
- idempotency_hit: 幂等命中
- content_safety: 内容安全事件

写入方式：异步队列 + 批量刷盘，避免阻塞请求处理。
"""
import asyncio
import json
import time
from pathlib import Path
from enum import Enum

import aiosqlite


class AuditEventType(str, Enum):
    """审计事件类型"""
    AUTH_SUCCESS = "auth_success"
    AUTH_FAILURE = "auth_failure"
    RATE_LIMIT_TRIGGERED = "rate_limit_triggered"
    CONCURRENCY_DENIED = "concurrency_denied"
    IDEMPOTENCY_HIT = "idempotency_hit"
    CONTENT_SAFETY = "content_safety"


_AUDIT_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    event_type TEXT NOT NULL,
    actor TEXT,
    resource TEXT,
    result TEXT,
    detail TEXT
)
"""

_AUDIT_COLUMNS = ("ts", "event_type", "actor", "resource", "result", "detail")


class AuditLogger:
    """安全审计日志器（异步 SQLite 写入）

    记录到 audit_logs 表，db 路径复用 trace db_path。
    使用异步队列批量写入，避免阻塞主流程。
    """

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self._conn: aiosqlite.Connection | None = None
        self._queue: asyncio.Queue | None = None
        self._writer_task: asyncio.Task | None = None
        self._batch_size = 50
        self._flush_interval = 1.0  # 秒

    async def init(self) -> None:
        """初始化数据库表并启动后台写入任务"""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self.db_path)
        await self._conn.execute(_AUDIT_TABLE_SQL)
        await self._conn.commit()
        self._queue = asyncio.Queue()
        self._writer_task = asyncio.create_task(self._write_loop())

    async def _write_loop(self) -> None:
        """后台批量写入循环"""
        while True:
            batch: list[tuple] = []
            try:
                # 等待第一个元素
                first = await self._queue.get()
                batch.append(first)
                # 尝试收集更多，直到达到批量大小或超时
                try:
                    while len(batch) < self._batch_size:
                        item = await asyncio.wait_for(
                            self._queue.get(), timeout=self._flush_interval)
                        batch.append(item)
                except asyncio.TimeoutError:
                    pass
                # 批量写入
                if self._conn is not None and batch:
                    placeholders = ",".join(["?"] * len(_AUDIT_COLUMNS))
                    await self._conn.executemany(
                        f"INSERT INTO audit_logs ({','.join(_AUDIT_COLUMNS)}) "
                        f"VALUES ({placeholders})", batch)
                    await self._conn.commit()
            except asyncio.CancelledError:
                # 退出前刷完剩余
                if self._conn is not None and batch:
                    placeholders = ",".join(["?"] * len(_AUDIT_COLUMNS))
                    await self._conn.executemany(
                        f"INSERT INTO audit_logs ({','.join(_AUDIT_COLUMNS)}) "
                        f"VALUES ({placeholders})", batch)
                    await self._conn.commit()
                break
            except Exception:
                # 日志写入失败不影响主流程
                pass

    def log(self, event_type: str, actor: str, resource: str,
            result: str, detail: dict | None = None) -> None:
        """记录一条审计日志（异步入队，非阻塞）

        Args:
            event_type: 事件类型（见 AuditEventType）
            actor: 操作者（api key 或 ip）
            resource: 资源标识（如接口路径、模型名）
            result: 结果（success / denied / triggered 等）
            detail: 附加详细信息（dict，会序列化为 JSON）
        """
        if self._queue is None:
            return
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        detail_json = json.dumps(detail, ensure_ascii=False) if detail else None
        row = (ts, event_type, actor, resource, result, detail_json)
        try:
            self._queue.put_nowait(row)
        except asyncio.QueueFull:
            pass

    async def query(self, event_type: str | None = None,
                    actor: str | None = None,
                    limit: int = 100) -> list[dict]:
        """查询审计日志"""
        if self._conn is None:
            return []
        where = []
        params: list = []
        if event_type:
            where.append("event_type = ?")
            params.append(event_type)
        if actor:
            where.append("actor = ?")
            params.append(actor)
        where_clause = (" WHERE " + " AND ".join(where)) if where else ""
        cur = await self._conn.execute(
            f"SELECT id, ts, event_type, actor, resource, result, detail "
            f"FROM audit_logs{where_clause} ORDER BY id DESC LIMIT ?",
            (*params, limit))
        rows = await cur.fetchall()
        result = []
        for row in rows:
            d = {
                "id": row[0],
                "ts": row[1],
                "event_type": row[2],
                "actor": row[3],
                "resource": row[4],
                "result": row[5],
            }
            if row[6]:
                try:
                    d["detail"] = json.loads(row[6])
                except (TypeError, json.JSONDecodeError):
                    d["detail"] = row[6]
            else:
                d["detail"] = None
            result.append(d)
        return result

    async def close(self) -> None:
        """关闭审计日志器，等待队列刷完"""
        if self._writer_task is not None:
            self._writer_task.cancel()
            try:
                await self._writer_task
            except asyncio.CancelledError:
                pass
            self._writer_task = None
        if self._conn is not None:
            await self._conn.close()
            self._conn = None
        self._queue = None
