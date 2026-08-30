"""路由决策持久化：SQLite 表 routing_decisions，支持回放与评估

与 traces 表通过 trace_id / decision_id 双向关联，确保路由决策与调用追踪贯通。
"""
import json
from pathlib import Path

import aiosqlite

from .models import RoutingDecision

_COLUMNS = (
    "decision_id TEXT PRIMARY KEY, ts TEXT, required_capabilities TEXT, "
    "request TEXT, candidates TEXT, chosen TEXT, weights TEXT, summary TEXT, "
    "outcome TEXT, latency_ms REAL, model_used TEXT, "
    # ---- 与 traces 表互引 ----
    "trace_id TEXT, run_id TEXT, step_id TEXT"
)


class RoutingLogStore:
    """路由决策日志存储（与 Trace 同库不同表）

    新增 trace_id / run_id / step_id 三列用于与 traces 表互引：
    - trace_id：调用本次路由决策的 Chat Completions 请求的 trace_id
    - run_id / step_id：调用链关联
    """

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self._conn: aiosqlite.Connection | None = None

    async def init(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self.db_path)
        await self._conn.execute(
            f"CREATE TABLE IF NOT EXISTS routing_decisions ({_COLUMNS})")
        await self._migrate_schema()
        await self._create_indexes()
        await self._conn.commit()

    async def _migrate_schema(self) -> None:
        """兼容老库：补齐 trace_id / run_id / step_id 列"""
        cur = await self._conn.execute("PRAGMA table_info(routing_decisions)")
        rows = await cur.fetchall()
        existing = {r[1] for r in rows}
        for col in ("trace_id", "run_id", "step_id"):
            if col not in existing:
                await self._conn.execute(
                    f"ALTER TABLE routing_decisions ADD COLUMN {col} TEXT")

    async def _create_indexes(self) -> None:
        """创建索引：加速按 trace_id / run_id 过滤（与 traces 表互引查询）"""
        indexes = (
            "CREATE INDEX IF NOT EXISTS idx_routing_trace_id ON routing_decisions(trace_id)",
            "CREATE INDEX IF NOT EXISTS idx_routing_run_id ON routing_decisions(run_id)",
            "CREATE INDEX IF NOT EXISTS idx_routing_run_ts ON routing_decisions(run_id, ts)",
        )
        for sql in indexes:
            await self._conn.execute(sql)

    async def save(self, d: RoutingDecision) -> None:
        if self._conn is None:
            await self.init()
        await self._conn.execute(
            "INSERT OR REPLACE INTO routing_decisions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (d.decision_id, d.ts,
             json.dumps([c.value for c in d.required_capabilities], ensure_ascii=False),
             json.dumps(d.request, ensure_ascii=False),
             json.dumps([c.model_dump(mode="json") for c in d.candidates],
                        ensure_ascii=False),
             d.chosen,
             json.dumps(d.weights, ensure_ascii=False),
             d.summary, d.outcome, d.latency_ms, d.model_used,
             d.trace_id, d.run_id, d.step_id))
        await self._conn.commit()

    async def get(self, decision_id: str) -> dict | None:
        if self._conn is None:
            return None
        cur = await self._conn.execute(
            "SELECT * FROM routing_decisions WHERE decision_id = ?", (decision_id,))
        row = await cur.fetchone()
        return self._row_to_dict(row) if row else None

    async def list(self, limit: int = 50, outcome: str | None = None,
                   run_id: str | None = None,
                   trace_id: str | None = None) -> list[dict]:
        if self._conn is None:
            return []
        where = []
        params: list = []
        if outcome:
            where.append("outcome = ?")
            params.append(outcome)
        if run_id:
            where.append("run_id = ?")
            params.append(run_id)
        if trace_id:
            where.append("trace_id = ?")
            params.append(trace_id)
        where_clause = (" WHERE " + " AND ".join(where)) if where else ""
        cur = await self._conn.execute(
            f"SELECT * FROM routing_decisions{where_clause} "
            f"ORDER BY ts DESC LIMIT ?", (*params, limit))
        rows = await cur.fetchall()
        return [self._row_to_dict(r) for r in rows]

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @staticmethod
    def _row_to_dict(row) -> dict:
        keys = ("decision_id", "ts", "required_capabilities", "request",
                "candidates", "chosen", "weights", "summary", "outcome",
                "latency_ms", "model_used",
                "trace_id", "run_id", "step_id")
        d = dict(zip(keys, row))
        for field in ("required_capabilities", "request", "candidates", "weights"):
            if d.get(field) is None:
                d[field] = {} if field in ("request", "weights") else []
                continue
            try:
                d[field] = json.loads(d[field])
            except (TypeError, json.JSONDecodeError):
                d[field] = {} if field in ("request", "weights") else []
        return d
