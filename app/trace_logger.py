"""调用追踪与监控：Token / 成本 / 延迟 / 路由 / Prompt 全链路元数据持久化。

一次模型调用至少记录：
  关联：trace_id / run_id / step_id / call_id
  路由：逻辑模型 / 供应商 / 实际模型 / 候选集 / 拒绝原因
  Prompt：名称 / 版本 / hash / Schema 版本
  用量：input / output / cached / reasoning tokens
  延迟：queue / route / TTFT / generation / total latency
  弹性：attempt / retry / fallback / timeout budget
  结果：finish reason / 终态 / 输出校验结果
  错误：稳定错误码 / HTTP 状态 / 供应商请求 ID
  成本：输入 / 输出 / 缓存及总估算成本
"""
import json
import time
from pathlib import Path

import aiosqlite
from pydantic import BaseModel, Field


class TraceRecord(BaseModel):
    """一次模型调用的完整元数据（9 大类 45 字段）"""

    # ---- 1. 关联标识
    trace_id: str                                          # 调用追踪 ID（主键）
    run_id: str | None = None                              # 业务运行 ID
    step_id: str | None = None                             # 步骤 ID
    call_id: str | None = None                              # 内部调用 ID
    decision_id: str | None = None                         # 路由决策 ID（关联 routing_decisions）
    ts: str                                                 # 调用时间戳

    # ---- 2. 路由信息
    logical_model: str = ""                                  # 逻辑模型（网关内别名）
    provider: str | None = None                             # 供应商
    actual_model: str = ""                                  # 实际命中的上游模型
    candidates: list[str] = Field(default_factory=list)      # 候选模型列表
    rejected_candidates: list[dict] = Field(default_factory=list) # 被拒绝的候选及原因
    route_reason: str | None = None                       # 路由选择原因

    # ---- 3. Prompt 信息
    prompt_name: str | None = None                           # Prompt 名称（模板或 Bundle）
    prompt_version: str | None = None                        # Prompt 版本
    prompt_hash: str | None = None                         # Prompt 内容 hash
    prompt_schema_version: str | None = None                # 输入变量 Schema 版本
    prompt_type: str | None = None                          # 类型：template / bundle

    # ---- 4. Token 用量
    input_tokens: int = 0                                  # 输入 token 数
    output_tokens: int = 0                                 # 输出 token 数
    cached_tokens: int = 0                                 # 缓存命中 token 数
    reasoning_tokens: int = 0                              # 推理 token 数
    total_tokens: int = 0                                  # 总 token 数

    # ---- 5. 延迟分解（毫秒）
    queue_latency_ms: float = 0.0                             # 排队等待
    route_latency_ms: float = 0.0                          # 路由决策耗时
    ttft_ms: float = 0.0                                   # 首 Token 延迟（Time To First Token）
    generation_latency_ms: float = 0.0                     # 生成阶段延迟
    total_latency_ms: float = 0.0                          # 总延迟

    # ---- 6. 弹性信息
    attempt: int = 1                                          # 实际尝试次数
    retries: int = 0                                        # 重试次数
    fallbacks: int = 0                                       # Fallback 次数
    timeout_budget_ms: float = 0.0                          # 超时预算（毫秒
    used_timeout_ms: float = 0.0                           # 已用超时

    # ---- 7. 结果信息
    finish_reason: str | None = None                          # 结束原因（stop / length / tool_calls…）
    terminal_state: str = ""                                       # 终态：normal / error / cancelled
    validation_result: str | None = None                      # 输出校验结果：passed / failed / repaired / skipped
    messages_count: int = 0                                    # 消息条数
    content_preview: str = ""                                  # 内容预览（前 500 字符）

    # ---- 8. 错误信息
    error_code: str | None = None                          # 稳定错误码
    error_message: str | None = None                        # 错误信息
    http_status: int | None = None                          # HTTP 状态码
    provider_request_id: str | None = None                    # 供应商请求 ID
    error_category: str | None = None                      # 错误分类

    # ---- 9. 成本估算
    input_cost: float = 0.0                                # 输入成本
    output_cost: float = 0.0                                 # 输出成本
    cached_cost: float = 0.0                                 # 缓存节省成本
    total_cost: float = 0.0                                  # 总成本

    def to_row(self) -> tuple:
        """转换为数据库插入元组（与 _COLUMNS 顺序一致）"""
        return (
            # 1. 关联
            self.trace_id, self.run_id, self.step_id, self.call_id,
            self.decision_id, self.ts,
            # 2. 路由
            self.logical_model, self.provider, self.actual_model,
            json.dumps(self.candidates, ensure_ascii=False),
            json.dumps(self.rejected_candidates, ensure_ascii=False),
            self.route_reason,
            # 3. Prompt
            self.prompt_name, self.prompt_version,
            self.prompt_hash, self.prompt_schema_version, self.prompt_type,
            # 4. 用量
            self.input_tokens, self.output_tokens, self.cached_tokens,
            self.reasoning_tokens, self.total_tokens,
            # 5. 延迟
            self.queue_latency_ms, self.route_latency_ms, self.ttft_ms,
            self.generation_latency_ms, self.total_latency_ms,
            # 6. 弹性
            self.attempt, self.retries, self.fallbacks,
            self.timeout_budget_ms, self.used_timeout_ms,
            # 7. 结果
            self.finish_reason, self.terminal_state,
            self.validation_result,
            self.messages_count, self.content_preview,
            # 8. 错误
            self.error_code, self.error_message,
            self.http_status, self.provider_request_id, self.error_category,
            # 9. 成本
            self.input_cost, self.output_cost,
            self.cached_cost, self.total_cost,
        )


_COLUMNS = (
    # 1. 关联标识
    "trace_id TEXT PRIMARY KEY, run_id TEXT, step_id TEXT, call_id TEXT, "
    "decision_id TEXT, ts TEXT, "
    # 2. 路由信息
    "logical_model TEXT, provider TEXT, actual_model TEXT, "
    "candidates TEXT, rejected_candidates TEXT, route_reason TEXT, "
    # 3. Prompt 信息
    "prompt_name TEXT, prompt_version TEXT, "
    "prompt_hash TEXT, prompt_schema_version TEXT, prompt_type TEXT, "
    # 4. Token 用量
    "input_tokens INTEGER, output_tokens INTEGER, cached_tokens INTEGER, "
    "reasoning_tokens INTEGER, total_tokens INTEGER, "
    # 5. 延迟分解
    "queue_latency_ms REAL, route_latency_ms REAL, ttft_ms REAL, "
    "generation_latency_ms REAL, total_latency_ms REAL, "
    # 6. 弹性
    "attempt INTEGER, retries INTEGER, fallbacks INTEGER, "
    "timeout_budget_ms REAL, used_timeout_ms REAL, "
    # 7. 结果
    "finish_reason TEXT, terminal_state TEXT, validation_result TEXT, "
    "messages_count INTEGER, content_preview TEXT, "
    # 8. 错误
    "error_code TEXT, error_message TEXT, "
    "http_status INTEGER, provider_request_id TEXT, error_category TEXT, "
    # 9. 成本
    "input_cost REAL, output_cost REAL, cached_cost REAL, total_cost REAL"
)

# 与 to_row 顺序一致，用于查询与映射
_row_keys: list[str] = [
    # 1. 关联
    "trace_id", "run_id", "step_id", "call_id",
    "decision_id", "ts",
    # 2. 路由
    "logical_model", "provider", "actual_model",
    "candidates", "rejected_candidates", "route_reason",
    # 3. Prompt
    "prompt_name", "prompt_version",
    "prompt_hash", "prompt_schema_version", "prompt_type",
    # 4. 用量
    "input_tokens", "output_tokens", "cached_tokens",
    "reasoning_tokens", "total_tokens",
    # 5. 延迟
    "queue_latency_ms", "route_latency_ms", "ttft_ms",
    "generation_latency_ms", "total_latency_ms",
    # 6. 弹性
    "attempt", "retries", "fallbacks",
    "timeout_budget_ms", "used_timeout_ms",
    # 7. 结果
    "finish_reason", "terminal_state", "validation_result",
    "messages_count", "content_preview",
    # 8. 错误
    "error_code", "error_message",
    "http_status", "provider_request_id", "error_category",
    # 9. 成本
    "input_cost", "output_cost", "cached_cost", "total_cost",
]
assert len(_row_keys) == len(_COLUMNS.split(", "))

# 表索引：加速按 run_id / step_id / 时间范围查询
_INDEXES: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_traces_run_id ON traces(run_id)",
    "CREATE INDEX IF NOT EXISTS idx_traces_step_id ON traces(step_id)",
    "CREATE INDEX IF NOT EXISTS idx_traces_ts ON traces(ts)",
    # 复合索引：get_run_summary / list_by_run 等 "WHERE run_id = ? ORDER BY ts"
    # 场景下避免回表，比单列索引快 2~3 倍
    "CREATE INDEX IF NOT EXISTS idx_traces_run_ts ON traces(run_id, ts)",
    # 复合索引：按 run + step 定位某一步（list(run_id=..., step_id=...) 场景）
    "CREATE INDEX IF NOT EXISTS idx_traces_run_step ON traces(run_id, step_id)",
)


class TraceLogger:
    """Trace 记录的异步 SQLite 持久化（支持表结构自动升级）"""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self._conn: aiosqlite.Connection | None = None

    async def init(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self.db_path)
        await self._conn.execute(f"CREATE TABLE IF NOT EXISTS traces ({_COLUMNS})")
        await self._migrate_schema()
        # 自动建立查询索引（IF NOT EXISTS 兼容老库）
        for stmt in _INDEXES:
            await self._conn.execute(stmt)
        await self._conn.commit()

    async def _migrate_schema(self) -> None:
        """自动升级表结构：新增列（向后兼容，不删除/重命名）"""
        cur = await self._conn.execute("PRAGMA table_info(traces)")
        rows = await cur.fetchall()
        existing = {r[1] for r in rows}  # 列名在索引 1
        for col in _row_keys:
            if col not in existing:
                col_type = _infer_column_type(col)
                await self._conn.execute(
                    f"ALTER TABLE traces ADD COLUMN {col} {col_type}")

    async def save(self, rec: TraceRecord) -> None:
        if self._conn is None:
            await self.init()
        placeholders = ",".join(["?"] * len(_row_keys))
        await self._conn.execute(
            f"INSERT OR REPLACE INTO traces ({','.join(_row_keys)}) "
            f"VALUES ({placeholders})", rec.to_row())
        await self._conn.commit()

    async def get(self, trace_id: str) -> dict | None:
        if self._conn is None:
            return None
        cur = await self._conn.execute(
            f"SELECT {','.join(_row_keys)} FROM traces WHERE trace_id = ?",
            (trace_id,))
        row = await cur.fetchone()
        return self._row_to_dict(row) if row else None

    async def list(self, limit: int = 50, status: str | None = None,
                   model: str | None = None,
                   prompt_name: str | None = None,
                   terminal_state: str | None = None,
                   run_id: str | None = None,
                   step_id: str | None = None) -> list[dict]:
        if self._conn is None:
            return []
        where = []
        params: list = []
        if status:
            where.append("terminal_state = ?")
            params.append(status)
        if model:
            where.append("(logical_model = ? OR actual_model = ?)")
            params.extend([model, model])
        if prompt_name:
            where.append("prompt_name = ?")
            params.append(prompt_name)
        if terminal_state:
            where.append("terminal_state = ?")
            params.append(terminal_state)
        if run_id:
            where.append("run_id = ?")
            params.append(run_id)
        if step_id:
            where.append("step_id = ?")
            params.append(step_id)
        where_clause = (" WHERE " + " AND ".join(where)) if where else ""
        cur = await self._conn.execute(
            f"SELECT {','.join(_row_keys)} FROM traces{where_clause} "
            f"ORDER BY ts DESC LIMIT ?", (*params, limit))
        rows = await cur.fetchall()
        return [self._row_to_dict(r) for r in rows]

    async def list_by_run(self, run_id: str, limit: int = 100) -> "list[dict]":
        """按 run_id 聚合查询：返回该 run 下所有 step，按 step_id / ts 排序"""
        if self._conn is None:
            return []
        cur = await self._conn.execute(
            f"SELECT {','.join(_row_keys)} FROM traces "
            f"WHERE run_id = ? "
            f"ORDER BY step_id ASC, ts ASC LIMIT ?",
            (run_id, limit))
        rows = await cur.fetchall()
        return [self._row_to_dict(r) for r in rows]

    async def get_run_summary(self, run_id: str) -> dict | None:
        """按 run_id 聚合摘要：token / 成本 / 延迟 / 终态分布等"""
        if self._conn is None:
            return None
        cur = await self._conn.execute(
            "SELECT COUNT(*) FROM traces WHERE run_id = ?", (run_id,))
        row = await cur.fetchone()
        if not row or row[0] == 0:
            return None

        # 1) 基础聚合
        cur = await self._conn.execute(
            "SELECT "
            "  MIN(step_id), MAX(step_id), "
            "  COALESCE(SUM(input_tokens), 0), "
            "  COALESCE(SUM(output_tokens), 0), "
            "  COALESCE(SUM(cached_tokens), 0), "
            "  COALESCE(SUM(reasoning_tokens), 0), "
            "  COALESCE(SUM(total_tokens), 0), "
            "  COALESCE(SUM(input_cost), 0), "
            "  COALESCE(SUM(output_cost), 0), "
            "  COALESCE(SUM(cached_cost), 0), "
            "  COALESCE(SUM(total_cost), 0), "
            "  COALESCE(SUM(total_latency_ms), 0), "
            "  MIN(ts), MAX(ts) "
            "FROM traces WHERE run_id = ?", (run_id,))
        agg = await cur.fetchone()
        (first_step_id, last_step_id,
         total_input_tokens, total_output_tokens,
         total_cached_tokens, total_reasoning_tokens, total_tokens,
         total_input_cost, total_output_cost,
         total_cached_cost, total_cost,
         total_latency_ms,
         start_ts, end_ts) = agg

        # 2) 终态分布
        cur = await self._conn.execute(
            "SELECT terminal_state, COUNT(*) FROM traces "
            "WHERE run_id = ? GROUP BY terminal_state", (run_id,))
        terminal_rows = await cur.fetchall()
        terminal_states = {s or "unknown": c for s, c in terminal_rows}

        # 3) 使用过的模型（logical_model + actual_model 去重）
        cur = await self._conn.execute(
            "SELECT DISTINCT logical_model FROM traces "
            "WHERE run_id = ? AND logical_model IS NOT NULL "
            "AND logical_model <> ''", (run_id,))
        logicals = {r[0] for r in await cur.fetchall()}
        cur = await self._conn.execute(
            "SELECT DISTINCT actual_model FROM traces "
            "WHERE run_id = ? AND actual_model IS NOT NULL "
            "AND actual_model <> ''", (run_id,))
        actuals = {r[0] for r in await cur.fetchall()}
        models = sorted(logicals | actuals)

        # 4) 使用过的 prompt 名称
        cur = await self._conn.execute(
            "SELECT DISTINCT prompt_name FROM traces "
            "WHERE run_id = ? AND prompt_name IS NOT NULL "
            "AND prompt_name <> ''", (run_id,))
        prompts = sorted({r[0] for r in await cur.fetchall()})

        return {
            "run_id": run_id,
            "total_steps": int(row[0]),
            "first_step_id": first_step_id,
            "last_step_id": last_step_id,
            "total_input_tokens": int(total_input_tokens),
            "total_output_tokens": int(total_output_tokens),
            "total_cached_tokens": int(total_cached_tokens),
            "total_reasoning_tokens": int(total_reasoning_tokens),
            "total_tokens": int(total_tokens),
            "total_input_cost": float(total_input_cost),
            "total_output_cost": float(total_output_cost),
            "total_cached_cost": float(total_cached_cost),
            "total_cost": float(total_cost),
            "total_latency_ms": float(total_latency_ms),
            "terminal_states": terminal_states,
            "models": models,
            "prompts": prompts,
            "start_ts": start_ts,
            "end_ts": end_ts,
        }

    @staticmethod
    def _row_to_dict(row) -> dict:
        d = dict(zip(_row_keys, row))
        # JSON 字段反序列化
        for key in ("candidates", "rejected_candidates"):
            if d.get(key):
                try:
                    d[key] = json.loads(d[key])
                except (TypeError, json.JSONDecodeError):
                    pass
        return d

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None


def _infer_column_type(name: str) -> str:
    """根据列名推断 SQL 类型（用于迁移）"""
    if name.endswith("_ms") or name.endswith("_cost") or name == "cost":
        return "REAL"
    if name.endswith("_tokens") or name in (
            "messages_count", "attempt", "retries",
            "fallbacks", "http_status"):
        return "INTEGER"
    return "TEXT"
