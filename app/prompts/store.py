"""Prompt 调用元数据持久化：名称/版本/内容hash/时间戳，保留期 90 天。

支持生产环境调用精确回放与历史查询。
"""
import json
import time
from pathlib import Path

import aiosqlite

RETENTION_DAYS = 90

_COLUMNS = (
    "id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, version TEXT, "
    "content_hash TEXT, rendered_hash TEXT, ts TEXT, params TEXT"
)


class PromptCallStore:
    """模板调用记录存储（SQLite 表 prompt_calls）"""

    def __init__(self, db_path: Path, retention_days: int = RETENTION_DAYS):
        self.db_path = Path(db_path)
        self.retention_days = retention_days
        self._conn: aiosqlite.Connection | None = None

    async def init(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self.db_path)
        await self._conn.execute(f"CREATE TABLE IF NOT EXISTS prompt_calls ({_COLUMNS})")
        await self._conn.commit()

    async def save(self, name: str, version: str, content_hash: str,
                   rendered_hash: str, params: dict) -> int:
        if self._conn is None:
            await self.init()
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        cur = await self._conn.execute(
            "INSERT INTO prompt_calls (name, version, content_hash, "
            "rendered_hash, ts, params) VALUES (?,?,?,?,?,?)",
            (name, version, content_hash, rendered_hash, ts,
             json.dumps(params, ensure_ascii=False, default=str)))
        await self._conn.commit()
        await self._purge_locked()
        return cur.lastrowid or 0

    async def _purge_locked(self) -> None:
        """清理超过保留期的记录（默认 90 天）"""
        days = self.retention_days
        await self._conn.execute(
            "DELETE FROM prompt_calls WHERE ts < datetime('now', ?)",
            (f"-{days} days",))
        await self._conn.commit()

    async def list(self, name: str | None = None,
                   limit: int = 100) -> list[dict]:
        if self._conn is None:
            return []
        if name:
            cur = await self._conn.execute(
                "SELECT * FROM prompt_calls WHERE name = ? "
                "ORDER BY id DESC LIMIT ?", (name, limit))
        else:
            cur = await self._conn.execute(
                "SELECT * FROM prompt_calls ORDER BY id DESC LIMIT ?", (limit,))
        rows = await cur.fetchall()
        return [self._row_to_dict(r) for r in rows]

    async def get(self, call_id: int) -> dict | None:
        if self._conn is None:
            return None
        cur = await self._conn.execute(
            "SELECT * FROM prompt_calls WHERE id = ?", (call_id,))
        row = await cur.fetchone()
        return self._row_to_dict(row) if row else None

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @staticmethod
    def _row_to_dict(row) -> dict:
        keys = ("id", "name", "version", "content_hash",
                "rendered_hash", "ts", "params")
        d = dict(zip(keys, row))
        try:
            d["params"] = json.loads(d["params"])
        except (TypeError, json.JSONDecodeError):
            d["params"] = {}
        return d
