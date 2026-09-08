"""SQLite trace 持久化（G3）：span 落表供 Dashboard 聚合查询（``runs/trace.db``）。

:class:`TraceStore` 把 :class:`~legal_rag.observability.trace.TraceContext` 产出的
span dict 落 SQLite（stdlib，无重依赖），并提供 :meth:`insert`（可直接作为
``TraceContext`` 的 ``sink``）、:meth:`by_trace` / :meth:`query` 等查询原语。

- 表 ``spans``：``trace_id / span_id / parent_id / name / type / start_ts / end_ts /
  elapsed_ms / inputs / outputs / metadata / events / status / error``；
  其中 ``inputs/outputs/metadata/events`` 以 JSON 文本存储。
- 索引：``trace_id`` / ``name`` / ``status``（Dashboard 聚合走索引）。
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Callable, Iterable

_COLUMNS = (
    "trace_id", "span_id", "parent_id", "name", "type", "start_ts", "end_ts",
    "elapsed_ms", "inputs", "outputs", "metadata", "events", "status", "error",
)

# 以 JSON 文本存储的列
_JSON_COLS = ("inputs", "outputs", "metadata", "events")

# 查询过滤列（允许白名单，防注入）
_FILTER_COLS = ("trace_id", "name", "type", "status")


class TraceStore:
    """span 的 SQLite 存储（文件或内存）。"""

    def __init__(self, path: str | Path = ":memory:") -> None:
        path = str(path)
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    # ---- 建表 ----

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS spans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trace_id TEXT, span_id TEXT, parent_id TEXT, name TEXT, type TEXT,
                start_ts TEXT, end_ts TEXT, elapsed_ms REAL,
                inputs TEXT, outputs TEXT, metadata TEXT, events TEXT,
                status TEXT, error TEXT
            )
            """
        )
        for col in ("trace_id", "name", "status"):
            self.conn.execute(f"CREATE INDEX IF NOT EXISTS idx_spans_{col} ON spans({col})")
        self.conn.commit()

    # ---- 写入 ----

    def insert(self, span: dict[str, Any]) -> int:
        """插入一条 span，返回自增 ``id``。可作为 ``TraceContext`` 的 sink。"""
        cols = ",".join(_COLUMNS)
        marks = ",".join("?" for _ in _COLUMNS)
        values = [self._encode(c, span.get(c)) for c in _COLUMNS]
        cur = self.conn.execute(f"INSERT INTO spans ({cols}) VALUES ({marks})", values)
        self.conn.commit()
        return cur.lastrowid

    def insert_many(self, spans: Iterable[dict[str, Any]]) -> int:
        """批量插入，返回插入条数。"""
        cols = ",".join(_COLUMNS)
        marks = ",".join("?" for _ in _COLUMNS)
        rows = [[self._encode(c, s.get(c)) for c in _COLUMNS] for s in spans]
        self.conn.executemany(f"INSERT INTO spans ({cols}) VALUES ({marks})", rows)
        self.conn.commit()
        return len(rows)

    # ---- 查询 ----

    def by_trace(self, trace_id: str) -> list[dict[str, Any]]:
        """某条 trace 的全部 span（按 start_ts 排序）。"""
        cur = self.conn.execute(
            "SELECT * FROM spans WHERE trace_id=? ORDER BY start_ts", (trace_id,)
        )
        return [self._to_span(r) for r in cur.fetchall()]

    def query(
        self,
        *,
        trace_id: str | None = None,
        name: str | None = None,
        type: str | None = None,
        status: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """按白名单列过滤查询 span（Dashboard 聚合用）。"""
        where: list[str] = []
        params: list[Any] = []
        for col in _FILTER_COLS:
            val = locals()[col]
            if val is not None:
                where.append(f"{col}=?")
                params.append(val)
        sql = "SELECT * FROM spans"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY start_ts"
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        cur = self.conn.execute(sql, params)
        return [self._to_span(r) for r in cur.fetchall()]

    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM spans").fetchone()[0]

    # ---- 上下文 / 关闭 ----

    def __enter__(self) -> "TraceStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        self.conn.close()

    # ---- 内部 ----

    @staticmethod
    def _encode(col: str, value: Any) -> Any:
        if col in _JSON_COLS:
            if value is None:
                value = [] if col == "events" else {}
            return json.dumps(value, ensure_ascii=False, default=str)
        return value

    @staticmethod
    def _to_span(row: sqlite3.Row) -> dict[str, Any]:
        span: dict[str, Any] = {}
        for c in _COLUMNS:
            if c in _JSON_COLS:
                raw = row[c]
                span[c] = json.loads(raw) if raw not in (None, "") else ([] if c == "events" else {})
            else:
                span[c] = row[c]
        return span


def sqlite_span_sink(db_path: str | Path = "runs/trace.db") -> Callable[[dict[str, Any]], None]:
    """构造把每条 span 落 SQLite trace 库的 sink（供 ``TraceContext`` 默认 sink 使用）。

    真实入口（Dashboard 主入口 / ``scripts/ingest.py``）启动时经
    :func:`~legal_rag.observability.trace.set_default_sink` 接入，使 Dashboard 的
    Query / Ingestion 追踪页能读到实际运行记录。

    **无长连接**：每次写入开一个短连接（插入即关），天然线程/进程安全
    （Streamlit 多会话、多进程同库等场景），代价仅是每次连接的建表幂等语句。
    """

    def _sink(span: dict[str, Any]) -> None:
        with TraceStore(db_path) as store:
            store.insert(span)

    return _sink
