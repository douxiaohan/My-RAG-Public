"""TraceContext：span 生产 + 耗时 + 状态（G1）。

一次问答 / 一次摄取 = 一条 trace，由若干 span 组成。:class:`TraceContext` 是
``with`` 上下文管理器，进入即开始计时，退出时自动 ``finish`` 并（可选）写入 sink：

- **span 字段**：``trace_id / span_id / parent_id / name / type / start_ts / end_ts /
  elapsed_ms / inputs / outputs / metadata / events / status / error``。
- **父子关系**：通过 ``contextvars`` 传递当前 span，嵌套 ``with`` 自动继承
  ``trace_id`` 并设置 ``parent_id``（无需手动传递）。
- **发射**：``sink``（``Callable[[dict], None]``）可注入，G2 的 JSONL logger / G3 的
  SQLite store 将作为 sink 接入；缺省用模块级 :func:`set_default_sink` 设置的默认 sink。
"""

from __future__ import annotations

import time
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any, Callable

# 当前 span（contextvars：跨线程/异步安全，嵌套 with 自动构成父子链）
_current: ContextVar["TraceContext | None"] = ContextVar("trace_current_span", default=None)

# 模块级默认 sink（G2/G3 接入后统一发射；单次 span 可另传 sink 覆盖）
_default_sink: Callable[[dict[str, Any]], None] | None = None


def set_default_sink(sink: Callable[[dict[str, Any]], None] | None) -> None:
    """设置模块级默认 sink（JSONL logger / SQLite store 在 G2/G3 调用）。"""
    global _default_sink
    _default_sink = sink


def _iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TraceContext:
    """一个 span 的上下文管理器。

    参数：
    - ``name``：span 名（阶段名，如 ``process`` / ``recall``）。
    - ``trace_type``：链路类型（``query`` / ``ingestion``）。
    - ``trace_id`` / ``parent_id`` / ``span_id``：缺省自动生成/继承。
    - ``inputs``：入参快照（可选 dict）。
    - ``sink``：发射回调；缺省用 :func:`set_default_sink` 的默认 sink。
    - ``**meta``：额外元数据（写进 span ``metadata``）。
    """

    def __init__(
        self,
        name: str,
        trace_type: str = "",
        *,
        trace_id: str | None = None,
        parent_id: str | None = None,
        span_id: str | None = None,
        inputs: dict[str, Any] | None = None,
        sink: Callable[[dict[str, Any]], None] | None = None,
        **meta: Any,
    ) -> None:
        self.name = name
        self.type = trace_type
        self.trace_id = trace_id
        self.parent_id = parent_id
        self.span_id = span_id or uuid.uuid4().hex
        self.sink = sink
        self._inputs = dict(inputs or {})
        self._metadata = dict(meta)
        self._events: list[dict[str, Any]] = []
        self._outputs: dict[str, Any] = {}
        self._status = "ok"
        self._error = ""
        self._start_ts = ""
        self._end_ts = ""
        self._elapsed_ms = 0.0
        self._start_perf: float | None = None
        self._token: Any = None
        self._finished = False
        self._span: dict[str, Any] = {}

    # ---- 上下文管理 ----

    def __enter__(self) -> "TraceContext":
        parent = _current.get()
        if self.trace_id is None:
            self.trace_id = parent.trace_id if parent is not None else uuid.uuid4().hex
        if self.parent_id is None:
            self.parent_id = parent.span_id if parent is not None else ""
        self._start_ts = _iso()
        self._start_perf = time.perf_counter()
        self._token = _current.set(self)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if self._token is not None:
            _current.reset(self._token)
        if exc_type is not None:
            self._status = "error"
            self._error = f"{exc_type.__name__}: {exc}"
        self.finish(self._status)
        return False  # 不吞异常

    # ---- 记录 ----

    def add_event(self, key: str, value: Any = None, **extra: Any) -> "TraceContext":
        """追加一条带时间戳的事件（供 G4/G5 打点中间态）。"""
        event: dict[str, Any] = {"key": key, "value": value, "ts": _iso()}
        event.update(extra)
        self._events.append(event)
        return self

    def set_output(self, key: str, value: Any) -> "TraceContext":
        self._outputs[key] = value
        return self

    # ---- 结束 ----

    def finish(self, status: str = "ok") -> dict[str, Any]:
        """结束 span（幂等），返回 span dict，并（若配置）发射到 sink。"""
        if self._finished:
            return self._span
        self._status = status
        self._end_ts = _iso()
        if self._start_perf is not None:
            self._elapsed_ms = round((time.perf_counter() - self._start_perf) * 1000, 3)
        self._span = self.to_dict()
        self._finished = True
        sink = self.sink or _default_sink
        if sink is not None:
            sink(self._span)
        return self._span

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "name": self.name,
            "type": self.type,
            "start_ts": self._start_ts,
            "end_ts": self._end_ts,
            "elapsed_ms": self._elapsed_ms,
            "inputs": self._inputs,
            "outputs": self._outputs,
            "metadata": self._metadata,
            "events": self._events,
            "status": self._status,
            "error": self._error,
        }
