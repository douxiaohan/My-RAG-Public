"""JSONL 结构化日志（G2）：自定义 ``logging.Formatter``，每行一个 JSON 事件。

- :class:`JsonLineFormatter`：把 ``LogRecord`` 序列化为单行 JSON，字段含 ``trace_id``
  以及所有 ``extra`` 字段（``span_id`` 等），落盘到 ``logs/``。
- :func:`get_json_logger`：装配好 formatter 的 logger（控制台或文件）。
- :func:`span_sink`：把 :class:`~legal_rag.observability.trace.TraceContext` 产出的
  span dict 桥接到 logging（``trace_id`` 顶置 + 完整 span 嵌套在 ``span`` 键），供
  G4/G5 打点复用。
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

# LogRecord 的标准属性，序列化时排除（避免污染 JSON 结构）
_STD_ATTRS = frozenset(
    {
        "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
        "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
        "created", "msecs", "relativeCreated", "thread", "threadName",
        "processName", "process", "taskName", "message", "asctime",
    }
)


class JsonLineFormatter(logging.Formatter):
    """每行一个 JSON 事件的 Formatter。

    输出结构：``{"ts", "level", "logger", "message", "trace_id", ...extra}``。
    遇到异常（``exc_info``）时附加 ``exc_info`` 字段。不可 JSON 序列化的值走
    ``default=str`` 兜底，保证不抛异常。
    """

    def __init__(self, *, ensure_ascii: bool = False, default: Callable[[Any], Any] = str) -> None:
        super().__init__()
        self.ensure_ascii = ensure_ascii
        self.default = default

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "trace_id": getattr(record, "trace_id", ""),
        }
        # 合并 extra 字段（跳过标准属性与已占位键）
        for key, value in record.__dict__.items():
            if key in _STD_ATTRS or key in payload:
                continue
            payload[key] = value
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=self.ensure_ascii, default=self.default)


def get_json_logger(
    name: str = "legal_rag",
    path: str | Path | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """装配 JSONL formatter 的 logger。

    - ``path`` 为 ``None`` → 控制台（StreamHandler）；否则写文件（自动建父目录）。
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    if path is None:
        handler: logging.Handler = logging.StreamHandler()
    else:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(JsonLineFormatter())
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def span_sink(logger: logging.Logger) -> Callable[[dict[str, Any]], None]:
    """把 span dict 桥接为一条 JSONL 事件（供 ``TraceContext`` 的 sink 使用）。"""
    def _sink(span: dict[str, Any]) -> None:
        logger.info("trace.span", extra={"trace_id": span.get("trace_id", ""), "span": span})
    return _sink
