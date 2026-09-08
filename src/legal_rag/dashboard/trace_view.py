"""Dashboard Query 追踪（纯函数，不依赖 streamlit）。

从 trace span 提取单条问答的完整链路（问题 → 召回 → rerank → 生成 → 引用）供
Query 追踪页展示。只做内存内结构化，不读写后端。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

QUERY_SPAN_NAME = "query"
QUERY_SPAN_TYPE = "query"


@dataclass
class QueryTraceSummary:
    """单条问答的摘要（根 ``query`` span 聚合）。"""

    trace_id: str
    query: str          # 问题文本（根 span inputs.query，缺省 ""）
    start_ts: str
    elapsed_ms: float
    status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SpanView:
    """某个 span 的展示视图（inputs/outputs/events 原样透出）。"""

    name: str
    elapsed_ms: float
    status: str
    inputs: dict[str, Any]
    outputs: dict[str, Any]
    events: list[Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def list_query_traces(spans: list[dict[str, Any]]) -> list[QueryTraceSummary]:
    """按根 ``query`` span 汇总问答（按 start_ts 倒序，最新在前）。"""
    out: list[QueryTraceSummary] = []
    for s in spans:
        if s.get("name") == QUERY_SPAN_NAME and s.get("type") == QUERY_SPAN_TYPE:
            inputs = s.get("inputs") or {}
            out.append(
                QueryTraceSummary(
                    trace_id=s.get("trace_id", ""),
                    query=str(inputs.get("query", "")),
                    start_ts=s.get("start_ts", ""),
                    elapsed_ms=float(s.get("elapsed_ms") or 0.0),
                    status=s.get("status", "ok"),
                )
            )
    out.sort(key=lambda t: t.start_ts, reverse=True)
    return out


def trace_chain(spans: list[dict[str, Any]]) -> list[SpanView]:
    """某条 trace 的 span 链（按 start_ts 升序，反映执行顺序）。"""
    ordered = sorted(spans, key=lambda s: s.get("start_ts", ""))
    return [
        SpanView(
            name=s.get("name", ""),
            elapsed_ms=float(s.get("elapsed_ms") or 0.0),
            status=s.get("status", "ok"),
            inputs=s.get("inputs") or {},
            outputs=s.get("outputs") or {},
            events=s.get("events") or [],
        )
        for s in ordered
    ]
