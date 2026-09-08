"""Dashboard KPI 计算（纯函数，不依赖 streamlit）。

从 trace span 聚合「系统总览」页 KPI（见 DEV_SPEC 2.3 指标列表）：

- **问答数 / 平均耗时 / 失败率**：来自根 ``query`` span（name/type 均为 ``query``）。
- **召回命中率**：召回非空率（rrf ``fused_count > 0``，回退 dense/sparse 计数）。
  真实命中率需 golden 标注，I 阶段评估接入后另算。
- **权限拦截率**：``filter+rerank`` 阶段 ``blocked`` 候选数 > 0 的问答占比。
- **幻觉率**：来自评估结果（``eval_metrics``），缺省 None（H6 / I 阶段接入）。

本模块刻意不 import streamlit / sqlite 顶层依赖，可被单测直接导入；
TraceStore 仅在 :func:`load_spans` 内延迟加载。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class KpiSnapshot:
    """系统总览 KPI 快照（比率均为 0~1，None 表示无数据）。"""

    query_count: int = 0
    avg_latency_ms: float | None = None
    recall_hit_rate: float | None = None
    hallucination_rate: float | None = None
    block_rate: float | None = None
    failure_rate: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---- 格式化（纯函数，供页面渲染与测试复用） ----

def format_rate(value: float | None, digits: int = 1) -> str:
    """比率 → 百分比字符串；无数据返回 ``N/A``。"""
    if value is None:
        return "N/A"
    return f"{value * 100:.{digits}f}%"


def format_latency_ms(ms: float | None) -> str:
    """毫秒 → 可读耗时；无数据返回 ``N/A``。"""
    if ms is None:
        return "N/A"
    if ms < 1000:
        return f"{ms:.1f} ms"
    return f"{ms / 1000:.2f} s"


# ---- 聚合 ----

def _query_spans(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [s for s in spans if s.get("name") == "query" and s.get("type") == "query"]


def _event_value(span: dict[str, Any], key: str) -> Any:
    for ev in span.get("events") or []:
        if isinstance(ev, dict) and ev.get("key") == key:
            return ev.get("value")
    return None


def _recall_hit(spans: list[dict[str, Any]]) -> bool:
    """某条 query trace 是否召回非空。"""
    for s in spans:
        if s.get("name") == "rrf":
            fused = (s.get("outputs") or {}).get("fused_count")
            if isinstance(fused, (int, float)) and fused > 0:
                return True
    for s in spans:
        if s.get("name") == "recall":
            out = s.get("outputs") or {}
            dense = out.get("dense_count", 0)
            sparse = out.get("sparse_count", 0)
            if (isinstance(dense, (int, float)) and dense > 0) or (
                isinstance(sparse, (int, float)) and sparse > 0
            ):
                return True
    return False


def _has_block(spans: list[dict[str, Any]]) -> bool:
    """某条 query trace 是否拦截了候选。"""
    for s in spans:
        if s.get("name") == "filter+rerank":
            v = _event_value(s, "blocked")
            if isinstance(v, (int, float)) and v > 0:
                return True
    return False


def compute_kpis(
    spans: list[dict[str, Any]],
    *,
    eval_metrics: dict[str, Any] | None = None,
) -> KpiSnapshot:
    """从全部 span 聚合 KPI（按 trace_id 分组识别问答）。"""
    queries = _query_spans(spans)
    snap = KpiSnapshot(query_count=len(queries))
    if not queries:
        return snap

    by_trace: dict[str, list[dict[str, Any]]] = {}
    for s in spans:
        by_trace.setdefault(s.get("trace_id", ""), []).append(s)

    latencies = [s["elapsed_ms"] for s in queries if isinstance(s.get("elapsed_ms"), (int, float))]
    if latencies:
        snap.avg_latency_ms = round(sum(latencies) / len(latencies), 3)

    failed = sum(1 for s in queries if s.get("status") == "error")
    snap.failure_rate = round(failed / len(queries), 4)

    hit = blocked = 0
    for s in queries:
        spans_t = by_trace.get(s.get("trace_id", ""), [])
        if _recall_hit(spans_t):
            hit += 1
        if _has_block(spans_t):
            blocked += 1
    snap.recall_hit_rate = round(hit / len(queries), 4)
    snap.block_rate = round(blocked / len(queries), 4)

    if eval_metrics:
        hr = eval_metrics.get("hallucination_rate")
        if isinstance(hr, (int, float)):
            snap.hallucination_rate = float(hr)

    return snap


# ---- 数据加载（延迟 import 重依赖） ----

def load_spans(db_path: str) -> list[dict[str, Any]]:
    """从 SQLite trace 库读取全部 span（供 KPI 聚合）。"""
    from legal_rag.observability.store import TraceStore

    with TraceStore(db_path) as store:
        return store.query()
