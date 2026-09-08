"""01 系统总览页（KPI 指标）。

从本地 SQLite trace 库聚合 KPI 并渲染（问答数 / 平均耗时 / 召回命中率 /
幻觉率 / 权限拦截率 / 失败率）。幻觉率来自评估结果，I 阶段接入前显示 N/A。
"""

from __future__ import annotations

from typing import Any

from legal_rag.core.settings import load_settings
from legal_rag.dashboard._streamlit import load_streamlit
from legal_rag.dashboard.metrics import (
    KpiSnapshot,
    compute_kpis,
    format_latency_ms,
    format_rate,
    load_spans,
)

TITLE = "系统总览"


def _load_snapshot() -> KpiSnapshot:
    settings = load_settings()
    db_path = settings.get("observability.db_path", "runs/trace.db")
    spans = load_spans(db_path)
    # 幻觉率在 I 阶段评估后从 runs/eval 接入；当前无评估数据 → N/A
    return compute_kpis(spans)


def render(st: Any, snapshot: KpiSnapshot) -> None:
    st.header(f"🏠 {TITLE}")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("问答数", snapshot.query_count)
    c2.metric("平均耗时", format_latency_ms(snapshot.avg_latency_ms))
    c3.metric("召回命中率", format_rate(snapshot.recall_hit_rate))
    c4.metric("幻觉率", format_rate(snapshot.hallucination_rate))
    c5.metric("权限拦截率", format_rate(snapshot.block_rate))
    st.metric("失败率", format_rate(snapshot.failure_rate))


def main() -> None:
    st = load_streamlit()
    render(st, _load_snapshot())
