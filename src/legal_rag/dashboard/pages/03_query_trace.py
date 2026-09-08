"""03 Query 追踪页（单条问答完整链路）。

从 SQLite trace 库列出全部问答，选中一条后展示其 span 链：
问题（根 span inputs.query）→ 召回（recall）→ rrf 融合 → rerank/过滤 → 生成 → 引用。
"""

from __future__ import annotations

from typing import Any

from legal_rag.core.settings import load_settings
from legal_rag.dashboard._streamlit import load_streamlit
from legal_rag.dashboard.metrics import load_spans
from legal_rag.dashboard.trace_view import list_query_traces, trace_chain

TITLE = "Query 追踪"


def render(st: Any, spans: list[dict[str, Any]]) -> None:
    st.header(f"🔍 {TITLE}")

    traces = list_query_traces(spans)
    if not traces:
        st.info("暂无问答 trace（可先运行 scripts/query.py 触发检索）。")
        return

    options = {f"{t.start_ts}  {t.trace_id[:8]}…  {t.query[:40]}": t.trace_id for t in traces}
    choice = st.selectbox("选择一次问答", list(options))
    trace_id = options[choice]

    chain = trace_chain([s for s in spans if s.get("trace_id") == trace_id])
    if not chain:
        st.warning("该 trace 无 span 记录。")
        return

    st.subheader("阶段链路")
    rows = [
        {
            "阶段": c.name,
            "耗时(ms)": c.elapsed_ms,
            "状态": c.status,
            "输出": _summarize(c.outputs),
            "事件": _summarize_events(c.events),
        }
        for c in chain
    ]
    st.dataframe(rows)

    st.subheader("详情")
    for c in chain:
        with st.expander(f"{c.name}  ({c.elapsed_ms} ms)"):
            st.json({
                "inputs": c.inputs,
                "outputs": c.outputs,
                "events": c.events,
            })


def _summarize(outputs: dict[str, Any]) -> str:
    if not outputs:
        return ""
    return " ".join(f"{k}={v}" for k, v in outputs.items())


def _summarize_events(events: list[Any]) -> str:
    return "; ".join(f"{e.get('key')}={e.get('value')}" for e in events if isinstance(e, dict))


def main() -> None:
    st = load_streamlit()
    settings = load_settings()
    spans = load_spans(settings.get("observability.db_path", "runs/trace.db"))
    render(st, spans)
